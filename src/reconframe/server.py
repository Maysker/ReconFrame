from __future__ import annotations

import json
import shutil
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .application import ReconFrameService
from .errors import JobConflictError, ReconFrameError


WEB_ROOT = Path(__file__).parent / "web"
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8"}


class LocalApiServer:
    def __init__(self, service: ReconFrameService | None = None, port: int = 0):
        self.service = service or ReconFrameService()
        handler = self._handler()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
        self.httpd.daemon_threads = True
        self.thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_port}"

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        service = self.service

        class Handler(BaseHTTPRequestHandler):
            server_version = "ReconFrameLocal/0.1"

            def log_message(self, _format: str, *_args: object) -> None:
                return

            def _json(self, status: int, value: Any) -> None:
                data = json.dumps(value).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _body(self) -> dict[str, Any]:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length > 1024 * 1024:
                        raise ValueError("Request body is too large")
                    value = json.loads(self.rfile.read(length) or b"{}")
                    if not isinstance(value, dict):
                        raise ValueError("JSON body must be an object")
                    return value
                except (ValueError, json.JSONDecodeError) as error:
                    raise ReconFrameError(f"Invalid request body: {error}") from error

            def do_GET(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                try:
                    if path == "/api/status":
                        self._json(HTTPStatus.OK, service.status())
                        return
                    if path == "/api/presets":
                        self._json(HTTPStatus.OK, service.presets())
                        return
                    if path == "/api/benchmark":
                        self._json(HTTPStatus.OK, service.benchmark_summary())
                        return
                    if path == "/api/audit":
                        self._json(HTTPStatus.OK, service.audit_result())
                        return
                    if path.startswith("/api/audit/image/"):
                        index = int(unquote(path.removeprefix("/api/audit/image/")))
                        self._json(HTTPStatus.OK, service.audit_image(index))
                        return
                    if path.startswith("/api/audit/thumbnail/"):
                        index = int(unquote(path.removeprefix("/api/audit/thumbnail/")))
                        thumbnail = service.audit_thumbnail(index)
                        size = thumbnail.stat().st_size
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(size))
                        self.send_header("Cache-Control", "private, max-age=3600")
                        self.end_headers()
                        with thumbnail.open("rb") as stream:
                            shutil.copyfileobj(stream, self.wfile, length=64 * 1024)
                        return
                    if path == "/api/log":
                        relative = (parse_qs(urlparse(self.path).query).get("path") or [""])[0]
                        self._json(HTTPStatus.OK, service.log_text(relative))
                        return
                    if path == "/api/log/download":
                        relative = (parse_qs(urlparse(self.path).query).get("path") or [""])[0]
                        log = service.log_path(relative)
                        size = log.stat().st_size
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "text/plain; charset=utf-8")
                        self.send_header("Content-Length", str(size))
                        self.send_header("Content-Disposition", f'attachment; filename="{log.name}"')
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        with log.open("rb") as stream:
                            shutil.copyfileobj(stream, self.wfile, length=256 * 1024)
                        return
                    if path == "/api/result":
                        self._json(HTTPStatus.OK, service.result())
                        return
                    if path == "/api/result/preview/metadata":
                        result = service.result()
                        if not result.get("available") or not result.get("preview", {}).get("available"):
                            raise ReconFrameError("A valid point-cloud preview is not available")
                        self._json(HTTPStatus.OK, result["preview"])
                        return
                    if path == "/api/result/preview/data":
                        preview_path, metadata = service.result_preview_data()
                        size = preview_path.stat().st_size
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("Content-Length", str(size))
                        self.send_header("Cache-Control", "private, max-age=31536000, immutable")
                        self.send_header("ETag", f'"{metadata["source_sha256"]}-{metadata["sampling_version"]}-{metadata["max_points"]}"')
                        self.end_headers()
                        with preview_path.open("rb") as stream:
                            shutil.copyfileobj(stream, self.wfile, length=1024 * 1024)
                        return
                    if path == "/api/inspector":
                        self._json(HTTPStatus.OK, service.inspector())
                        return
                    if path == "/api/inspector/pairs":
                        query = parse_qs(urlparse(self.path).query)
                        first = lambda name, default: (query.get(name) or [default])[0]
                        self._json(HTTPStatus.OK, service.inspector_pairs(
                            offset=int(first("offset", "0")), limit=int(first("limit", "100")),
                            sort=first("sort", "verified_asc"), image=first("image", None) or None))
                        return
                    if path in {"/api/inspector/sparse/model", "/api/inspector/sparse/image"}:
                        query = parse_qs(urlparse(self.path).query)
                        model_id = (query.get("model") or [""])[0]
                        if path.endswith("/model"):
                            self._json(HTTPStatus.OK, service.inspector_sparse_model(model_id))
                        else:
                            self._json(HTTPStatus.OK, service.inspector_sparse_image(model_id, (query.get("image") or [""])[0]))
                        return
                    if path.startswith("/api/inspector/stage/"):
                        self._json(HTTPStatus.OK, service.inspector_stage(unquote(path.removeprefix("/api/inspector/stage/"))))
                        return
                    if path == "/api/sparse":
                        self._json(HTTPStatus.OK, service.sparse_review())
                        return
                    if path.startswith("/api/sparse/model/"):
                        relative = path.removeprefix("/api/sparse/model/")
                        encoded_id, separator, suffix = relative.partition("/")
                        model_id = unquote(encoded_id)
                        if not model_id:
                            raise ReconFrameError("Sparse model ID is required")
                        if not separator:
                            self._json(HTTPStatus.OK, service.sparse_model(model_id))
                            return
                        if suffix == "preview/metadata":
                            self._json(HTTPStatus.OK, service.sparse_preview_metadata(model_id))
                            return
                        if suffix == "preview/data":
                            preview_path, metadata = service.sparse_preview_data(model_id)
                            size = preview_path.stat().st_size
                            self.send_response(HTTPStatus.OK)
                            self.send_header("Content-Type", "application/octet-stream")
                            self.send_header("Content-Length", str(size))
                            self.send_header("Cache-Control", "private, max-age=31536000, immutable")
                            self.send_header("ETag", f'"{metadata["model_identity"]}-{metadata["preview_format_version"]}"')
                            self.end_headers()
                            with preview_path.open("rb") as stream:
                                shutil.copyfileobj(stream, self.wfile, length=1024 * 1024)
                            return
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                    if path.startswith("/api/diagnostics/"):
                        stage = unquote(path.removeprefix("/api/diagnostics/"))
                        self._json(HTTPStatus.OK, service.diagnostics(stage))
                        return
                    relative = "index.html" if path == "/" else path.lstrip("/")
                    if relative not in {"index.html", "styles.css", "viewer.js", "navigation.js", "inspector.js", "app.js"}:
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                    data = (WEB_ROOT / relative).read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", CONTENT_TYPES[Path(relative).suffix])
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
                except (ReconFrameError, OSError, ValueError, json.JSONDecodeError) as error:
                    self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})

            def do_POST(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                try:
                    body = self._body()
                    if path == "/api/run/open":
                        result = service.open_run(Path(body["run_directory"]))
                    elif path == "/api/audit/open":
                        result = service.open_audit(Path(body["audit_path"]))
                    elif path == "/api/run/create":
                        result = service.create_run(
                            image_directory=Path(body["image_directory"]),
                            audit_path=Path(body["audit_path"]) if body.get("audit_path") else None,
                            run_directory=Path(body["run_directory"]),
                            config_path=Path(body["config_path"]) if body.get("config_path") else None,
                            preset_name=str(body.get("preset", "Balanced")),
                            custom_configuration=body.get("custom_configuration"),
                            runtime_configuration=body.get("runtime_configuration"),
                        )
                    elif path == "/api/setup/preview":
                        result = service.preview_setup(
                            audit_path=Path(body["audit_path"]) if body.get("audit_path") else None,
                            run_directory=Path(body["run_directory"]),
                            preset_name=str(body.get("preset", "Balanced")),
                            custom_configuration=body.get("custom_configuration"),
                            runtime_configuration=body.get("runtime_configuration"),
                        )
                    elif path == "/api/locations/suggest":
                        result = service.suggest_locations(Path(body["image_directory"]))
                    elif path == "/api/locations/check":
                        result = service.check_run_directory(Path(body["run_directory"]), Path(body["image_directory"]))
                    elif path == "/api/config/validate":
                        result = service.validate_custom(body["configuration"])
                    elif path == "/api/reconstruction/start":
                        result = service.start_reconstruction(resume=False)
                    elif path == "/api/reconstruction/resume":
                        result = service.start_reconstruction(resume=True)
                    elif path == "/api/stage/audit/start":
                        result = service.start_audit(Path(body["image_directory"]), Path(body["output_directory"]))
                    elif path.startswith("/api/stage/") and path.endswith("/start"):
                        stage = unquote(path.removeprefix("/api/stage/").removesuffix("/start").strip("/"))
                        result = service.start_stage(stage)
                    elif path == "/api/model/select":
                        result = service.select_model(str(body["model_id"]))
                    elif path == "/api/job/cancel":
                        result = service.cancel()
                    elif path == "/api/output/open":
                        result = service.open_output_location()
                    elif path == "/api/result/preview":
                        result = service.create_result_preview(
                            max_points=body.get("max_points", 250_000),
                            force=bool(body.get("force", False)),
                        )
                    elif path.startswith("/api/sparse/model/") and path.endswith("/preview"):
                        model_id = unquote(path.removeprefix("/api/sparse/model/").removesuffix("/preview").strip("/"))
                        result = service.create_sparse_preview(model_id)
                    else:
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                    asynchronous = path.endswith("/start") or path == "/api/reconstruction/resume"
                    self._json(HTTPStatus.ACCEPTED if asynchronous else HTTPStatus.OK, result)
                except KeyError as error:
                    self._json(HTTPStatus.BAD_REQUEST, {"error": f"Missing field: {error.args[0]}"})
                except JobConflictError as error:
                    self._json(HTTPStatus.CONFLICT, {"error": str(error)})
                except (ReconFrameError, OSError, ValueError, json.JSONDecodeError) as error:
                    self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})

        return Handler

    def start(self) -> "LocalApiServer":
        if self.thread is None:
            self.thread = threading.Thread(target=self.httpd.serve_forever, name="reconframe-local-api", daemon=True)
            self.thread.start()
        return self

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        if self.thread is not None:
            self.thread.join(timeout=5)

    def serve_forever(self, open_browser: bool = False) -> None:
        if open_browser:
            webbrowser.open(self.url)
        print(f"ReconFrame is available at {self.url}")
        try:
            self.httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self.httpd.server_close()
