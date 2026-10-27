from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import reconframe.application.service as service_module
from reconframe.application import ReconFrameService
from reconframe.execution import check_cancelled
from reconframe.server import LocalApiServer


def _request(url: str, path: str, body: dict[str, object] | None = None) -> tuple[int, dict[str, object] | str]:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            raw = response.read()
            if response.headers.get_content_type() == "application/json":
                return response.status, json.loads(raw)
            return response.status, raw.decode()
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_local_api_status_static_shell_start_and_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    images = tmp_path / "images"
    images.mkdir()

    def audit(_source: Path, output: Path, _settings: object) -> None:
        output.mkdir()
        while True:
            check_cancelled()
            time.sleep(0.005)

    monkeypatch.setattr(service_module, "run_audit", audit)
    service = ReconFrameService()
    server = LocalApiServer(service=service).start()
    try:
        status, value = _request(server.url, "/api/status")
        assert status == 200
        assert value["application"] == "ReconFrame"
        with urllib.request.urlopen(server.url + "/", timeout=3) as response:
            html = response.read().decode()
        assert "ReconFrame" in html and "Choose folder…" in html and "Photo folder" in html
        status, job = _request(server.url, "/api/stage/audit/start", {
            "image_directory": str(images), "output_directory": str(tmp_path / "audit"),
        })
        assert status == 202 and job["stage"] == "audit"
        conflict, error = _request(server.url, "/api/stage/audit/start", {
            "image_directory": str(images), "output_directory": str(tmp_path / "audit-2"),
        })
        assert conflict == 409 and "already running" in error["error"]
        cancelled, _value = _request(server.url, "/api/job/cancel", {})
        assert cancelled == 200
        service.jobs.wait(2)
        status, value = _request(server.url, "/api/status")
        assert status == 200
        assert value["active_job"] is None
        assert value["latest_job"]["status"] == "cancelled"
    finally:
        server.close()


def test_api_rejects_non_run_and_unknown_diagnostics(tmp_path: Path) -> None:
    server = LocalApiServer().start()
    try:
        status, value = _request(server.url, "/api/run/open", {"run_directory": str(tmp_path)})
        assert status == 400 and "Not a ReconFrame" in value["error"]
        status, value = _request(server.url, "/api/diagnostics/not-a-stage")
        assert status == 400 and "Unknown stage" in value["error"]
    finally:
        server.close()
