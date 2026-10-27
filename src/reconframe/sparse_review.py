from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .errors import SparseModelError, WorkspaceError
from .sparse_model import analyze_model, read_model_geometry
from .util.json_io import write_json


PREVIEW_FORMAT_VERSION = 1
POINT_RECORD_SIZE = 15  # little-endian float32 XYZ followed by uint8 RGB


def _run_data(run_directory: Path) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any], Path]:
    root = run_directory.expanduser().resolve(strict=True)
    run_path = root / "run.json"
    if not run_path.is_file():
        raise WorkspaceError(f"Not a ReconFrame run directory: {root}")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    artifacts = run.get("artifacts", {})
    sparse_path = root / artifacts.get("sparse_diagnostics", "diagnostics/sparse.json")
    manifest_path = root / artifacts.get("input_manifest", "input/manifest.json")
    canonical = root / artifacts.get("sparse", "colmap/sparse")
    if not sparse_path.is_file() or not manifest_path.is_file() or not canonical.is_dir():
        raise WorkspaceError("Sparse review requires validated sparse models and diagnostics")
    sparse = json.loads(sparse_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(sparse.get("models"), list) or not isinstance(manifest.get("images"), list):
        raise SparseModelError("Sparse review diagnostics or input manifest are malformed")
    return root, run, sparse, manifest, canonical


def _stored_model(sparse: dict[str, Any], model_id: str) -> dict[str, Any]:
    matches = [model for model in sparse["models"] if str(model.get("model_id")) == str(model_id)]
    if len(matches) != 1:
        choices = ", ".join(str(model.get("model_id")) for model in sparse["models"])
        raise SparseModelError(f"Unknown sparse model {model_id!r}; choose one of: {choices}")
    return matches[0]


def _validated_model(
    sparse: dict[str, Any], manifest: dict[str, Any], canonical: Path, model_id: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], Path]:
    stored = _stored_model(sparse, model_id)
    directory = canonical / str(stored["model_id"])
    if directory.parent != canonical or not directory.is_dir():
        raise SparseModelError(f"Sparse model {model_id!r} is missing from the canonical sparse output")
    input_names = {str(image["relative_path"]) for image in manifest["images"]}
    current, poses = analyze_model(str(stored["model_id"]), directory, input_names)
    if current != stored:
        raise SparseModelError(f"Sparse model {model_id!r} no longer matches its validated diagnostics")
    return current, poses, directory


def _model_identity(directory: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path for path in directory.iterdir() if path.is_file() and path.name in {
        "cameras.bin", "images.bin", "points3D.bin", "cameras.txt", "images.txt", "points3D.txt",
    })
    if not files:
        raise SparseModelError(f"Sparse model {directory.name!r} has no canonical model files")
    for path in files:
        digest.update(path.name.encode("utf-8") + b"\0")
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def _cache_paths(root: Path, model_id: str) -> tuple[Path, Path]:
    key = hashlib.sha256(str(model_id).encode("utf-8")).hexdigest()[:16]
    return root / f"preview/sparse-{key}.bin", root / f"preview/sparse-{key}.json"


def _camera_preview(poses: list[dict[str, Any]], scale: float) -> list[dict[str, Any]]:
    result = []
    for pose in poses:
        rotation = [row[:3] for row in pose["world_to_camera_4x4"][:3]]
        direction = rotation[2]
        up = [-value for value in rotation[1]]
        result.append({
            "image_name": pose["image_name"], "center": pose["camera_center"],
            "direction": direction, "up": up, "frustum_size": scale,
        })
    return result


def _preview_api(metadata: dict[str, Any], *, cache_reused: bool | None = None) -> dict[str, Any]:
    value = {
        **metadata,
        "data_url": f"/api/sparse/model/{quote(str(metadata['model_id']), safe='')}/preview/data?identity={metadata['model_identity']}",
        "metadata_url": f"/api/sparse/model/{quote(str(metadata['model_id']), safe='')}/preview/metadata",
    }
    if cache_reused is not None:
        value["cache_reused"] = cache_reused
    return value


def _cached_metadata(root: Path, model_id: str, identity: str) -> dict[str, Any] | None:
    data_path, metadata_path = _cache_paths(root, model_id)
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected = int(metadata["point_count"]) * int(metadata["record_size_bytes"])
        if (
            metadata.get("preview_format_version") == PREVIEW_FORMAT_VERSION
            and str(metadata.get("model_id")) == str(model_id)
            and metadata.get("model_identity") == identity
            and metadata.get("record_size_bytes") == POINT_RECORD_SIZE
            and data_path.is_file() and data_path.stat().st_size == expected
        ):
            return metadata
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        pass
    return None


def sparse_review_summary(run_directory: Path) -> dict[str, Any]:
    root, _run, sparse, manifest, canonical = _run_data(run_directory)
    models = []
    for stored in sparse["models"]:
        model, _poses, directory = _validated_model(sparse, manifest, canonical, str(stored["model_id"]))
        identity = _model_identity(directory)
        preview = _cached_metadata(root, model["model_id"], identity)
        models.append({
            **model,
            "camera_models": sorted({str(camera["model"]) for camera in model["cameras"]}),
            "preview_available": preview is not None,
        })
    return {
        "schema_version": 1, "status": "review_required" if sparse.get("selected_model") is None and len(models) > 1 else "available",
        "message": "Reconstruction is paused for explicit sparse-model selection." if sparse.get("selected_model") is None and len(models) > 1 else "Sparse reconstruction diagnostics are available.",
        "input_image_count": len(manifest["images"]), "model_count": len(models),
        "selected_model": sparse.get("selected_model"), "selection_mode": sparse.get("selection_mode"), "models": models,
    }


def sparse_model_detail(run_directory: Path, model_id: str) -> dict[str, Any]:
    root, run, sparse, manifest, canonical = _run_data(run_directory)
    model, poses, directory = _validated_model(sparse, manifest, canonical, model_id)
    identity = _model_identity(directory)
    preview = _cached_metadata(root, model["model_id"], identity)
    registered = set(model["registered_images"])
    audit_indices: dict[str, int] = {}
    audit_path = root / run.get("artifacts", {}).get("audit", "input/audit.json")
    if audit_path.is_file():
        try:
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            audit_indices = {str(image["relative_path"]): index for index, image in enumerate(audit.get("images", []))}
        except (OSError, KeyError, TypeError, json.JSONDecodeError):
            audit_indices = {}
    images = [{
        "relative_path": str(image["relative_path"]),
        "registered": str(image["relative_path"]) in registered,
        "thumbnail_url": f"/api/audit/thumbnail/{audit_indices[str(image['relative_path'])]}" if str(image["relative_path"]) in audit_indices else None,
    } for image in manifest["images"]]
    return {
        "schema_version": 1, "model": {**model, "camera_models": sorted({str(camera["model"]) for camera in model["cameras"]})},
        "selected": str(sparse.get("selected_model")) == str(model["model_id"]),
        "selection_locked": sparse.get("selected_model") is not None,
        "images": images, "poses": poses,
        "preview": _preview_api(preview) if preview else {"available": False, "model_id": model["model_id"]},
    }


def generate_sparse_preview(run_directory: Path, model_id: str) -> dict[str, Any]:
    root, _run, sparse, manifest, canonical = _run_data(run_directory)
    model, poses, directory = _validated_model(sparse, manifest, canonical, model_id)
    identity = _model_identity(directory)
    cached = _cached_metadata(root, model["model_id"], identity)
    if cached is not None:
        return _preview_api(cached, cache_reused=True)
    _cameras, _images, points = read_model_geometry(directory)
    if not points:
        raise SparseModelError(f"Sparse model {model_id!r} contains no previewable points")
    coordinates = [point["xyz"] for point in points]
    bounds = {
        "min": [min(point[axis] for point in coordinates) for axis in range(3)],
        "max": [max(point[axis] for point in coordinates) for axis in range(3)],
    }
    extent = max((bounds["max"][axis] - bounds["min"][axis] for axis in range(3)), default=1.0)
    frustum_size = max(extent * 0.04, 1e-4)
    data_path, metadata_path = _cache_paths(root, model["model_id"])
    data_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{data_path.name}.", dir=data_path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            for point in points:
                xyz, rgb = point["xyz"], point.get("rgb")
                if not all(math.isfinite(float(value)) for value in xyz):
                    raise SparseModelError(f"Sparse model {model_id!r} contains a non-finite 3D point")
                if not isinstance(rgb, list) or len(rgb) != 3 or any(int(value) < 0 or int(value) > 255 for value in rgb):
                    raise SparseModelError(f"Sparse model {model_id!r} contains invalid point color data")
                stream.write(struct.pack("<3f3B", *xyz, *rgb))
        os.replace(temporary_name, data_path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    metadata = {
        "available": True, "preview_format": "reconframe-sparse-points", "preview_format_version": PREVIEW_FORMAT_VERSION,
        "model_id": model["model_id"], "model_identity": identity, "point_count": len(points),
        "preview_point_count": len(points), "camera_count": len(poses), "bounds": bounds,
        "rgb_available": True, "record_size_bytes": POINT_RECORD_SIZE,
        "cameras": _camera_preview(poses, frustum_size),
    }
    write_json(metadata_path, metadata)
    return _preview_api(metadata, cache_reused=False)


def sparse_preview_metadata(run_directory: Path, model_id: str) -> dict[str, Any]:
    root, _run, sparse, manifest, canonical = _run_data(run_directory)
    model, _poses, directory = _validated_model(sparse, manifest, canonical, model_id)
    metadata = _cached_metadata(root, model["model_id"], _model_identity(directory))
    if metadata is None:
        return generate_sparse_preview(run_directory, model_id)
    return _preview_api(metadata, cache_reused=True)


def sparse_preview_data_path(run_directory: Path, model_id: str) -> tuple[Path, dict[str, Any]]:
    metadata = sparse_preview_metadata(run_directory, model_id)
    root = run_directory.expanduser().resolve(strict=True)
    data_path, _metadata_path = _cache_paths(root, str(metadata["model_id"]))
    return data_path, metadata
