from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .errors import PlyValidationError
from .orchestration import pipeline_state
from .ply import iter_ply_vertex_chunks, validate_ply
from .util.json_io import write_json


DEFAULT_PREVIEW_MAX_POINTS = 250_000
MAX_PREVIEW_MAX_POINTS = 1_000_000
PREVIEW_SCHEMA_VERSION = 1
SAMPLING_METHOD = "stratified-index-center"
SAMPLING_VERSION = 1
PLY_IDENTITY_KEYS = (
    "format", "point_count", "file_size_bytes", "sha256", "bounds",
    "vertex_properties", "rgb_available", "normals_available",
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _artifact(root: Path, artifacts: dict[str, str], key: str, default: str) -> Path:
    return root / artifacts.get(key, default)


def _elapsed(stage: dict[str, Any]) -> float | None:
    started, finished = stage.get("started_at"), stage.get("finished_at")
    if not started or not finished:
        return None
    try:
        return max(0.0, (datetime.fromisoformat(finished) - datetime.fromisoformat(started)).total_seconds())
    except ValueError:
        return None


def _preview_paths(root: Path) -> tuple[Path, Path]:
    return root / "preview/cloud-preview.bin", root / "preview/cloud-preview.json"


def _preview_record_size(rgb_available: bool) -> int:
    return 15 if rgb_available else 12


def _valid_preview_metadata(
    root: Path,
    ply: dict[str, Any],
    *,
    requested_max_points: int | None = None,
) -> dict[str, Any] | None:
    data_path, metadata_path = _preview_paths(root)
    if not data_path.is_file() or not metadata_path.is_file():
        return None
    try:
        metadata = _load_json(metadata_path)
        expected_size = int(metadata["preview_point_count"]) * int(metadata["record_size_bytes"])
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None
    valid = (
        metadata.get("schema_version") == PREVIEW_SCHEMA_VERSION
        and metadata.get("sampling_method") == SAMPLING_METHOD
        and metadata.get("sampling_version") == SAMPLING_VERSION
        and metadata.get("source_sha256") == ply["sha256"]
        and metadata.get("source_point_count") == ply["point_count"]
        and metadata.get("rgb_available") == ply["rgb_available"]
        and metadata.get("bounds") == ply["bounds"]
        and metadata.get("record_size_bytes") == _preview_record_size(ply["rgb_available"])
        and data_path.stat().st_size == expected_size
        and 0 < metadata.get("preview_point_count", 0) <= metadata.get("max_points", 0)
    )
    if requested_max_points is not None:
        valid = valid and metadata.get("max_points") == requested_max_points
    return metadata if valid else None


def _preview_api_value(metadata: dict[str, Any] | None) -> dict[str, Any]:
    if metadata is None:
        return {
            "available": False,
            "data_url": None,
            "metadata_url": None,
            "default_max_points": DEFAULT_PREVIEW_MAX_POINTS,
        }
    return {
        "available": True,
        "data_url": (
            "/api/result/preview/data?identity="
            f"{metadata['source_sha256']}-{metadata['sampling_version']}-{metadata['max_points']}"
        ),
        "metadata_url": "/api/result/preview/metadata",
        **metadata,
    }


def result_summary(run_directory: Path) -> dict[str, Any]:
    root = run_directory.expanduser().resolve(strict=True)
    run = _load_json(root / "run.json")
    artifacts = run.get("artifacts", {})
    pipeline = pipeline_state(root)
    unavailable = {
        "available": False,
        "status": pipeline.get("status", "incomplete"),
        "message": "A validated final point cloud is not available.",
        "error": None,
        "preview": _preview_api_value(None),
    }
    if pipeline.get("status") != "completed":
        unavailable["message"] = pipeline.get("message") or unavailable["message"]
        return unavailable

    cloud_path = _artifact(root, artifacts, "point_cloud", "outputs/cloud.ply")
    dense_path = _artifact(root, artifacts, "dense_diagnostics", "diagnostics/dense.json")
    if not cloud_path.is_file() or not dense_path.is_file():
        missing = "final cloud" if not cloud_path.is_file() else "fusion diagnostics"
        unavailable.update(status="invalid", message=f"Reconstruction is recorded complete, but the {missing} is missing.")
        return unavailable
    try:
        ply = validate_ply(cloud_path)
        dense = _load_json(dense_path)
        if any(dense.get(key) != ply.get(key) for key in PLY_IDENTITY_KEYS):
            raise ValueError("Fusion diagnostics do not match the final point cloud")
    except (OSError, ValueError, KeyError, json.JSONDecodeError, PlyValidationError) as error:
        unavailable.update(
            status="invalid",
            message="The final point cloud failed validation.",
            error=f"{type(error).__name__}: {error}",
        )
        return unavailable

    sparse_path = _artifact(root, artifacts, "sparse_diagnostics", "diagnostics/sparse.json")
    patch_path = _artifact(root, artifacts, "patchmatch_diagnostics", "diagnostics/patchmatch.json")
    manifest_path = _artifact(root, artifacts, "input_manifest", "input/manifest.json")
    stage_path = _artifact(root, artifacts, "stage_state", "state/stages.json")
    sparse = _load_json(sparse_path) if sparse_path.is_file() else {}
    patch = _load_json(patch_path) if patch_path.is_file() else {}
    manifest = _load_json(manifest_path) if manifest_path.is_file() else {}
    stages = _load_json(stage_path).get("stages", {}) if stage_path.is_file() else {}
    selected_id = str(sparse.get("selected_model")) if sparse.get("selected_model") is not None else None
    selected = next((model for model in sparse.get("models", []) if str(model.get("model_id")) == selected_id), {})
    stage_names = {
        "features": "feature_extraction", "matching": "matching", "sparse": "sparse_reconstruction",
        "dense_preparation": "dense_preparation", "patchmatch": "patchmatch_stereo", "fusion": "stereo_fusion",
        "metric": "metric_calibration",
    }
    runtimes = {name: _elapsed(stages.get(key, {})) for name, key in stage_names.items()}
    if dense.get("runtime_seconds") is not None:
        runtimes["fusion"] = dense["runtime_seconds"]
    if patch.get("runtime_seconds") is not None:
        runtimes["patchmatch"] = patch["runtime_seconds"]
    preview = _valid_preview_metadata(root, ply)
    return {
        "available": True,
        "status": "completed",
        "message": "Reconstruction complete",
        "error": None,
        "cloud": {
            "point_count": ply["point_count"],
            "file_size_bytes": ply["file_size_bytes"],
            "format": ply["format"],
            "rgb_available": ply["rgb_available"],
            "normals_available": ply["normals_available"],
            "bounds": ply["bounds"],
            "sha256": ply["sha256"],
            "path": str(cloud_path),
        },
        "reconstruction": {
            "registered_images": selected.get("registered_image_count"),
            "total_audited_images": len(manifest.get("images", [])) or sparse.get("input_image_count"),
            "sparse_point_count": selected.get("sparse_point_count"),
            "mean_track_length": selected.get("mean_track_length"),
            "mean_reprojection_error": selected.get("mean_reprojection_error"),
            "patchmatch_mode": patch.get("consistency_mode") or dense.get("fusion_input_type"),
            "preset": run.get("preset") or {"name": "Custom", "validation_status": "legacy"},
            "runtimes_seconds": runtimes,
        },
        "preview": _preview_api_value(preview),
        "metric": metric_summary(root, artifacts, ply["sha256"]),
    }


def metric_summary(root: Path, artifacts: dict[str, str], cloud_sha256: str) -> dict[str, Any]:
    """Metric status of the result. The canonical cloud stays in COLMAP units; only a validated-identity metric copy
    is reported as metric. A missing, stale or non-metric record reports 'unscaled'."""
    path = _artifact(root, artifacts, "metric_diagnostics", "diagnostics/metric_calibration.json")
    base = {"status": "unscaled", "canonical_cloud_units": "COLMAP arbitrary units", "scale": None,
            "scale_bootstrap95": None, "metric_cloud_path": None, "reasons": []}
    if not path.is_file():
        return {**base, "reasons": ["metric calibration has not run for this reconstruction"]}
    try:
        record = _load_json(path)
    except (OSError, ValueError):
        return {**base, "reasons": ["metric calibration record is unreadable"]}
    if record.get("source_cloud", {}).get("sha256") != cloud_sha256:
        return {**base, "reasons": ["metric calibration was computed for a different point cloud"]}
    status = record.get("status", "unscaled")
    metric_cloud = record.get("metric_cloud") or {}
    metric_path = root / metric_cloud["path"] if metric_cloud.get("path") else None
    if status in {"metric_estimated", "metric_validated"} and (metric_path is None or not metric_path.is_file()):
        return {**base, "reasons": ["metric point cloud is missing"]}
    transform = record.get("transform") or {}
    return {
        "status": status,
        "canonical_cloud_units": "COLMAP arbitrary units",
        "scale": transform.get("scale"),
        "scale_bootstrap95": record.get("checks", {}).get("scale_bootstrap95"),
        "metric_cloud_path": str(metric_path) if metric_path and status in {"metric_estimated", "metric_validated"} else None,
        "target_frame": transform.get("target_frame"),
        "reasons": record.get("reasons", []),
        "guarantees": record.get("guarantees"),
    }


def generate_preview(
    run_directory: Path,
    *,
    max_points: int = DEFAULT_PREVIEW_MAX_POINTS,
    force: bool = False,
) -> dict[str, Any]:
    if not isinstance(max_points, int) or isinstance(max_points, bool) or not 1 <= max_points <= MAX_PREVIEW_MAX_POINTS:
        raise ValueError(f"Preview max_points must be between 1 and {MAX_PREVIEW_MAX_POINTS}")
    root = run_directory.expanduser().resolve(strict=True)
    summary = result_summary(root)
    if not summary["available"]:
        raise ValueError(summary["message"])
    cloud_path = Path(summary["cloud"]["path"])
    ply = summary["cloud"]
    cached = _valid_preview_metadata(root, ply, requested_max_points=max_points)
    if cached is not None and not force:
        return {**_preview_api_value(cached), "cache_reused": True}

    source_count = int(ply["point_count"])
    preview_count = min(source_count, max_points)
    record_size = _preview_record_size(ply["rgb_available"])
    data_path, metadata_path = _preview_paths(root)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=".cloud-preview.", dir=data_path.parent)
    written = 0
    source_offset = 0
    next_sample = ((2 * written + 1) * source_count) // (2 * preview_count)
    try:
        with os.fdopen(fd, "wb") as output:
            for xyz, rgb in iter_ply_vertex_chunks(cloud_path):
                chunk_end = source_offset + len(xyz)
                selected: list[int] = []
                while written < preview_count and next_sample < chunk_end:
                    selected.append(next_sample - source_offset)
                    written += 1
                    if written < preview_count:
                        next_sample = ((2 * written + 1) * source_count) // (2 * preview_count)
                if selected:
                    indices = np.asarray(selected, dtype=np.intp)
                    chosen_xyz = xyz[indices].astype("<f4", copy=False)
                    if ply["rgb_available"]:
                        if rgb is None:
                            raise ValueError("PLY RGB properties disappeared during preview generation")
                        records = np.empty(len(indices), dtype=np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,))]))
                        records["xyz"] = chosen_xyz
                        records["rgb"] = rgb[indices]
                        output.write(records.tobytes())
                    else:
                        output.write(chosen_xyz.tobytes())
                source_offset = chunk_end
        if written != preview_count:
            raise ValueError(f"PLY preview sampling read {written} of {preview_count} expected points")
        os.replace(temporary_name, data_path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise

    metadata = {
        "schema_version": PREVIEW_SCHEMA_VERSION,
        "source_sha256": ply["sha256"],
        "source_point_count": source_count,
        "preview_point_count": preview_count,
        "max_points": max_points,
        "sampling_method": SAMPLING_METHOD,
        "sampling_version": SAMPLING_VERSION,
        "rgb_available": ply["rgb_available"],
        "bounds": ply["bounds"],
        "record_size_bytes": record_size,
        "data_size_bytes": data_path.stat().st_size,
    }
    write_json(metadata_path, metadata)
    return {**_preview_api_value(metadata), "cache_reused": False}


def preview_data_path(run_directory: Path) -> tuple[Path, dict[str, Any]]:
    root = run_directory.expanduser().resolve(strict=True)
    summary = result_summary(root)
    if not summary["available"] or not summary["preview"]["available"]:
        raise ValueError("A valid point-cloud preview is not available")
    data_path, _metadata_path = _preview_paths(root)
    return data_path, summary["preview"]
