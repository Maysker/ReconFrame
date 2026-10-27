from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _elapsed(value: dict[str, Any]) -> float | None:
    try:
        return max(0.0, (datetime.fromisoformat(value["finished_at"]) - datetime.fromisoformat(value["started_at"])).total_seconds())
    except (KeyError, TypeError, ValueError):
        return None


def summarize_run(run_directory: Path) -> dict[str, Any]:
    root = run_directory.expanduser().resolve(strict=True)
    run = _read(root / "run.json")
    artifacts = run.get("artifacts", {})
    resolved = _read(root / artifacts.get("resolved_config", "config/resolved.json"))
    states = _read(root / artifacts.get("stage_state", "state/stages.json")).get("stages", {})
    sparse = _read(root / artifacts.get("sparse_diagnostics", "diagnostics/sparse.json"))
    dense = _read(root / artifacts.get("dense_diagnostics", "diagnostics/dense.json"))
    selected = sparse.get("selected_model")
    models = sparse.get("models", {})
    model = models.get(str(selected), {}) if isinstance(models, dict) else next(
        (item for item in models if str(item.get("model_id")) == str(selected)), {})
    registered = model.get("registered_image_count")
    unregistered = model.get("unregistered_image_count")
    total_images = (registered + unregistered) if isinstance(registered, int) and isinstance(unregistered, int) else None
    stage_runtimes = {name: seconds for name, value in states.items() if (seconds := _elapsed(value)) is not None}
    disk_usage = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    return {
        "schema_version": 1, "run_directory": str(root), "preset": run.get("preset"),
        "stage_runtimes_seconds": stage_runtimes, "total_stage_runtime_seconds": sum(stage_runtimes.values()),
        "working_resolution": resolved.get("dense", {}).get("max_image_size"),
        "patchmatch_mode": resolved.get("patch_match", {}).get("consistency_mode"),
        "run_disk_usage_bytes": disk_usage,
        "fused_point_count": dense.get("point_count") or dense.get("vertex_count") or dense.get("fused_point_count"),
        "output_ply_size_bytes": dense.get("file_size_bytes"),
        "sparse_registered_images": registered,
        "sparse_unregistered_images": unregistered,
        "sparse_registration_percent": (registered / total_images * 100) if total_images else None,
        "sparse_mean_reprojection_error": model.get("mean_reprojection_error"),
    }
