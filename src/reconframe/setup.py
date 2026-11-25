from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from .colmap import discover_colmap
from .config import runtime_config_for, runtime_config_from_dict
from .errors import ColmapError
from .presets import resolve_preset_for_new_run


def gpu_inventory() -> dict[str, Any]:
    command = [
        "nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"available": False, "gpus": [], "message": f"GPU information unavailable: {error}"}
    if process.returncode != 0:
        return {"available": False, "gpus": [], "message": process.stderr.strip() or "No NVIDIA GPU detected"}
    gpus = []
    for line in process.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 5:
            try:
                gpus.append({
                    "index": fields[0], "name": fields[1], "total_vram_mib": int(fields[2]),
                    "free_vram_mib": int(fields[3]), "driver_version": fields[4],
                })
            except ValueError:
                continue
    return {"available": bool(gpus), "gpus": gpus, "message": None if gpus else "No NVIDIA GPU detected"}


def _scaled_pixels(width: int, height: int, maximum: int) -> int:
    scale = min(1.0, maximum / max(width, height))
    return max(1, round(width * scale)) * max(1, round(height * scale))


def colmap_preflight(executable: str | None) -> dict[str, Any]:
    try:
        installation = discover_colmap(executable)
    except ColmapError as error:
        return {
            "available": False, "executable": executable, "version": None,
            "source": "configured" if executable else "PATH", "message": str(error), "cuda": None,
        }
    return {"available": True, "message": None, "cuda": installation.cuda, **installation.to_dict()}


def runtime_preflight(executable: str | None) -> dict[str, Any]:
    """Collect preset-independent runtime capabilities for setup previews."""
    return {"colmap": colmap_preflight(executable), "gpu": gpu_inventory()}


def setup_preview(
    audit: dict[str, Any], preset_name: str, custom_configuration: dict[str, Any] | None,
    output_directory: Path, runtime_configuration: dict[str, Any] | None = None,
    runtime_resources: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resolution = resolve_preset_for_new_run(preset_name, custom_configuration)
    resolved = resolution["resolved_configuration"]
    runtime = (
        runtime_config_from_dict(runtime_configuration)
        if runtime_configuration is not None else runtime_config_for(resolution["configuration"])
    )
    resources = runtime_resources or runtime_preflight(runtime.colmap.executable)
    colmap = resources["colmap"]
    decoded = [image for image in audit.get("images", []) if image.get("decode_success")]
    resolutions = sorted({
        (int(image.get("orientation_corrected_width") or image["width"]),
         int(image.get("orientation_corrected_height") or image["height"]))
        for image in decoded
    })
    cameras = sorted({
        " / ".join(str(value) for value in (
            (image.get("exif") or {}).get("camera_make"),
            (image.get("exif") or {}).get("camera_model"),
            (image.get("exif") or {}).get("lens_model"),
        ) if value)
        for image in decoded
    } - {""})
    target = output_directory.expanduser().resolve()
    existing = next((parent for parent in (target, *target.parents) if parent.exists()), Path("/"))
    disk = shutil.disk_usage(existing)
    maximum = int(resolved["dense"]["max_image_size"])
    patch_match = resolved["patch_match"]
    map_maximum = min(maximum, int(patch_match["max_image_size"]))
    # Each pass writes float32 depth and three float32 normal channels. Geometric keeps both passes.
    bytes_per_pixel = 32 if patch_match["consistency_mode"] == "geometric" else 16
    raw_map_bytes = sum(_scaled_pixels(int(i["width"]), int(i["height"]), map_maximum) for i in decoded) * bytes_per_pixel
    return {
        "preset": resolution["preset"],
        "requested_configuration": resolution["requested_configuration"],
        "resolved_configuration": resolved,
        "requested_runtime_configuration": runtime.to_dict(),
        "resolved_runtime": {
            "schema_version": 1,
            "colmap": {key: value for key, value in colmap.items() if key not in {"available", "message"}},
        } if colmap["available"] else None,
        "dataset": {
            "source_root": audit.get("source_root"), "image_count": len(decoded),
            "resolutions": [list(item) for item in resolutions],
            "camera_group_count": len(audit.get("camera_groups", [])), "detected_cameras": cameras,
            "source_bytes": sum(int(image.get("file_size_bytes") or 0) for image in decoded),
        },
        "effective": {
            "dense_working_resolution": maximum,
            "matching_strategy": resolved["matching"]["strategy"],
            "patchmatch_consistency_mode": resolved["patch_match"]["consistency_mode"],
        },
        "resources": {
            "colmap": colmap,
            "gpu": resources["gpu"],
            "disk": {"path": str(existing), "free_bytes": disk.free, "total_bytes": disk.total},
            "raw_depth_normal_data_scale_bytes": raw_map_bytes,
            "storage_note": "Approximate map payload only. Undistorted dimensions and registration coverage may differ. "
                            "Workspace copies and other outputs are additional. This figure does not estimate RAM or VRAM.",
        },
    }
