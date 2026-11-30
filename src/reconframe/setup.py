from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .colmap import discover_colmap
from .config import runtime_config_for, runtime_config_from_dict
from .errors import ColmapError
from .presets import resolve_preset_for_new_run


def gpu_inventory() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {
            "available": None, "status": "uncertain", "gpus": [],
            "message": "nvidia-smi is unavailable; NVIDIA GPU availability could not be verified",
        }
    command = [
        executable, "--query-gpu=index,uuid,name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {
            "available": None, "status": "uncertain", "gpus": [],
            "message": f"NVIDIA GPU availability could not be verified: {error}",
        }
    if process.returncode != 0:
        detail = process.stderr.strip() or process.stdout.strip()
        missing = "no devices were found" in detail.lower()
        return {
            "available": False if missing else None,
            "status": "unavailable" if missing else "uncertain", "gpus": [],
            "message": detail or "nvidia-smi failed; NVIDIA GPU availability could not be verified",
        }
    gpus = []
    for line in process.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 6:
            try:
                gpus.append({
                    "index": fields[0], "uuid": fields[1], "name": fields[2],
                    "total_vram_mib": int(fields[3]), "free_vram_mib": int(fields[4]),
                    "driver_version": fields[5],
                })
            except ValueError:
                return {
                    "available": None, "status": "uncertain", "gpus": [],
                    "message": f"nvidia-smi returned unparseable GPU information: {line!r}",
                }
        elif line.strip():
            return {
                "available": None, "status": "uncertain", "gpus": [],
                "message": f"nvidia-smi returned unparseable GPU information: {line!r}",
            }
    return {
        "available": bool(gpus), "status": "detected" if gpus else "unavailable", "gpus": gpus,
        "message": None if gpus else "No NVIDIA GPU detected",
    }


def requested_gpu_devices(config: Any) -> dict[str, str]:
    """Return the logical CUDA indices used by a full run, without changing its configuration."""
    requested = {"patchmatch": config.patch_match.gpu_index}
    if config.feature_extraction.use_gpu:
        requested["feature_extraction"] = config.feature_extraction.gpu_index
    if config.matching.use_gpu:
        requested["matching"] = config.matching.gpu_index
    return requested


def _resolve_visible_devices(gpus: list[dict[str, Any]], setting: str) -> tuple[list[dict[str, Any]] | None, str | None]:
    tokens = [token.strip() for token in setting.split(",") if token.strip()]
    if not tokens or tokens == ["-1"]:
        return [], None
    if "-1" in tokens:
        return None, "CUDA_VISIBLE_DEVICES mixes '-1' with device identifiers"
    if any(token.isdigit() for token in tokens) and any(not token.isdigit() for token in tokens):
        return None, "CUDA_VISIBLE_DEVICES mixes numeric and UUID identifiers whose physical uniqueness cannot be verified"
    resolved: list[dict[str, Any]] = []
    for token in tokens:
        # Numeric CUDA identifiers use CUDA's own physical enumeration, which need not match the
        # index printed by nvidia-smi. The detected count establishes that the identifier exists,
        # but no physical identity is claimed.
        if token.isdigit():
            if int(token) >= len(gpus):
                return None, f"CUDA_VISIBLE_DEVICES entry {token!r} exceeds the detected NVIDIA device count"
            resolved.append({"cuda_identifier": token, "physical_device": "not asserted"})
            continue
        matches = [gpu for gpu in gpus if token == gpu.get("uuid")]
        if not matches and token.startswith("GPU-"):
            matches = [gpu for gpu in gpus if str(gpu.get("uuid", "")).startswith(token)]
        if len(matches) != 1:
            return None, f"CUDA_VISIBLE_DEVICES entry {token!r} could not be mapped uniquely to nvidia-smi"
        resolved.append(matches[0])
    identities = [gpu.get("uuid") or ("cuda", gpu.get("cuda_identifier")) for gpu in resolved]
    if len(set(identities)) != len(resolved):
        return None, "CUDA_VISIBLE_DEVICES contains duplicate device identifiers"
    return resolved, None


def gpu_device_preflight(inventory: dict[str, Any], requested: dict[str, str]) -> dict[str, Any]:
    setting = os.environ.get("CUDA_VISIBLE_DEVICES")
    invalid = {stage: value for stage, value in requested.items() if not str(value).isdigit()}
    values = {stage: int(value) for stage, value in requested.items() if stage not in invalid}
    if setting is not None and (not setting.strip() or setting.strip() == "-1"):
        return {
            "status": "unavailable", "requested_devices": requested, "cuda_visible_devices": setting,
            "visible_device_count": 0, "message": "CUDA_VISIBLE_DEVICES hides all NVIDIA GPUs",
        }
    if inventory.get("available") is False:
        return {
            "status": "unavailable", "requested_devices": requested, "cuda_visible_devices": setting,
            "visible_device_count": 0, "message": inventory.get("message") or "No NVIDIA GPU is available",
        }
    if inventory.get("available") is not True:
        return {
            "status": "uncertain", "requested_devices": requested, "cuda_visible_devices": setting,
            "message": inventory.get("message") or "NVIDIA GPU availability could not be verified",
        }

    gpus = inventory.get("gpus") or []
    visible: list[dict[str, Any]] | None
    mapping_note: str | None = None
    if setting is None:
        visible = list(gpus)
        mapping_note = (
            "Logical CUDA indices were range-checked against the detected device count; physical mapping may "
            "differ because CUDA device ordering is runtime-controlled"
        )
    else:
        token_count = len([token for token in setting.split(",") if token.strip()])
        definitely_unavailable = {stage: index for stage, index in values.items() if index >= token_count}
        if definitely_unavailable:
            return {
                "status": "unavailable", "requested_devices": requested, "cuda_visible_devices": setting,
                "visible_device_count": token_count,
                "message": f"Requested CUDA device index is unavailable with at most {token_count} visible device(s): "
                           + ", ".join(f"{stage}={index}" for stage, index in definitely_unavailable.items()),
            }
        visible, mapping_error = _resolve_visible_devices(gpus, setting)
        if visible is None:
            return {
                "status": "uncertain", "requested_devices": requested, "cuda_visible_devices": setting,
                "message": mapping_error,
            }
    count = len(visible)
    unavailable = {stage: index for stage, index in values.items() if index >= count}
    if unavailable:
        return {
            "status": "unavailable", "requested_devices": requested, "cuda_visible_devices": setting,
            "visible_device_count": count,
            "message": f"Requested CUDA device index is unavailable with {count} visible device(s): "
                       + ", ".join(f"{stage}={index}" for stage, index in unavailable.items()),
        }
    if invalid:
        return {
            "status": "uncertain", "requested_devices": requested, "cuda_visible_devices": setting,
            "visible_device_count": count,
            "message": "Configured CUDA device values could not be checked as single logical indices: "
                       + ", ".join(f"{stage}={value!r}" for stage, value in invalid.items()),
        }
    selected = {
        stage: {"logical_index": index, **visible[index]} for stage, index in values.items()
    } if setting is not None else {
        stage: {"logical_index": index, "physical_device": "not asserted"} for stage, index in values.items()
    }
    return {
        "status": "verified", "requested_devices": requested, "cuda_visible_devices": setting,
        "visible_device_count": count, "selected_devices": selected, "mapping_note": mapping_note,
        "message": "Requested logical CUDA device indices are available",
    }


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
            "version_major": None, "version_status": "unverified",
        }
    match = re.match(r"^(\d+)(?:\.|$)", installation.version or "")
    major = int(match.group(1)) if match else None
    version_status = "supported" if major == 4 else "unsupported" if major is not None else "unverified"
    return {
        "available": True, "message": None, "cuda": installation.cuda,
        "version_major": major, "version_status": version_status, **installation.to_dict(),
    }


def evaluate_runtime_preflight(
    colmap: dict[str, Any], gpu: dict[str, Any], requested_devices: dict[str, str],
) -> dict[str, Any]:
    device = gpu_device_preflight(gpu, requested_devices)
    blocked: list[str] = []
    warnings: list[str] = []
    if not colmap.get("available"):
        blocked.append(
            (colmap.get("message") or "COLMAP is not available")
            + ". Configure a COLMAP executable in Reconstruction Setup or add 'colmap' to PATH"
        )
    else:
        if colmap.get("cuda") is False:
            blocked.append("The selected COLMAP was built without CUDA or does not report CUDA support")
        if colmap.get("version_status") == "unsupported":
            blocked.append(
                f"COLMAP {colmap.get('version')} is unsupported; ReconFrame requires the supported COLMAP 4.x contract"
            )
        elif colmap.get("version_status") != "supported":
            warnings.append("The COLMAP major version could not be verified against the supported 4.x contract")
    if device["status"] == "unavailable":
        blocked.append(device["message"])
    elif device["status"] == "uncertain":
        warnings.append(device["message"])
    status = "blocked" if blocked else "uncertain" if warnings else "ready"
    return {
        "status": status, "checks_completed": True, "requested_cuda_device": device,
        "blocking_reasons": blocked, "warnings": warnings,
        "resource_sufficiency": "unknown",
        "resource_message": "GPU detection and current free-space readings do not prove that RAM, VRAM, or disk space is sufficient for this dataset.",
    }


def runtime_preflight(executable: str | None, requested_devices: dict[str, str]) -> dict[str, Any]:
    """Collect COLMAP, GPU, and requested logical-device capabilities for setup and admission checks."""
    colmap, gpu = colmap_preflight(executable), gpu_inventory()
    return {
        "colmap": colmap, "gpu": gpu,
        "runtime": evaluate_runtime_preflight(colmap, gpu, requested_devices),
    }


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
    requested_devices = requested_gpu_devices(resolution["configuration"])
    resources = runtime_resources or runtime_preflight(runtime.colmap.executable, requested_devices)
    if "runtime" not in resources:
        resources = {
            **resources,
            "runtime": evaluate_runtime_preflight(resources["colmap"], resources["gpu"], requested_devices),
        }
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
            "runtime": resources["runtime"],
            "disk": {"path": str(existing), "free_bytes": disk.free, "total_bytes": disk.total},
            "raw_depth_normal_data_scale_bytes": raw_map_bytes,
            "storage_note": "Approximate map payload only. Undistorted dimensions and registration coverage may differ. "
                            "Workspace copies and other outputs are additional. Detected free disk and VRAM are snapshots; "
                            "dataset-specific RAM, VRAM, and disk sufficiency remain unknown.",
        },
    }
