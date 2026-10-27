from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .colmap import discover_colmap, patch_match_command
from .dense import validate_dense_workspace
from .errors import GpuPreflightError, WorkspaceError
from .execution import check_cancelled, outcome_status
from .gpu_memory import classify_gpu_failure
from .runner import CommandRunner
from .sparse import _load_run, _validate_diagnostics
from .sparse_model import analyze_sparse_root
from .util.hashing import sha256_file
from .util.json_io import write_json
from .workspace import record_resolved_environment


def _now() -> str:
    return datetime.now(UTC).isoformat()


def gpu_preflight(gpu_index: str, colmap_banner: str) -> dict[str, Any]:
    if "with CUDA" not in colmap_banner:
        raise GpuPreflightError("The resolved COLMAP build does not report CUDA support")
    executable = shutil.which("nvidia-smi")
    if executable is None:
        raise GpuPreflightError("nvidia-smi is unavailable; cannot verify the requested CUDA device")
    command = [
        executable,
        "--query-gpu=index,uuid,name,driver_version,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise GpuPreflightError(f"Could not query NVIDIA GPUs: {error}") from error
    if result.returncode != 0:
        raise GpuPreflightError(f"nvidia-smi failed with exit status {result.returncode}: {result.stderr.strip()[:500]}")
    gpus = []
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",", 5)]
        if len(fields) != 6:
            raise GpuPreflightError(f"Could not parse nvidia-smi output: {line!r}")
        try:
            gpus.append({
                "physical_index": int(fields[0]), "uuid": fields[1], "name": fields[2],
                "driver_version": fields[3], "memory_total_mib": int(fields[4]),
                "memory_free_mib": int(fields[5]),
            })
        except ValueError as error:
            raise GpuPreflightError(f"Could not parse nvidia-smi numeric fields: {line!r}") from error
    visible_setting = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_setting is None:
        visible = sorted(gpus, key=lambda gpu: gpu["physical_index"])
    else:
        tokens = [token.strip() for token in visible_setting.split(",") if token.strip() and token.strip() != "-1"]
        by_index = {str(gpu["physical_index"]): gpu for gpu in gpus}
        by_uuid = {gpu["uuid"]: gpu for gpu in gpus}
        visible = [by_index.get(token) or by_uuid.get(token) for token in tokens]
        if any(gpu is None for gpu in visible):
            raise GpuPreflightError(f"CUDA_VISIBLE_DEVICES contains an NVIDIA device not reported by nvidia-smi: {visible_setting}")
    requested = int(gpu_index)
    if requested >= len(visible):
        raise GpuPreflightError(
            f"Requested CUDA device {gpu_index} is unavailable; {len(visible)} device(s) are visible"
        )
    selected = dict(visible[requested])
    selected["logical_index"] = requested
    return {
        "status": "passed",
        "nvidia_smi": executable,
        "cuda_visible_devices": visible_setting,
        "visible_device_count": len(visible),
        "visible_devices": visible,
        "selected_device": selected,
    }


def _disk_preflight(
    root: Path,
    dense: dict[str, Any],
    max_image_size: int,
    consistency_mode: str,
) -> dict[str, Any]:
    pixel_count = 0
    for item in dense["image_dimensions"]:
        width, height = item["undistorted_dimensions"]
        scale = min(1.0, max_image_size / max(width, height))
        pixel_count += max(1, round(width * scale)) * max(1, round(height * scale))
    # Geometric consistency in COLMAP first creates photometric maps and then a
    # second geometric set. Both remain in the workspace.
    map_pass_count = 2 if consistency_mode == "geometric" else 1
    map_payload_lower_bound = pixel_count * 4 * 4 * map_pass_count
    input_copy_bytes = int(dense["workspace_size_bytes"])
    lower_bound = input_copy_bytes + map_payload_lower_bound
    usage = shutil.disk_usage(root)
    result = {
        "free_bytes_before_attempt": usage.free,
        "dense_input_copy_bytes": input_copy_bytes,
        "uncompressed_map_payload_lower_bound_bytes": map_payload_lower_bound,
        "map_pass_count": map_pass_count,
        "obvious_minimum_required_bytes": lower_bound,
        "status": "sufficient" if usage.free >= lower_bound else "insufficient",
    }
    if usage.free < lower_bound:
        raise WorkspaceError(
            f"Insufficient disk space for PatchMatch: {usage.free} bytes free, while the dense input copy and uncompressed map payload require at least {lower_bound} bytes"
        )
    return result


def read_map_header(path: Path, expected_channels: int) -> dict[str, int]:
    try:
        with path.open("rb") as handle:
            header = bytearray()
            while header.count(b"&") < 3 and len(header) < 100:
                byte = handle.read(1)
                if not byte:
                    break
                header.extend(byte)
    except OSError as error:
        raise WorkspaceError(f"Could not read PatchMatch map {path}: {error}") from error
    try:
        text = header.decode("ascii")
        parts = text.split("&")
        if len(parts) < 4:
            raise ValueError("missing separators")
        width, height, channels = (int(parts[index]) for index in range(3))
    except (UnicodeDecodeError, ValueError) as error:
        raise WorkspaceError(f"Malformed COLMAP map header: {path}") from error
    if width <= 0 or height <= 0 or channels != expected_channels:
        raise WorkspaceError(
            f"Invalid COLMAP map dimensions/channels in {path}: {width}x{height}x{channels}"
        )
    expected_size = len(header) + width * height * channels * 4
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise WorkspaceError(
            f"COLMAP map payload size differs from its header for {path}: {actual_size} bytes, expected {expected_size}"
        )
    return {"width": width, "height": height, "channels": channels, "size_bytes": actual_size}


def validate_patchmatch_workspace(
    workspace: Path,
    *,
    selected_model: str,
    selected_sparse: dict[str, Any],
    manifest: dict[str, Any],
    config: Any,
    dense_diagnostics: dict[str, Any],
) -> dict[str, Any]:
    validate_dense_workspace(
        workspace,
        selected_model=selected_model,
        selected_sparse=selected_sparse,
        input_manifest=manifest,
        dense_config=config.dense,
    )
    mode = config.patch_match.consistency_mode
    expected_dimensions = {
        item["image_name"]: item["undistorted_dimensions"] for item in dense_diagnostics["image_dimensions"]
    }
    expected_names = set(expected_dimensions)
    depth_root, normal_root = workspace / "stereo/depth_maps", workspace / "stereo/normal_maps"
    per_image, missing_depth, missing_normal = [], [], []
    depth_size = normal_size = 0
    for name in sorted(expected_names):
        relative = Path(f"{name}.{mode}.bin")
        depth_path, normal_path = depth_root / relative, normal_root / relative
        depth = normal = None
        if depth_path.is_file():
            depth = read_map_header(depth_path, 1)
            depth_size += depth["size_bytes"]
        else:
            missing_depth.append(name)
        if normal_path.is_file():
            normal = read_map_header(normal_path, 3)
            normal_size += normal["size_bytes"]
        else:
            missing_normal.append(name)
        if depth and normal:
            if (depth["width"], depth["height"]) != (normal["width"], normal["height"]):
                raise WorkspaceError(f"Depth and normal map dimensions differ for {name!r}")
            image_width, image_height = expected_dimensions[name]
            if depth["width"] > image_width or depth["height"] > image_height or max(depth["width"], depth["height"]) > config.patch_match.max_image_size:
                raise WorkspaceError(f"PatchMatch map dimensions are inconsistent with image {name!r}")
        per_image.append({"image_name": name, "depth": depth, "normal": normal})
    suffix = f".{mode}.bin"
    actual_depth = {path.relative_to(depth_root).as_posix()[:-len(suffix)] for path in depth_root.rglob(f"*{suffix}")}
    actual_normal = {path.relative_to(normal_root).as_posix()[:-len(suffix)] for path in normal_root.rglob(f"*{suffix}")}
    extras = sorted((actual_depth | actual_normal) - expected_names)
    if extras:
        raise WorkspaceError(f"PatchMatch output contains maps for unexpected images: {extras}")
    if missing_depth or missing_normal:
        raise WorkspaceError(
            f"PatchMatch output coverage is incomplete; missing depth maps={missing_depth}, missing normal maps={missing_normal}"
        )
    return {
        "consistency_mode": mode,
        "selected_sparse_model": selected_model,
        "expected_image_count": len(expected_names),
        "depth_map_count": len(actual_depth),
        "normal_map_count": len(actual_normal),
        "missing_depth_maps": missing_depth,
        "missing_normal_maps": missing_normal,
        "per_image_outputs": per_image,
        "total_depth_map_size_bytes": depth_size,
        "total_normal_map_size_bytes": normal_size,
        "workspace_size_bytes": sum(path.stat().st_size for path in workspace.rglob("*") if path.is_file()),
        "consistency_graph_validation": "not_performed",
    }


def _structural_keys() -> tuple[str, ...]:
    return (
        "consistency_mode", "selected_sparse_model", "expected_image_count", "depth_map_count",
        "normal_map_count", "missing_depth_maps", "missing_normal_maps", "per_image_outputs",
        "total_depth_map_size_bytes", "total_normal_map_size_bytes", "workspace_size_bytes",
        "consistency_graph_validation",
    )


def run_patchmatch(*, run_directory: Path, resume: bool = False) -> dict[str, Any]:
    root, run_path, run, artifacts, config, manifest, stages = _load_run(run_directory)
    sparse_root = root / artifacts["sparse"]
    sparse_path, poses_path = root / artifacts["sparse_diagnostics"], root / artifacts["camera_poses"]
    sparse, poses = analyze_sparse_root(sparse_root, {image["relative_path"] for image in manifest["images"]})
    selected, _mode = _validate_diagnostics(sparse, poses, sparse_path, poses_path)
    if selected is None:
        raise WorkspaceError("PatchMatch requires a resolved selected sparse model")
    selected = str(selected)
    selected_sparse = next(model for model in sparse["models"] if model["model_id"] == selected)
    dense_root = root / artifacts.get("dense", "colmap/dense")
    dense_path = root / artifacts.get("dense_workspace_diagnostics", "diagnostics/dense_workspace.json")
    if not stages.completed("dense_preparation", (dense_root, dense_path)):
        raise WorkspaceError("PatchMatch requires a completed dense_preparation stage")
    stored_dense = json.loads(dense_path.read_text(encoding="utf-8"))
    if stored_dense.get("selected_sparse_model") != selected:
        raise WorkspaceError(
            f"Dense workspace was prepared from sparse model {stored_dense.get('selected_sparse_model')!r}, but the run now selects {selected!r}"
        )
    dense_diagnostics = validate_dense_workspace(
        dense_root, selected_model=selected, selected_sparse=selected_sparse,
        input_manifest=manifest, dense_config=config.dense,
    )
    if stored_dense != dense_diagnostics:
        raise WorkspaceError("Dense preparation diagnostics are inconsistent with the canonical dense workspace")
    dense_digest = sha256_file(dense_path)
    installation = discover_colmap(config.colmap.executable)
    artifacts.setdefault("dense_stereo", "colmap/dense-stereo")
    artifacts.setdefault("patchmatch_diagnostics", "diagnostics/patchmatch.json")
    run["artifacts"] = artifacts
    canonical = root / artifacts["dense_stereo"]
    diagnostics_path = root / artifacts["patchmatch_diagnostics"]
    promotion_record = root / "state/patchmatch-promotion.json"
    if stages.completed("patchmatch_stereo", (canonical, diagnostics_path)):
        structural = validate_patchmatch_workspace(canonical, selected_model=selected, selected_sparse=selected_sparse, manifest=manifest, config=config, dense_diagnostics=dense_diagnostics)
        stored = json.loads(diagnostics_path.read_text(encoding="utf-8"))
        if stored.get("dense_diagnostics_sha256") != dense_digest or stored.get("resolved_configuration") != config.patch_match.__dict__:
            raise WorkspaceError("PatchMatch dependency or resolved configuration differs from the completed stage")
        if any(stored.get(key) != structural.get(key) for key in _structural_keys()):
            raise WorkspaceError("PatchMatch diagnostics are inconsistent with the canonical workspace")
        record_resolved_environment(root, artifacts, config, installation)
        run.pop("last_error", None)
        run.update(status="patchmatch_complete", updated_at=_now(), patchmatch=stored)
        write_json(run_path, run)
        return run
    if stages.get("patchmatch_stereo") is not None and not resume:
        raise WorkspaceError("PatchMatch was already attempted; use --resume to make a new preserved attempt")
    if canonical.exists():
        stage, record = stages.get("patchmatch_stereo") or {}, json.loads(promotion_record.read_text(encoding="utf-8")) if promotion_record.is_file() else {}
        if record.get("attempt") != stage.get("attempt") or record.get("status") not in {"ready", "promoted"}:
            raise WorkspaceError("Canonical PatchMatch output exists without a recoverable promotion record")
        stored = record.get("diagnostics", {})
        if stored.get("dense_diagnostics_sha256") != dense_digest or stored.get("selected_sparse_model") != selected:
            raise WorkspaceError("Recoverable PatchMatch output does not match the current dense dependency")
        structural = validate_patchmatch_workspace(canonical, selected_model=selected, selected_sparse=selected_sparse, manifest=manifest, config=config, dense_diagnostics=dense_diagnostics)
        if any(stored.get(key) != structural.get(key) for key in _structural_keys()):
            raise WorkspaceError("Recovered PatchMatch workspace differs from its promotion record")
        record_resolved_environment(root, artifacts, config, installation)
        write_json(diagnostics_path, stored)
        stages.complete("patchmatch_stereo", [artifacts["dense_stereo"], artifacts["patchmatch_diagnostics"]], stored)
        write_json(promotion_record, {**record, "status": "complete", "recovered_at": _now()})
        run.pop("last_error", None)
        run.update(status="patchmatch_complete", updated_at=_now(), patchmatch=stored)
        write_json(run_path, run)
        return run

    record_resolved_environment(root, artifacts, config, installation)
    attempt_number = stages.begin("patchmatch_stereo")
    attempt = root / "colmap" / f"patchmatch-attempt-{attempt_number:02d}"
    if attempt.exists():
        error = WorkspaceError(f"Refusing to overwrite existing PatchMatch attempt: {attempt}")
        stages.fail("patchmatch_stereo", error)
        raise error
    preflight_path = root / "diagnostics/patchmatch_preflight.json"
    runner = CommandRunner(root)
    try:
        gpu = gpu_preflight(config.patch_match.gpu_index, installation.banner)
        disk = _disk_preflight(
            root,
            dense_diagnostics,
            config.patch_match.max_image_size,
            config.patch_match.consistency_mode,
        )
        preflight = {"schema_version": 1, "captured_at": _now(), "gpu": gpu, "disk": disk, "colmap": installation.to_dict()}
        write_json(preflight_path, preflight)
        shutil.copytree(dense_root, attempt, symlinks=False, copy_function=shutil.copy2)
        command = patch_match_command(installation, config, workspace_path=attempt)
        started = time.monotonic()
        runner.run(command, "patch_match_stereo")
        runtime = time.monotonic() - started
        structural = validate_patchmatch_workspace(attempt, selected_model=selected, selected_sparse=selected_sparse, manifest=manifest, config=config, dense_diagnostics=dense_diagnostics)
        diagnostics = {
            "schema_version": 1, **structural, "runtime_seconds": runtime,
            "gpu": gpu, "disk_preflight": disk, "colmap": installation.to_dict(),
            "resolved_configuration": config.patch_match.__dict__, "exact_argv": command,
            "dense_diagnostics_sha256": dense_digest,
        }
        record = {"schema_version": 1, "attempt": attempt_number, "status": "ready", "diagnostics": diagnostics}
        write_json(promotion_record, record)
        check_cancelled()
        os.replace(attempt, canonical)
        write_json(promotion_record, {**record, "status": "promoted", "promoted_at": _now()})
        promoted = validate_patchmatch_workspace(canonical, selected_model=selected, selected_sparse=selected_sparse, manifest=manifest, config=config, dense_diagnostics=dense_diagnostics)
        if any(diagnostics.get(key) != promoted.get(key) for key in _structural_keys()):
            raise WorkspaceError("Canonical PatchMatch workspace differs after atomic promotion")
        write_json(diagnostics_path, diagnostics)
        stages.complete("patchmatch_stereo", [artifacts["dense_stereo"], artifacts["patchmatch_diagnostics"]], diagnostics)
        write_json(promotion_record, {**record, "status": "complete", "completed_at": _now()})
    except BaseException as caught:
        error = classify_gpu_failure(caught, getattr(runner, "session_logs", ()), "PatchMatch stereo")
        stages.fail("patchmatch_stereo", error)
        run.update(status=outcome_status(error), updated_at=_now(), last_error=f"{type(error).__name__}: {error}")
        write_json(run_path, run)
        if error is caught:
            raise
        raise error from caught
    run.pop("last_error", None)
    run.update(status="patchmatch_complete", updated_at=_now(), patchmatch=diagnostics)
    write_json(run_path, run)
    return run
