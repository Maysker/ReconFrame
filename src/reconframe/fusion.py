from __future__ import annotations

import json
import os
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .colmap import discover_colmap, stereo_fusion_command
from .errors import WorkspaceError
from .execution import check_cancelled, outcome_status
from .patchmatch import _structural_keys, read_map_header, validate_patchmatch_workspace
from .ply import validate_ply
from .runner import CommandRunner
from .sparse import _load_run, _validate_diagnostics
from .sparse_model import analyze_sparse_root
from .util.hashing import sha256_file
from .util.json_io import write_json
from .workspace import record_resolved_environment


def _now() -> str:
    return datetime.now(UTC).isoformat()


def resolve_fusion_settings(config: Any, patchmatch_mode: str) -> dict[str, Any]:
    fusion = config.fusion
    return {
        "input_type": fusion.input_type or patchmatch_mode,
        "min_num_pixels": fusion.min_num_pixels,
        "max_reprojection_error": fusion.max_reprojection_error,
        "max_depth_error": fusion.max_depth_error,
        "max_normal_error": fusion.max_normal_error,
    }


def _validate_inputs(
    root: Path,
    artifacts: dict[str, str],
    config: Any,
    manifest: dict[str, Any],
    stages: Any,
) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], str]:
    sparse_root = root / artifacts["sparse"]
    sparse_path = root / artifacts["sparse_diagnostics"]
    poses_path = root / artifacts["camera_poses"]
    sparse, poses = analyze_sparse_root(
        sparse_root, {image["relative_path"] for image in manifest["images"]}
    )
    selected, _selection_mode = _validate_diagnostics(sparse, poses, sparse_path, poses_path)
    if selected is None:
        raise WorkspaceError("Stereo fusion requires a resolved selected sparse model")
    selected = str(selected)
    selected_sparse = next(model for model in sparse["models"] if model["model_id"] == selected)
    workspace = root / artifacts.get("dense_stereo", "colmap/dense-stereo")
    patch_path = root / artifacts.get("patchmatch_diagnostics", "diagnostics/patchmatch.json")
    if not stages.completed("patchmatch_stereo", (workspace, patch_path)):
        raise WorkspaceError("Stereo fusion requires a completed PatchMatch stage")
    dense_path = root / artifacts.get("dense_workspace_diagnostics", "diagnostics/dense_workspace.json")
    if not dense_path.is_file():
        raise WorkspaceError("Dense workspace diagnostics are missing")
    dense = json.loads(dense_path.read_text(encoding="utf-8"))
    stored_patch = json.loads(patch_path.read_text(encoding="utf-8"))
    if stored_patch.get("selected_sparse_model") != selected:
        raise WorkspaceError("PatchMatch output was produced from a different sparse selection")
    if stored_patch.get("dense_diagnostics_sha256") != sha256_file(dense_path):
        raise WorkspaceError("PatchMatch dense-preparation dependency identity has changed")
    if stored_patch.get("resolved_configuration") != config.patch_match.__dict__:
        raise WorkspaceError("PatchMatch resolved configuration has changed")
    structural = validate_patchmatch_workspace(
        workspace,
        selected_model=selected,
        selected_sparse=selected_sparse,
        manifest=manifest,
        config=config,
        dense_diagnostics=dense,
    )
    if any(stored_patch.get(key) != structural.get(key) for key in _structural_keys()):
        raise WorkspaceError("PatchMatch diagnostics are inconsistent with the canonical workspace")
    dependency_sha256 = sha256_file(patch_path)
    return selected, selected_sparse, dense, stored_patch, dependency_sha256


def validate_fusion_maps(
    workspace: Path,
    patchmatch_diagnostics: dict[str, Any],
    input_type: str,
) -> dict[str, Any]:
    names = [item["image_name"] for item in patchmatch_diagnostics["per_image_outputs"]]
    depth_root = workspace / "stereo/depth_maps"
    normal_root = workspace / "stereo/normal_maps"
    missing_depth: list[str] = []
    missing_normal: list[str] = []
    total_pixels = 0
    total_depth_bytes = 0
    total_normal_bytes = 0
    for name in names:
        relative = Path(f"{name}.{input_type}.bin")
        depth_path = depth_root / relative
        normal_path = normal_root / relative
        if not depth_path.is_file():
            missing_depth.append(name)
        if not normal_path.is_file():
            missing_normal.append(name)
        if depth_path.is_file() and normal_path.is_file():
            depth = read_map_header(depth_path, 1)
            normal = read_map_header(normal_path, 3)
            if (depth["width"], depth["height"]) != (normal["width"], normal["height"]):
                raise WorkspaceError(f"Fusion depth and normal dimensions differ for {name!r}")
            total_pixels += depth["width"] * depth["height"]
            total_depth_bytes += depth["size_bytes"]
            total_normal_bytes += normal["size_bytes"]
    if missing_depth or missing_normal:
        raise WorkspaceError(
            f"Fusion input maps are incomplete for {input_type}; "
            f"missing depth maps={missing_depth}, missing normal maps={missing_normal}"
        )
    return {
        "input_type": input_type,
        "input_image_count": len(names),
        "depth_map_count": len(names),
        "normal_map_count": len(names),
        "total_depth_pixels": total_pixels,
        "total_depth_map_size_bytes": total_depth_bytes,
        "total_normal_map_size_bytes": total_normal_bytes,
    }


def _disk_preflight(root: Path, maps: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    usage = shutil.disk_usage(root)
    possible_points = maps["total_depth_pixels"] // settings["min_num_pixels"]
    heuristic_bytes = possible_points * 64
    # The heuristic can be deliberately high, so it is warning-only. Refuse
    # execution only when even a useful dense output has no practical room.
    clearly_insufficient_bytes = 64 * 1024 * 1024
    result = {
        "free_bytes_before": usage.free,
        "total_bytes": usage.total,
        "depth_pixel_count": maps["total_depth_pixels"],
        "heuristic_output_bytes": heuristic_bytes,
        "heuristic_note": "Diagnostic upper estimate from depth pixels/minimum observations at 64 bytes per point; not a hard requirement.",
        "warning": usage.free < heuristic_bytes,
        "hard_minimum_bytes": clearly_insufficient_bytes,
    }
    if usage.free < clearly_insufficient_bytes:
        raise WorkspaceError(
            f"Insufficient disk space for a useful fusion output: {usage.free} bytes free"
        )
    return result


def _ply_keys() -> tuple[str, ...]:
    return (
        "format", "point_count", "file_size_bytes", "sha256", "bounds",
        "vertex_properties", "rgb_available", "normals_available",
        "expected_file_size_bytes", "payload_size_validated", "xyz_finite",
    )


def run_fusion(*, run_directory: Path, resume: bool = False) -> dict[str, Any]:
    root, run_path, run, artifacts, config, manifest, stages = _load_run(run_directory)
    artifacts.setdefault("dense_stereo", "colmap/dense-stereo")
    artifacts.setdefault("patchmatch_diagnostics", "diagnostics/patchmatch.json")
    artifacts.setdefault("point_cloud", "outputs/cloud.ply")
    artifacts.setdefault("dense_diagnostics", "diagnostics/dense.json")
    run["artifacts"] = artifacts
    selected, _selected_sparse, _dense, patch, patch_digest = _validate_inputs(
        root, artifacts, config, manifest, stages
    )
    settings = resolve_fusion_settings(config, patch["consistency_mode"])
    workspace = root / artifacts["dense_stereo"]
    maps = validate_fusion_maps(workspace, patch, settings["input_type"])
    installation = discover_colmap(config.colmap.executable)
    canonical = root / artifacts["point_cloud"]
    diagnostics_path = root / artifacts["dense_diagnostics"]
    promotion_record = root / "state/fusion-promotion.json"

    if stages.completed("stereo_fusion", (canonical, diagnostics_path)):
        ply = validate_ply(canonical)
        stored = json.loads(diagnostics_path.read_text(encoding="utf-8"))
        if stored.get("patchmatch_diagnostics_sha256") != patch_digest:
            raise WorkspaceError("PatchMatch dependency identity differs from the completed fusion stage")
        if stored.get("resolved_configuration") != settings:
            raise WorkspaceError("Fusion configuration differs from the completed stage")
        if any(stored.get(key) != ply.get(key) for key in _ply_keys()):
            raise WorkspaceError("Dense diagnostics are inconsistent with the canonical point cloud")
        record_resolved_environment(root, artifacts, config, installation)
        run.pop("last_error", None)
        run.update(status="complete", updated_at=_now(), dense=stored)
        write_json(run_path, run)
        return run
    if stages.get("stereo_fusion") is not None and not resume:
        raise WorkspaceError("Stereo fusion was already attempted; use --resume to make a new preserved attempt")
    if canonical.exists():
        stage = stages.get("stereo_fusion") or {}
        record = json.loads(promotion_record.read_text(encoding="utf-8")) if promotion_record.is_file() else {}
        if record.get("attempt") != stage.get("attempt") or record.get("status") not in {"ready", "promoted"}:
            raise WorkspaceError("Canonical point cloud exists without a recoverable fusion promotion record")
        stored = record.get("diagnostics", {})
        if stored.get("patchmatch_diagnostics_sha256") != patch_digest or stored.get("resolved_configuration") != settings:
            raise WorkspaceError("Recoverable point cloud does not match current fusion dependencies")
        ply = validate_ply(canonical)
        if any(stored.get(key) != ply.get(key) for key in _ply_keys()):
            raise WorkspaceError("Recovered point cloud differs from its promotion record")
        record_resolved_environment(root, artifacts, config, installation)
        recovered_attempt = root / f"fusion-attempt-{int(stage['attempt']):02d}"
        recovered_visibility = recovered_attempt / "cloud.ply.vis"
        recovered_visibility.unlink(missing_ok=True)
        if recovered_attempt.is_dir() and not any(recovered_attempt.iterdir()):
            recovered_attempt.rmdir()
        stored["free_bytes_after"] = shutil.disk_usage(root).free
        write_json(diagnostics_path, stored)
        stages.complete("stereo_fusion", [artifacts["point_cloud"], artifacts["dense_diagnostics"]], stored)
        write_json(promotion_record, {**record, "status": "complete", "recovered_at": _now()})
        run.pop("last_error", None)
        run.update(status="complete", updated_at=_now(), dense=stored)
        write_json(run_path, run)
        return run

    record_resolved_environment(root, artifacts, config, installation)
    attempt_number = stages.begin("stereo_fusion")
    attempt = root / f"fusion-attempt-{attempt_number:02d}"
    attempt_cloud = attempt / "cloud.ply"
    if attempt.exists():
        error = WorkspaceError(f"Refusing to overwrite existing fusion attempt: {attempt}")
        stages.fail("stereo_fusion", error)
        raise error
    attempt.mkdir(parents=True)
    runner = CommandRunner(root)
    try:
        disk = _disk_preflight(root, maps, settings)
        command = stereo_fusion_command(
            installation,
            workspace_path=workspace,
            output_path=attempt_cloud,
            settings=settings,
        )
        started = time.monotonic()
        runner.run(command, "stereo_fusion")
        runtime = time.monotonic() - started
        ply = validate_ply(attempt_cloud)
        visibility_path = Path(str(attempt_cloud) + ".vis")
        diagnostics = {
            "schema_version": 1,
            **ply,
            "fusion_input_type": settings["input_type"],
            "runtime_seconds": runtime,
            "input_image_count": maps["input_image_count"],
            "selected_sparse_model": selected,
            "resolved_configuration": settings,
            "patchmatch_diagnostics_sha256": patch_digest,
            "patchmatch_workspace": artifacts["dense_stereo"],
            "output_artifact": artifacts["point_cloud"],
            "disk_preflight": disk,
            "transient_visibility_file_size_bytes": (
                visibility_path.stat().st_size if visibility_path.is_file() else None
            ),
            "exact_argv": command,
            "colmap": installation.to_dict(),
        }
        record = {"schema_version": 1, "attempt": attempt_number, "status": "ready", "diagnostics": diagnostics}
        write_json(promotion_record, record)
        canonical.parent.mkdir(parents=True, exist_ok=True)
        check_cancelled()
        os.replace(attempt_cloud, canonical)
        write_json(promotion_record, {**record, "status": "promoted", "promoted_at": _now()})
        promoted = validate_ply(canonical)
        if any(diagnostics.get(key) != promoted.get(key) for key in _ply_keys()):
            raise WorkspaceError("Canonical point cloud differs after atomic promotion")
        visibility_path.unlink(missing_ok=True)
        attempt.rmdir()
        diagnostics["free_bytes_after"] = shutil.disk_usage(root).free
        write_json(diagnostics_path, diagnostics)
        stages.complete("stereo_fusion", [artifacts["point_cloud"], artifacts["dense_diagnostics"]], diagnostics)
        write_json(promotion_record, {**record, "status": "complete", "completed_at": _now()})
    except BaseException as error:
        stages.fail("stereo_fusion", error)
        run.update(status=outcome_status(error), updated_at=_now(), last_error=f"{type(error).__name__}: {error}")
        write_json(run_path, run)
        raise
    run.pop("last_error", None)
    run.update(status="complete", updated_at=_now(), dense=diagnostics)
    write_json(run_path, run)
    return run
