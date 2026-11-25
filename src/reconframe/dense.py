from __future__ import annotations

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

from .colmap import discover_colmap, image_undistorter_command
from .errors import SparseModelError, WorkspaceError
from .execution import check_cancelled, outcome_status
from .inputs.verification import verify_selected_originals
from .runner import CommandRunner
from .sparse import _load_run, _validate_diagnostics
from .sparse_model import analyze_model, analyze_sparse_root
from .util.json_io import write_json
from .workspace import record_resolved_environment


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _workspace_size(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def validate_dense_workspace(
    workspace: Path,
    *,
    selected_model: str,
    selected_sparse: dict[str, Any],
    input_manifest: dict[str, Any],
    dense_config: Any,
) -> dict[str, Any]:
    required_directories = (
        workspace / "images", workspace / "sparse", workspace / "stereo",
        workspace / "stereo/depth_maps", workspace / "stereo/normal_maps",
        workspace / "stereo/consistency_graphs",
    )
    missing = [str(path.relative_to(workspace)) for path in required_directories if not path.is_dir()]
    required_files = (workspace / "stereo/patch-match.cfg", workspace / "stereo/fusion.cfg")
    missing.extend(str(path.relative_to(workspace)) for path in required_files if not path.is_file())
    if missing:
        raise WorkspaceError("Dense workspace is incomplete; missing: " + ", ".join(missing))

    expected_names = set(selected_sparse["registered_images"])
    dense_model, dense_poses = analyze_model(selected_model, workspace / "sparse", expected_names)
    if set(dense_model["registered_images"]) != expected_names:
        raise WorkspaceError("Dense sparse model image names differ from the selected sparse model")
    if dense_model["registered_image_count"] != selected_sparse["registered_image_count"]:
        raise WorkspaceError("Dense sparse model registration count differs from the selected sparse model")

    image_root = workspace / "images"
    image_files = sorted(path for path in image_root.rglob("*") if path.is_file())
    actual_names = {path.relative_to(image_root).as_posix() for path in image_files}
    if actual_names != expected_names:
        raise WorkspaceError(
            f"Undistorted image set differs from selected sparse images; missing={sorted(expected_names - actual_names)}, extra={sorted(actual_names - expected_names)}"
        )
    source_dimensions = {
        image["relative_path"]: [int(image["width"]), int(image["height"])]
        for image in input_manifest["images"]
    }
    pose_by_name = {pose["image_name"]: pose for pose in dense_poses}
    dimensions = []
    for path in image_files:
        name = path.relative_to(image_root).as_posix()
        try:
            with Image.open(path) as image:
                image.load()
                width, height = image.size
        except (OSError, ValueError) as error:
            raise WorkspaceError(f"Could not decode undistorted image {name!r}: {error}") from error
        if width <= 0 or height <= 0 or max(width, height) > dense_config.max_image_size:
            raise WorkspaceError(f"Undistorted image {name!r} has invalid dimensions {width}x{height}")
        camera = pose_by_name[name]["camera"]
        if [width, height] != [camera["width"], camera["height"]]:
            raise WorkspaceError(f"Undistorted image {name!r} dimensions disagree with its dense camera")
        dimensions.append({
            "image_name": name,
            "original_dimensions": source_dimensions.get(name),
            "undistorted_dimensions": [width, height],
            "camera_id": pose_by_name[name]["camera_id"],
        })
    return {
        "schema_version": 1,
        "selected_sparse_model": str(selected_model),
        "registered_image_count": selected_sparse["registered_image_count"],
        "undistorted_image_count": len(image_files),
        "camera_count": dense_model["camera_count"],
        "cameras": dense_model["cameras"],
        "image_dimensions": dimensions,
        "workspace_size_bytes": _workspace_size(workspace),
        "configuration": {
            "max_image_size": dense_config.max_image_size,
            "output_type": dense_config.output_type,
            "copy_policy": dense_config.copy_policy,
            "num_threads": dense_config.num_threads,
        },
        "patch_match_ready": True,
    }


def prepare_dense_workspace(*, run_directory: Path, resume: bool = False) -> dict[str, Any]:
    root, run_path, run, artifacts, config, manifest, stages = _load_run(run_directory)
    sparse_root = root / artifacts["sparse"]
    sparse_path = root / artifacts["sparse_diagnostics"]
    poses_path = root / artifacts["camera_poses"]
    if not stages.completed("sparse_reconstruction", (sparse_root, sparse_path, poses_path)):
        raise WorkspaceError("Dense preparation requires a completed sparse_reconstruction stage")
    sparse, poses = analyze_sparse_root(sparse_root, {image["relative_path"] for image in manifest["images"]})
    selected, _selection_mode = _validate_diagnostics(sparse, poses, sparse_path, poses_path)
    if selected is None:
        raise SparseModelError("Dense preparation requires an explicitly resolved selected sparse model; run select-model first")
    selected = str(selected)
    selected_sparse = next((model for model in sparse["models"] if model["model_id"] == selected), None)
    if selected_sparse is None:
        raise SparseModelError(f"Selected sparse model {selected!r} is missing")

    artifacts.setdefault("dense", "colmap/dense")
    artifacts.setdefault("dense_workspace_diagnostics", "diagnostics/dense_workspace.json")
    run["artifacts"] = artifacts
    canonical = root / artifacts["dense"]
    diagnostics_path = root / artifacts["dense_workspace_diagnostics"]
    promotion_record = root / "state/dense-promotion.json"
    completed = stages.completed("dense_preparation", (canonical, diagnostics_path))
    if not completed:
        if stages.get("dense_preparation") is not None and not resume:
            raise WorkspaceError("Dense preparation was already attempted; use --resume to make a new preserved attempt")
        if not canonical.exists():
            verify_selected_originals(manifest, selected_sparse["registered_images"])

    installation = discover_colmap(config.colmap.executable)
    record_resolved_environment(root, artifacts, config, installation)
    if completed:
        stored = json.loads(diagnostics_path.read_text(encoding="utf-8"))
        if stored.get("selected_sparse_model") != selected:
            raise WorkspaceError(
                f"Dense workspace was prepared from sparse model {stored.get('selected_sparse_model')!r}, but the run now selects {selected!r}"
            )
        diagnostics = validate_dense_workspace(canonical, selected_model=selected, selected_sparse=selected_sparse, input_manifest=manifest, dense_config=config.dense)
        if stored != diagnostics:
            raise WorkspaceError("Dense workspace diagnostics are inconsistent with the canonical workspace or selected sparse model")
        run.pop("last_error", None)
        run.update(status="dense_workspace_ready", updated_at=_now(), dense_workspace=diagnostics)
        write_json(run_path, run)
        return run
    if canonical.exists():
        stage = stages.get("dense_preparation") or {}
        record = json.loads(promotion_record.read_text(encoding="utf-8")) if promotion_record.is_file() else {}
        if record.get("attempt") != stage.get("attempt") or record.get("status") not in {"ready", "promoted"} or record.get("selected_sparse_model") != selected:
            raise WorkspaceError("Canonical dense output exists without a compatible recoverable promotion record")
        diagnostics = validate_dense_workspace(canonical, selected_model=selected, selected_sparse=selected_sparse, input_manifest=manifest, dense_config=config.dense)
        write_json(diagnostics_path, diagnostics)
        stages.complete("dense_preparation", [artifacts["dense"], artifacts["dense_workspace_diagnostics"]], diagnostics)
        write_json(promotion_record, {**record, "status": "complete", "recovered_at": _now()})
        run.pop("last_error", None)
        run.update(status="dense_workspace_ready", updated_at=_now(), dense_workspace=diagnostics)
        write_json(run_path, run)
        return run

    attempt_number = stages.begin("dense_preparation")
    attempt = root / "colmap" / f"dense-attempt-{attempt_number:02d}"
    promotion = root / "colmap" / f"dense-promotion-{attempt_number:02d}"
    if attempt.exists() or promotion.exists():
        error = WorkspaceError("Refusing to overwrite an existing dense attempt or promotion directory")
        stages.fail("dense_preparation", error)
        raise error
    attempt.mkdir(parents=True)
    runner = CommandRunner(root)
    try:
        runner.run(image_undistorter_command(installation, config, image_path=Path(manifest["source_root"]), input_path=sparse_root / selected, output_path=attempt), "image_undistortion")
        diagnostics = validate_dense_workspace(attempt, selected_model=selected, selected_sparse=selected_sparse, input_manifest=manifest, dense_config=config.dense)
        # Promotion is an independent safety copy even when COLMAP populated the
        # attempt with hard links to source images. This prevents later changes
        # to a preserved attempt from mutating the canonical workspace.
        shutil.copytree(attempt, promotion, symlinks=True, copy_function=shutil.copy2)
        promoted = validate_dense_workspace(promotion, selected_model=selected, selected_sparse=selected_sparse, input_manifest=manifest, dense_config=config.dense)
        if promoted != diagnostics:
            raise WorkspaceError("Dense promotion copy differs from the validated attempt")
        record = {"schema_version": 1, "attempt": attempt_number, "status": "ready", "selected_sparse_model": selected, "canonical": artifacts["dense"]}
        write_json(promotion_record, record)
        check_cancelled()
        os.replace(promotion, canonical)
        write_json(promotion_record, {**record, "status": "promoted", "promoted_at": _now()})
        diagnostics = validate_dense_workspace(canonical, selected_model=selected, selected_sparse=selected_sparse, input_manifest=manifest, dense_config=config.dense)
        write_json(diagnostics_path, diagnostics)
        stages.complete("dense_preparation", [artifacts["dense"], artifacts["dense_workspace_diagnostics"]], diagnostics)
        write_json(promotion_record, {**record, "status": "complete", "completed_at": _now()})
    except BaseException as error:
        stages.fail("dense_preparation", error)
        run.update(status=outcome_status(error), updated_at=_now(), last_error=f"{type(error).__name__}: {error}")
        write_json(run_path, run)
        raise
    run.pop("last_error", None)
    run.update(status="dense_workspace_ready", updated_at=_now(), dense_workspace=diagnostics)
    write_json(run_path, run)
    return run
