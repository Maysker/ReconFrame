from __future__ import annotations

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .colmap import discover_colmap, mapper_command
from .config import load_run_config
from .database import validate_matching_database
from .errors import SparseModelError, WorkspaceError
from .execution import check_cancelled, outcome_status
from .runner import CommandRunner
from .sparse_model import analyze_sparse_root
from .stages import StageStore
from .util.json_io import write_json
from .workspace import record_resolved_environment


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _load_run(run_directory: Path) -> tuple[Path, Path, dict[str, Any], dict[str, str], Any, dict[str, Any], StageStore]:
    root = run_directory.expanduser().resolve(strict=True)
    run_path = root / "run.json"
    if not run_path.is_file():
        raise WorkspaceError(f"Not a ReconFrame run directory: {root}")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    artifacts = run.get("artifacts", {})
    required = ("requested_config", "resolved_config", "input_manifest", "stage_state", "database")
    missing = [name for name in required if name not in artifacts]
    if missing:
        raise WorkspaceError("Run manifest lacks required artifacts: " + ", ".join(missing))
    artifacts.setdefault("sparse", "colmap/sparse")
    artifacts.setdefault("sparse_diagnostics", "diagnostics/sparse.json")
    artifacts.setdefault("camera_poses", "diagnostics/camera_poses.json")
    run["artifacts"] = artifacts
    config = load_run_config(root, artifacts)
    manifest = json.loads((root / artifacts["input_manifest"]).read_text(encoding="utf-8"))
    return root, run_path, run, artifacts, config, manifest, StageStore(root / artifacts["stage_state"])


def _validate_diagnostics(
    sparse: dict[str, Any], poses: dict[str, Any], sparse_path: Path, poses_path: Path,
    *, selection_records: tuple[dict[str, Any], ...] = (), requested_model: str | None = None,
) -> tuple[str | None, str | None]:
    if not sparse_path.is_file() or not poses_path.is_file():
        raise SparseModelError("Sparse stage diagnostics are missing")
    stored_sparse = json.loads(sparse_path.read_text(encoding="utf-8"))
    stored_poses = json.loads(poses_path.read_text(encoding="utf-8"))
    for key in ("schema_version", "input_image_count", "model_count", "models"):
        if stored_sparse.get(key) != sparse.get(key):
            raise SparseModelError(f"Sparse diagnostics are inconsistent with canonical models: {key}")
    for key in ("schema_version", "convention", "matrix_convention", "models"):
        if stored_poses.get(key) != poses.get(key):
            raise SparseModelError(f"Camera-pose diagnostics are inconsistent with canonical models: {key}")
    selected = stored_sparse.get("selected_model")
    selection_mode = stored_sparse.get("selection_mode")
    ids = {model["model_id"] for model in sparse["models"]}
    if selected is not None and str(selected) not in ids:
        raise SparseModelError(f"Selected sparse model {selected!r} does not exist")
    if selection_records and any(record.get("selected_model") not in (None, selected) for record in selection_records):
        raise SparseModelError("Sparse selection conflicts with recorded run or stage metadata")
    if stored_poses.get("selected_model") != selected:
        # Explicit selection writes sparse diagnostics first. Only repair that write sequence.
        if (not selection_records or selection_mode != "explicit" or not isinstance(selected, str)
                or "selected_model" not in stored_poses or stored_poses["selected_model"] is not None
                or (requested_model is not None and requested_model != selected)):
            raise SparseModelError("Sparse and camera-pose selection metadata disagree")
        write_json(poses_path, {**stored_poses, "selected_model": selected})
    return selected, selection_mode


def _record_selection_details(stages: StageStore, sparse: dict[str, Any]) -> None:
    stage = stages.get("sparse_reconstruction")
    if stage is not None:
        details = stage.get("details") or {}
        updated = {**details, **sparse}
        if updated != details:
            stage["details"] = updated
            stages.save()


def _apply_selection(sparse: dict[str, Any], poses: dict[str, Any], requested: str | None = None) -> tuple[str | None, str]:
    ids = [model["model_id"] for model in sparse["models"]]
    if requested is not None:
        if str(requested) not in ids:
            raise SparseModelError(f"Unknown sparse model {requested!r}; choose one of: {', '.join(ids)}")
        selected, mode = str(requested), "explicit"
    elif len(ids) == 1:
        selected, mode = ids[0], "automatic_single_model"
    else:
        selected, mode = None, "explicit_selection_required"
    sparse["selected_model"] = selected
    sparse["selection_mode"] = mode
    poses["selected_model"] = selected
    return selected, mode


def reconstruct_sparse(*, run_directory: Path, resume: bool = False) -> dict[str, Any]:
    root, run_path, run, artifacts, config, manifest, stages = _load_run(run_directory)
    database = root / artifacts["database"]
    if not stages.completed("matching", (database,)):
        raise WorkspaceError("Sparse reconstruction requires a completed matching stage")
    matching = validate_matching_database(database, manifest, config)
    installation = discover_colmap(config.colmap.executable)
    record_resolved_environment(root, artifacts, config, installation)
    canonical = root / artifacts["sparse"]
    sparse_path = root / artifacts["sparse_diagnostics"]
    poses_path = root / artifacts["camera_poses"]
    input_names = {image["relative_path"] for image in manifest["images"]}
    promotion_record = root / "state/sparse-promotion.json"
    if stages.completed("sparse_reconstruction", (canonical, sparse_path, poses_path)):
        sparse, poses = analyze_sparse_root(canonical, input_names)
        details = (stages.get("sparse_reconstruction") or {}).get("details") or {}
        records = (run.get("sparse") or {}, details) if resume else ()
        selected, mode = _validate_diagnostics(sparse, poses, sparse_path, poses_path, selection_records=records)
        if resume and selected is not None and mode == "explicit" and details.get("selected_model") is None:
            _record_selection_details(stages, {"selected_model": selected, "selection_mode": mode})
        run.update(status="sparse_complete" if selected else "sparse_review_required", updated_at=_now(), matching=matching,
                   sparse={**(run.get("sparse") or {}), **sparse, "selected_model": selected, "selection_mode": mode})
        write_json(run_path, run)
        return run
    if stages.get("sparse_reconstruction") is not None and not resume:
        raise WorkspaceError("Sparse reconstruction was already attempted; use --resume to make a new preserved attempt")
    if canonical.exists():
        stage = stages.get("sparse_reconstruction") or {}
        record = json.loads(promotion_record.read_text(encoding="utf-8")) if promotion_record.is_file() else {}
        if record.get("attempt") != stage.get("attempt") or record.get("status") not in {"ready", "promoted"}:
            raise WorkspaceError("Canonical sparse output exists without a recoverable promotion record; refusing ambiguous overwrite")
        recovered_sparse, recovered_poses = analyze_sparse_root(canonical, input_names)
        selected, mode = _apply_selection(recovered_sparse, recovered_poses)
        write_json(sparse_path, recovered_sparse)
        write_json(poses_path, recovered_poses)
        stages.complete("sparse_reconstruction", [artifacts["sparse"], artifacts["sparse_diagnostics"], artifacts["camera_poses"]], recovered_sparse)
        write_json(promotion_record, {**record, "status": "complete", "recovered_at": _now()})
        run.pop("last_error", None)
        run.update(status="sparse_complete" if selected else "sparse_review_required", updated_at=_now(), matching=matching, sparse=recovered_sparse)
        write_json(run_path, run)
        return run

    attempt_number = stages.begin("sparse_reconstruction")
    attempt = root / "colmap" / f"sparse-attempt-{attempt_number:02d}"
    promotion = root / "colmap" / f"sparse-promotion-{attempt_number:02d}"
    if attempt.exists() or promotion.exists():
        error = WorkspaceError("Refusing to overwrite an existing sparse attempt or promotion directory")
        stages.fail("sparse_reconstruction", error)
        raise error
    attempt.mkdir(parents=True)
    runner = CommandRunner(root)
    try:
        runner.run(mapper_command(installation, config, database_path=database, image_path=Path(manifest["source_root"]), output_path=attempt), "sparse_mapper")
        sparse, poses = analyze_sparse_root(attempt, input_names)
        selected, mode = _apply_selection(sparse, poses)
        shutil.copytree(attempt, promotion)
        promoted_sparse, promoted_poses = analyze_sparse_root(promotion, input_names)
        if promoted_sparse != {key: sparse[key] for key in ("schema_version", "input_image_count", "model_count", "models")}:
            raise SparseModelError("Sparse promotion copy differs from the validated attempt")
        write_json(promotion_record, {"schema_version": 1, "attempt": attempt_number, "status": "ready", "promotion": str(promotion.relative_to(root)), "canonical": artifacts["sparse"]})
        check_cancelled()
        os.replace(promotion, canonical)
        write_json(promotion_record, {"schema_version": 1, "attempt": attempt_number, "status": "promoted", "canonical": artifacts["sparse"], "promoted_at": _now()})
        canonical_sparse, canonical_poses = analyze_sparse_root(canonical, input_names)
        if canonical_sparse != promoted_sparse or canonical_poses["models"] != promoted_poses["models"]:
            raise SparseModelError("Canonical sparse output differs after promotion")
        canonical_sparse["selected_model"], canonical_sparse["selection_mode"] = selected, mode
        canonical_poses["selected_model"] = selected
        write_json(sparse_path, canonical_sparse)
        write_json(poses_path, canonical_poses)
        stages.complete("sparse_reconstruction", [artifacts["sparse"], artifacts["sparse_diagnostics"], artifacts["camera_poses"]], canonical_sparse)
        write_json(promotion_record, {"schema_version": 1, "attempt": attempt_number, "status": "complete", "canonical": artifacts["sparse"], "completed_at": _now()})
    except BaseException as error:
        stages.fail("sparse_reconstruction", error)
        run.update(status=outcome_status(error), updated_at=_now(), last_error=f"{type(error).__name__}: {error}")
        write_json(run_path, run)
        raise
    run.pop("last_error", None)
    status = "sparse_complete" if selected else "sparse_review_required"
    run.update(status=status, updated_at=_now(), matching=matching, sparse=canonical_sparse)
    write_json(run_path, run)
    return run


def select_sparse_model(*, run_directory: Path, model_id: str) -> dict[str, Any]:
    root, run_path, run, artifacts, _config, manifest, stages = _load_run(run_directory)
    canonical = root / artifacts["sparse"]
    sparse_path = root / artifacts["sparse_diagnostics"]
    poses_path = root / artifacts["camera_poses"]
    if not stages.completed("sparse_reconstruction", (canonical, sparse_path, poses_path)):
        raise WorkspaceError("Model selection requires a completed sparse_reconstruction stage")
    sparse, poses = analyze_sparse_root(canonical, {image["relative_path"] for image in manifest["images"]})
    details = (stages.get("sparse_reconstruction") or {}).get("details") or {}
    previous, mode = _validate_diagnostics(
        sparse, poses, sparse_path, poses_path,
        selection_records=(run.get("sparse") or {}, details), requested_model=str(model_id),
    )
    if previous is not None and str(previous) != str(model_id):
        raise SparseModelError(f"Sparse model {previous!r} is already selected; refusing to change it")
    sparse = json.loads(sparse_path.read_text(encoding="utf-8"))
    if previous is None:
        poses = json.loads(poses_path.read_text(encoding="utf-8"))
        selected, mode = _apply_selection(sparse, poses, str(model_id))
        write_json(sparse_path, sparse)
        write_json(poses_path, poses)
    else:
        selected = previous
    _record_selection_details(stages, sparse)
    run.update(status="sparse_complete", updated_at=_now(), sparse={**(run.get("sparse") or {}), **sparse})
    write_json(run_path, run)
    return {**run, "selected_model": selected, "selection_mode": mode}
