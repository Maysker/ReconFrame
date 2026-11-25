from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from .dense import prepare_dense_workspace
from .errors import JobCancelledError, PipelineReviewRequired, WorkspaceError
from .execution import check_cancelled, emit_event, stage_scope
from .features import extract_features
from .fusion import run_fusion
from .matching import run_matching
from .metric import run_metric_calibration
from .patchmatch import run_patchmatch
from .sparse import reconstruct_sparse
from .util.json_io import write_json
from .workspace import verify_reconstruction_photo_count


PIPELINE_STAGES = ("features", "matching", "sparse", "dense_preparation", "patchmatch", "fusion", "metric")
STATE_KEYS = {
    "features": "feature_extraction", "matching": "matching", "sparse": "sparse_reconstruction",
    "dense_preparation": "dense_preparation", "patchmatch": "patchmatch_stereo", "fusion": "stereo_fusion",
    "metric": "metric_calibration",
}


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _seconds(started: str, finished: str | None = None) -> float:
    end = datetime.fromisoformat(finished) if finished else datetime.now(UTC)
    return max(0.0, (end - datetime.fromisoformat(started)).total_seconds())


def _run_manifest(root: Path) -> tuple[dict[str, Any], Path]:
    run_path = root / "run.json"
    if not run_path.is_file():
        raise WorkspaceError(f"Not a ReconFrame run directory: {root}")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    relative = run.get("artifacts", {}).get("pipeline_state", "state/pipeline.json")
    return run, root / relative


def _recorded_completed(root: Path, run: dict[str, Any]) -> list[str]:
    state_path = root / run.get("artifacts", {}).get("stage_state", "state/stages.json")
    stages = json.loads(state_path.read_text(encoding="utf-8")).get("stages", {}) if state_path.is_file() else {}
    return [stage for stage in PIPELINE_STAGES if stages.get(STATE_KEYS[stage], {}).get("status") == "completed"]


def pipeline_state(run_directory: Path) -> dict[str, Any]:
    root = run_directory.expanduser().resolve(strict=True)
    run, path = _run_manifest(root)
    if path.is_file():
        state = json.loads(path.read_text(encoding="utf-8"))
    else:
        completed = _recorded_completed(root, run)
        next_stage = next((stage for stage in PIPELINE_STAGES if stage not in completed), None)
        sparse_path = root / run.get("artifacts", {}).get("sparse_diagnostics", "diagnostics/sparse.json")
        unresolved_sparse = "sparse" in completed and sparse_path.is_file() and json.loads(
            sparse_path.read_text(encoding="utf-8")
        ).get("selected_model") is None
        status = "review_required" if unresolved_sparse else ("completed" if next_stage is None else "idle")
        state = {
            "schema_version": 1, "status": status,
            "current_stage": "sparse" if unresolved_sparse else None, "completed_stages": completed,
            "next_stage": "dense_preparation" if unresolved_sparse else next_stage,
            "started_at": None, "finished_at": None, "elapsed_seconds": 0.0,
            "active_started_at": None,
            "message": "Select a sparse model to continue" if unresolved_sparse else ("Reconstruction complete" if next_stage is None else "Ready"),
            "error": None, "review_resolved": False,
        }
    result = dict(state)
    if result.get("status") == "running" and result.get("active_started_at"):
        result["total_elapsed_seconds"] = float(result.get("elapsed_seconds", 0.0)) + _seconds(result["active_started_at"])
    else:
        result["total_elapsed_seconds"] = float(result.get("elapsed_seconds", 0.0))
    return result


def recover_interrupted_pipeline(run_directory: Path) -> dict[str, Any]:
    root = run_directory.expanduser().resolve(strict=True)
    state = pipeline_state(root)
    if state.get("status") != "running":
        return state
    state.pop("total_elapsed_seconds", None)
    active = state.pop("active_started_at", None)
    if active:
        state["elapsed_seconds"] = float(state.get("elapsed_seconds", 0.0)) + _seconds(active)
    message = "The previous ReconFrame process ended while reconstruction was running"
    state.update(status="failed", finished_at=_now(), next_stage=state.get("current_stage"),
                 message=message, error=f"Interrupted: {message}")
    _run, path = _run_manifest(root)
    write_json(path, state)
    return state


def _feature_stage(root: Path) -> Any:
    run = json.loads((root / "run.json").read_text(encoding="utf-8"))
    artifacts = run["artifacts"]
    audit_name = artifacts.get("audit")
    if not audit_name or not (root / audit_name).is_file():
        raise WorkspaceError("This run has no preserved audit artifact; feature extraction cannot start")
    return extract_features(
        image_directory=Path(run["source_root"]), audit_path=root / audit_name, output=root,
        config_path=root / artifacts["requested_config"], resume=True,
    )


def default_operations(root: Path) -> dict[str, Callable[[], Any]]:
    return {
        "features": lambda: _feature_stage(root),
        "matching": lambda: run_matching(run_directory=root, resume=True),
        "sparse": lambda: reconstruct_sparse(run_directory=root, resume=True),
        "dense_preparation": lambda: prepare_dense_workspace(run_directory=root, resume=True),
        "patchmatch": lambda: run_patchmatch(run_directory=root, resume=True),
        "fusion": lambda: run_fusion(run_directory=root, resume=True),
        "metric": lambda: run_metric_calibration(run_directory=root, resume=True),
    }


class ReconstructionOrchestrator:
    def __init__(self, run_directory: Path, operations: dict[str, Callable[[], Any]] | None = None):
        self.root = run_directory.expanduser().resolve(strict=True)
        self.manifest, self.path = _run_manifest(self.root)
        self.operations = operations or default_operations(self.root)

    def _save(self, state: dict[str, Any]) -> None:
        write_json(self.path, state)

    def _finish_invocation(self, state: dict[str, Any]) -> None:
        active = state.pop("active_started_at", None)
        if active:
            state["elapsed_seconds"] = float(state.get("elapsed_seconds", 0.0)) + _seconds(active)

    def run(self, *, resume: bool) -> dict[str, Any]:
        verify_reconstruction_photo_count(self.root, self.manifest)
        state = pipeline_state(self.root)
        state.pop("total_elapsed_seconds", None)
        if not resume and state["status"] not in {"idle"}:
            raise WorkspaceError(f"Reconstruction is {state['status']}; use Resume Reconstruction")
        if state["status"] == "completed":
            # Resume still revalidates all stages rather than trusting this record.
            state["message"] = "Revalidating completed reconstruction"
        now = _now()
        state.update(status="running", current_stage=None, next_stage="features", finished_at=None,
                     active_started_at=now, error=None, message="Starting reconstruction", review_resolved=False)
        state["started_at"] = state.get("started_at") or now
        state.setdefault("elapsed_seconds", 0.0)
        state.setdefault("completed_stages", [])
        self._save(state)
        try:
            for index, stage in enumerate(PIPELINE_STAGES):
                check_cancelled()
                state.update(current_stage=stage, next_stage=stage, message=f"Running {stage.replace('_', ' ')}")
                self._save(state)
                emit_event(stage=stage, kind="pipeline", message=state["message"])
                with stage_scope(stage):
                    self.operations[stage]()
                check_cancelled()
                if stage not in state["completed_stages"]:
                    state["completed_stages"].append(stage)
                next_stage = PIPELINE_STAGES[index + 1] if index + 1 < len(PIPELINE_STAGES) else None
                if stage == "sparse":
                    sparse_path = self.root / self.manifest.get("artifacts", {}).get("sparse_diagnostics", "diagnostics/sparse.json")
                    sparse = json.loads(sparse_path.read_text(encoding="utf-8"))
                    if sparse.get("selected_model") is None:
                        self._finish_invocation(state)
                        state.update(status="review_required", current_stage="sparse", next_stage="dense_preparation",
                                     finished_at=_now(), message="Select a sparse model to continue", error=None,
                                     review_resolved=False)
                        self._save(state)
                        raise PipelineReviewRequired(state["message"])
                state.update(next_stage=next_stage, message=f"Completed {stage.replace('_', ' ')}")
                self._save(state)
            self._finish_invocation(state)
            state.update(status="completed", current_stage=None, next_stage=None, finished_at=_now(),
                         message="Reconstruction complete", error=None)
            self._save(state)
            return state
        except PipelineReviewRequired:
            raise
        except BaseException as error:
            self._finish_invocation(state)
            status = "cancelled" if isinstance(error, JobCancelledError) else "failed"
            current = state.get("current_stage")
            if current in PIPELINE_STAGES:
                current_index = PIPELINE_STAGES.index(current)
                state["completed_stages"] = [
                    stage for stage in state.get("completed_stages", [])
                    if PIPELINE_STAGES.index(stage) < current_index
                ]
            state.update(status=status, finished_at=_now(), next_stage=state.get("current_stage"),
                         message=str(error), error=f"{type(error).__name__}: {error}")
            self._save(state)
            raise


def note_model_selection(run_directory: Path, model_id: str) -> dict[str, Any]:
    root = run_directory.expanduser().resolve(strict=True)
    state = pipeline_state(root)
    state.pop("total_elapsed_seconds", None)
    if state.get("status") == "review_required":
        state.update(current_stage=None, next_stage="dense_preparation",
                     message=f"Sparse model {model_id} selected; ready to continue", error=None,
                     review_resolved=True)
        _run, path = _run_manifest(root)
        write_json(path, state)
    return state
