from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from ..error_report import describe_error


STAGES = ("audit", "features", "matching", "sparse", "dense_preparation", "patchmatch", "fusion", "metric")

STATE_KEYS = {
    "features": "feature_extraction",
    "matching": "matching",
    "sparse": "sparse_reconstruction",
    "dense_preparation": "dense_preparation",
    "patchmatch": "patchmatch_stereo",
    "fusion": "stereo_fusion",
    "metric": "metric_calibration",
}

DIAGNOSTIC_ARTIFACTS = {
    "audit": "audit",
    "matching": "matching_diagnostics",
    "sparse": "sparse_diagnostics",
    "dense_preparation": "dense_workspace_diagnostics",
    "patchmatch": "patchmatch_diagnostics",
    "fusion": "dense_diagnostics",
    "metric": "metric_diagnostics",
}


def _elapsed(started: str | None, finished: str | None) -> float | None:
    if not started:
        return None
    try:
        start = datetime.fromisoformat(started)
        end = datetime.fromisoformat(finished) if finished else datetime.now(start.tzinfo)
        return max(0.0, (end - start).total_seconds())
    except ValueError:
        return None


def workflow_status(run_root: Path | None, jobs: dict[str, Any]) -> list[dict[str, Any]]:
    run: dict[str, Any] = {}
    artifacts: dict[str, str] = {}
    stored_stages: dict[str, Any] = {}
    if run_root is not None and (run_root / "run.json").is_file():
        run = json.loads((run_root / "run.json").read_text(encoding="utf-8"))
        artifacts = run.get("artifacts", {})
        state_path = run_root / artifacts.get("stage_state", "state/stages.json")
        if state_path.is_file():
            stored_stages = json.loads(state_path.read_text(encoding="utf-8")).get("stages", {})
    active = jobs.get("active_job")
    latest = jobs.get("latest_job")
    result = []
    for name in STAGES:
        state = "pending"
        started = finished = error = None
        attempt = 0
        details: dict[str, Any] | None = None
        if name == "audit":
            if run_root is not None and artifacts.get("audit") and (run_root / artifacts["audit"]).is_file():
                state = "completed"
            if latest and latest["stage"] == "audit":
                state = latest["status"]
                started, finished, error = latest["started_at"], latest["finished_at"], latest["error"]
                attempt = 1
        else:
            stored = stored_stages.get(STATE_KEYS[name], {})
            if stored:
                state = stored.get("status", "pending")
                started = stored.get("started_at")
                finished = stored.get("finished_at")
                error = stored.get("error")
                attempt = int(stored.get("attempt", 0))
                details = stored.get("details")
            if name == "sparse" and state == "completed" and run_root is not None:
                sparse_path = run_root / artifacts.get("sparse_diagnostics", "diagnostics/sparse.json")
                if sparse_path.is_file() and json.loads(sparse_path.read_text(encoding="utf-8")).get("selected_model") is None:
                    state = "review_required"
        if active and active["stage"] == name:
            state = "running"
            started, finished, error = active["started_at"], None, None
        diagnostic = artifacts.get(DIAGNOSTIC_ARTIFACTS.get(name, ""))
        if name == "features" and details:
            diagnostic = artifacts.get("database")
        message = error
        if active and active["stage"] == name and active.get("latest_event"):
            message = active["latest_event"].get("message")
        if not message:
            message = state.replace("_", " ").capitalize()
        result.append({
            "name": name,
            "state": state,
            "started_at": started,
            "finished_at": finished,
            "elapsed_seconds": _elapsed(started, finished),
            "attempt": attempt,
            "message": message,
            "error_report": describe_error(error, name, run_root) if error and state in {"failed", "cancelled"} else None,
            "diagnostics_path": diagnostic,
        })
    return result
