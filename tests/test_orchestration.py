from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path

import pytest

import reconframe.application.service as service_module
from reconframe.application import ReconFrameService
from reconframe.errors import JobConflictError, PipelineReviewRequired, WorkspaceError
from reconframe.execution import check_cancelled
from reconframe.jobs import JobController
from reconframe.orchestration import PIPELINE_STAGES, ReconstructionOrchestrator, note_model_selection, pipeline_state
from reconframe.server import LocalApiServer, WEB_ROOT


def _run(root: Path) -> Path:
    (root / "state").mkdir(parents=True)
    (root / "diagnostics").mkdir()
    (root / "input").mkdir()
    (root / "input/manifest.json").write_text(json.dumps({"images": [
        {"relative_path": "one.jpg"}, {"relative_path": "two.jpg"},
    ]}))
    (root / "run.json").write_text(json.dumps({
        "status": "created", "source_root": str(root / "images"),
        "artifacts": {
            "stage_state": "state/stages.json", "pipeline_state": "state/pipeline.json",
            "sparse_diagnostics": "diagnostics/sparse.json", "point_cloud": "outputs/cloud.ply",
            "input_manifest": "input/manifest.json",
        },
    }))
    (root / "state/stages.json").write_text(json.dumps({"schema_version": 1, "stages": {}}))
    return root


@pytest.mark.parametrize("image_count", [0, 1])
def test_start_and_resume_reject_insufficient_frozen_inputs(tmp_path: Path, image_count: int) -> None:
    root = _run(tmp_path / "run")
    manifest = root / "input/manifest.json"
    images = json.loads(manifest.read_text())["images"][:image_count]
    manifest.write_text(json.dumps({"images": images}))
    service = ReconFrameService()
    assert service.open_run(root)["run_directory"] == str(root)
    for resume in (False, True):
        with pytest.raises(WorkspaceError, match="at least two usable photographs"):
            service.start_reconstruction(resume=resume)
        with pytest.raises(WorkspaceError, match="at least two usable photographs"):
            ReconstructionOrchestrator(root).run(resume=resume)
    assert service.jobs.snapshot()["active_job"] is None
    assert not (root / "state/pipeline.json").exists()


def _operations(root: Path, calls: list[str], *, selected: str | None = "0") -> dict[str, object]:
    def operation(stage: str):
        def call() -> None:
            calls.append(stage)
            if stage == "sparse":
                (root / "diagnostics/sparse.json").write_text(json.dumps({
                    "selected_model": selected,
                    "models": [{"model_id": "0"}, {"model_id": "1"}] if selected is None else [{"model_id": "0"}],
                }))
        return call
    return {stage: operation(stage) for stage in PIPELINE_STAGES}


def test_full_successful_orchestration_and_single_model_continuation(tmp_path: Path) -> None:
    root, calls = _run(tmp_path / "run"), []
    result = ReconstructionOrchestrator(root, _operations(root, calls)).run(resume=False)
    assert calls == list(PIPELINE_STAGES)
    assert result["status"] == "completed" and result["completed_stages"] == list(PIPELINE_STAGES)
    assert result["current_stage"] is None and result["next_stage"] is None
    assert pipeline_state(root)["status"] == "completed"


def test_completed_resume_revalidates_through_stage_resume_contract(tmp_path: Path) -> None:
    root, first = _run(tmp_path / "run"), []
    ReconstructionOrchestrator(root, _operations(root, first)).run(resume=False)
    validation_calls: list[str] = []
    result = ReconstructionOrchestrator(root, _operations(root, validation_calls)).run(resume=True)
    assert validation_calls == list(PIPELINE_STAGES)
    assert result["status"] == "completed"


def test_multiple_models_pause_selection_and_continue(tmp_path: Path) -> None:
    root, calls = _run(tmp_path / "run"), []
    with pytest.raises(PipelineReviewRequired):
        ReconstructionOrchestrator(root, _operations(root, calls, selected=None)).run(resume=False)
    state = pipeline_state(root)
    assert calls == ["features", "matching", "sparse"]
    assert state["status"] == "review_required" and state["next_stage"] == "dense_preparation"
    assert state["review_resolved"] is False
    note_model_selection(root, "1")
    assert pipeline_state(root)["review_resolved"] is True
    continued: list[str] = []
    result = ReconstructionOrchestrator(root, _operations(root, continued, selected="1")).run(resume=True)
    assert result["status"] == "completed"
    assert continued == list(PIPELINE_STAGES)  # completed stages revalidate and do not execute work in real backends


def test_failure_stops_pipeline_and_resume_retries_without_quality_changes(tmp_path: Path) -> None:
    root, calls = _run(tmp_path / "run"), []
    operations = _operations(root, calls)
    def fail() -> None:
        calls.append("matching")
        raise RuntimeError("matcher failed")
    operations["matching"] = fail
    with pytest.raises(RuntimeError, match="matcher failed"):
        ReconstructionOrchestrator(root, operations).run(resume=False)
    state = pipeline_state(root)
    assert state["status"] == "failed" and state["current_stage"] == "matching"
    assert "sparse" not in calls
    retried: list[str] = []
    assert ReconstructionOrchestrator(root, _operations(root, retried)).run(resume=True)["status"] == "completed"
    assert retried == list(PIPELINE_STAGES)


def test_cancellation_prevents_later_stages_and_persists_state(tmp_path: Path) -> None:
    root, calls = _run(tmp_path / "run"), []
    entered = threading.Event()
    operations = _operations(root, calls)
    def blocking() -> None:
        calls.append("features")
        entered.set()
        while True:
            check_cancelled()
            time.sleep(0.005)
    operations["features"] = blocking
    jobs = JobController()
    jobs.start("reconstruction", lambda: ReconstructionOrchestrator(root, operations).run(resume=False))
    assert entered.wait(1)
    jobs.cancel()
    jobs.wait(2)
    assert calls == ["features"]
    assert jobs.snapshot()["latest_job"]["status"] == "cancelled"
    assert pipeline_state(root)["status"] == "cancelled"


def test_reopen_partial_run_and_one_active_job_enforcement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _run(tmp_path / "run")
    (root / "state/pipeline.json").write_text(json.dumps({
        "schema_version": 1, "status": "failed", "current_stage": "matching",
        "completed_stages": ["features"], "next_stage": "matching", "started_at": "2026-01-01T00:00:00+00:00",
        "finished_at": "2026-01-01T00:00:01+00:00", "elapsed_seconds": 1.0,
        "active_started_at": None, "message": "failed", "error": "failure",
    }))
    service = ReconFrameService()
    status = service.open_run(root)
    assert status["pipeline"]["status"] == "failed" and status["pipeline"]["next_stage"] == "matching"
    entered = threading.Event()
    class BlockingOrchestrator:
        def __init__(self, _root: Path): pass
        def run(self, *, resume: bool) -> None:
            assert resume is True
            entered.set()
            while True:
                check_cancelled()
                time.sleep(0.005)
    monkeypatch.setattr(service_module, "ReconstructionOrchestrator", BlockingOrchestrator)
    service.start_reconstruction(resume=True)
    assert entered.wait(1)
    with pytest.raises(JobConflictError):
        service.start_reconstruction(resume=True)
    service.cancel()
    service.jobs.wait(2)


def test_reopening_running_pipeline_records_interruption_for_resume(tmp_path: Path) -> None:
    root = _run(tmp_path / "run")
    (root / "state/pipeline.json").write_text(json.dumps({
        "schema_version": 1, "status": "running", "current_stage": "patchmatch",
        "completed_stages": ["features", "matching", "sparse", "dense_preparation"],
        "next_stage": "patchmatch", "started_at": "2026-01-01T00:00:00+00:00",
        "finished_at": None, "elapsed_seconds": 12.0, "active_started_at": "2026-01-01T00:01:00+00:00",
        "message": "Running patchmatch", "error": None,
    }))
    status = ReconFrameService().open_run(root)
    assert status["pipeline"]["status"] == "failed"
    assert status["pipeline"]["next_stage"] == "patchmatch"
    assert "previous ReconFrame process ended" in status["pipeline"]["message"]


def test_pipeline_api_start_resume_and_ui_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _run(tmp_path / "run")
    calls: list[bool] = []
    class ImmediateOrchestrator:
        def __init__(self, _root: Path): pass
        def run(self, *, resume: bool) -> None: calls.append(resume)
    monkeypatch.setattr(service_module, "ReconstructionOrchestrator", ImmediateOrchestrator)
    service = ReconFrameService()
    service.open_run(root)
    server = LocalApiServer(service=service).start()
    try:
        for path in ("/api/reconstruction/start", "/api/reconstruction/resume"):
            request = urllib.request.Request(server.url + path, data=b"{}", headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=3) as response:
                assert response.status == 202
            service.jobs.wait(2)
        assert calls == [False, True]
    finally:
        server.close()
    html, script = (WEB_ROOT / "index.html").read_text(), (WEB_ROOT / "app.js").read_text()
    assert "Overall status" in html and "Continue reconstruction" in html and "Advanced stage recovery" in html
    assert "/api/reconstruction/start" in script and "/api/reconstruction/resume" in script
