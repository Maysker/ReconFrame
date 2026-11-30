from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest

import reconframe.application.service as service_module
import reconframe.fusion as fusion_module
from reconframe.application.service import ReconFrameService
from reconframe.application.workflow import workflow_status
from reconframe.errors import JobConflictError
from reconframe.execution import check_cancelled, emit_event
from reconframe.jobs import JobController
from reconframe.progress import ColmapProgressParser
from reconframe.runner import CommandRunner
from test_fusion import _installation, _patch_ready


def _minimal_run(root: Path) -> Path:
    (root / "state").mkdir(parents=True)
    (root / "diagnostics").mkdir()
    (root / "run.json").write_text(json.dumps({
        "status": "created",
        "source_root": str(root / "images"),
        "artifacts": {
            "stage_state": "state/stages.json",
            "matching_diagnostics": "diagnostics/matching.json",
            "sparse_diagnostics": "diagnostics/sparse.json",
        },
    }), encoding="utf-8")
    (root / "state/stages.json").write_text(json.dumps({"schema_version": 1, "stages": {}}), encoding="utf-8")
    return root


def test_progress_parser_emits_meaningful_nonfabricated_counts() -> None:
    parser = ColmapProgressParser("patch_match_stereo")
    parser.parse("geom_consistency: 1")
    event = parser.parse("=== Processing view 9 / 48 for image.jpg ===")
    assert event == {
        "kind": "progress", "phase": "Geometric consistency", "current": 9, "total": 48,
        "message": "Geometric consistency: 9 / 48 images",
    }
    fusion = ColmapProgressParser("stereo_fusion").parse("Fusing image [12/48] with index 11")
    assert fusion["current"] == 12 and fusion["total"] == 48
    sparse = ColmapProgressParser("sparse_mapper").parse("Registered images: 17")
    assert sparse["current"] == 17 and sparse["total"] is None
    assert parser.parse("An unrelated COLMAP log line") is None


def test_job_controller_one_active_progress_and_cancellation() -> None:
    jobs = JobController()
    entered = threading.Event()

    def operation() -> None:
        entered.set()
        emit_event(kind="progress", current=1, total=3, message="1 / 3 images")
        while True:
            check_cancelled()
            time.sleep(0.005)

    job = jobs.start("patchmatch", operation)
    assert entered.wait(1)
    with pytest.raises(JobConflictError, match="already running"):
        jobs.start("fusion", lambda: None)
    jobs.cancel()
    jobs.wait(2)
    snapshot = jobs.snapshot()
    assert job["stage"] == "patchmatch"
    assert snapshot["active_job"] is None
    assert snapshot["latest_job"]["status"] == "cancelled"
    assert any(event.get("current") == 1 for event in snapshot["recent_events"])


def test_workflow_serializes_review_cancelled_and_diagnostics(tmp_path: Path) -> None:
    run = _minimal_run(tmp_path / "run")
    state = {
        "schema_version": 1,
        "stages": {
            "feature_extraction": {"status": "completed", "attempt": 1, "started_at": "2026-01-01T00:00:00+00:00", "finished_at": "2026-01-01T00:00:02+00:00"},
            "sparse_reconstruction": {"status": "completed", "attempt": 2},
            "patchmatch_stereo": {"status": "cancelled", "attempt": 3, "error": "JobCancelledError: stopped"},
        },
    }
    (run / "state/stages.json").write_text(json.dumps(state), encoding="utf-8")
    (run / "diagnostics/sparse.json").write_text(json.dumps({"selected_model": None}), encoding="utf-8")
    stages = {item["name"]: item for item in workflow_status(run, {"active_job": None, "latest_job": None})}
    assert stages["features"]["state"] == "completed"
    assert stages["features"]["elapsed_seconds"] == 2
    assert stages["sparse"]["state"] == "review_required"
    assert stages["sparse"]["diagnostics_path"] == "diagnostics/sparse.json"
    assert stages["patchmatch"]["state"] == "cancelled"
    assert stages["patchmatch"]["attempt"] == 3


def test_service_orchestrates_python_backend_without_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _minimal_run(tmp_path / "run")
    service = ReconFrameService()
    service.open_run(run)
    called: dict[str, object] = {}

    def matching(*, run_directory: Path, resume: bool) -> dict[str, object]:
        called.update(run_directory=run_directory, resume=resume)
        return {}

    monkeypatch.setattr(service_module, "run_matching", matching)
    service.start_stage("matching")
    service.jobs.wait(2)
    assert called == {"run_directory": run, "resume": True}
    assert service.status()["latest_job"]["status"] == "completed"


def test_command_runner_terminates_active_child(tmp_path: Path) -> None:
    jobs = JobController()
    jobs.start(
        "matching",
        lambda: CommandRunner(tmp_path).run(
            [sys.executable, "-u", "-c", "import time; print('ready', flush=True); time.sleep(60)"],
            "test_colmap_process",
        ),
    )
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if any("ready" in event.get("message", "") for event in jobs.snapshot()["recent_events"]):
            break
        time.sleep(0.01)
    jobs.cancel()
    jobs.wait(7)
    snapshot = jobs.snapshot()
    assert snapshot["latest_job"]["status"] == "cancelled"
    commands = json.loads((tmp_path / "logs/commands.json").read_text())["commands"]
    assert commands[0]["exit_status"] != 0
    assert (tmp_path / "logs/test_colmap_process.attempt-01.log").is_file()


@pytest.mark.skipif(sys.platform != "linux", reason="checks Linux process state while the runner is blocked")
def test_shutdown_timeout_stops_command_when_runner_cannot_poll(tmp_path, monkeypatch) -> None:
    import os
    import signal

    entered, release = threading.Event(), threading.Event()

    def block_parser(_self, _line):
        entered.set()
        release.wait(8)

    monkeypatch.setattr(ColmapProgressParser, "parse", block_parser)
    pid_file = tmp_path / "child.pid"
    script = ("import os, time; from pathlib import Path; "
              "Path('child.pid').write_text(str(os.getpid())); print('ready', flush=True); time.sleep(30)")
    jobs = JobController()
    jobs.start("matching", lambda: CommandRunner(tmp_path).run([sys.executable, "-c", script], "test_colmap"))
    try:
        assert entered.wait(4)
        pid = int(pid_file.read_text())
        assert not jobs.shutdown(timeout=0)  # The worker is still blocked in the parser.
        stat = Path(f"/proc/{pid}/stat")
        deadline = time.monotonic() + 2
        while stat.exists() and stat.read_text().rsplit(")", 1)[1].split()[0] != "Z":
            assert time.monotonic() < deadline
            time.sleep(0.01)
    finally:
        if pid_file.is_file():
            try:
                os.killpg(int(pid_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
        release.set()
        jobs.wait(4)
    assert jobs.snapshot()["latest_job"]["status"] == "cancelled"


def test_cancelled_fusion_preserves_attempt_and_never_promotes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _patch_ready(tmp_path / "run")
    _installation(monkeypatch)
    entered = threading.Event()

    class BlockingRunner:
        def __init__(self, _root: Path): pass
        def run(self, command: list[str], _name: str) -> Path:
            attempt_cloud = Path(command[command.index("--output_path") + 1])
            attempt_cloud.write_bytes(b"partial")
            entered.set()
            while True:
                check_cancelled()
                time.sleep(0.005)

    monkeypatch.setattr(fusion_module, "CommandRunner", BlockingRunner)
    jobs = JobController()
    jobs.start("fusion", lambda: fusion_module.run_fusion(run_directory=run, resume=True))
    assert entered.wait(2)
    jobs.cancel()
    jobs.wait(2)
    state = json.loads((run / "state/stages.json").read_text())["stages"]["stereo_fusion"]
    assert state["status"] == "cancelled"
    assert json.loads((run / "run.json").read_text())["status"] == "cancelled"
    assert (run / "fusion-attempt-01/cloud.ply").read_bytes() == b"partial"
    assert not (run / "outputs/cloud.ply").exists()
    assert jobs.snapshot()["latest_job"]["status"] == "cancelled"
