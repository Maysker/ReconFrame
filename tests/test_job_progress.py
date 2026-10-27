from __future__ import annotations

import json
import stat
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from PIL import Image

from reconframe.application import ReconFrameService
from reconframe.errors import JobConflictError
from reconframe.execution import emit_event
from reconframe.inputs.audit import run_audit
from reconframe.jobs import JobController
from reconframe.server import LocalApiServer, WEB_ROOT


def _fake_colmap(path: Path, *, images: int, delay: float) -> Path:
    """A COLMAP test double: identifies itself and prints real feature-extraction progress lines, nothing else."""
    path.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        '  -h|help) echo "COLMAP 4.2.0 (test double with CUDA)"; exit 0 ;;\n'
        f'  feature_extractor) i=1; while [ $i -le {images} ]; do\n'
        f'      echo "I20261024 feature_extraction.cc:270] Processed file [$i/{images}]"; sleep {delay}; i=$((i+1)); done; exit 0 ;;\n'
        "esac\nexit 0\n"
    )
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _run(tmp_path: Path, *, images: int, delay: float) -> tuple[ReconFrameService, Path]:
    photos = tmp_path / "photos"; photos.mkdir()
    for index in range(3):
        Image.new("RGB", (24, 16), (20 * index, 30, 40)).save(photos / f"img{index}.jpg")
    run_audit(photos, tmp_path / "audit")
    colmap = _fake_colmap(tmp_path / "colmap", images=images, delay=delay)
    service = ReconFrameService()
    service.create_run(image_directory=photos, audit_path=tmp_path / "audit/audit.json", run_directory=tmp_path / "run",
                       preset_name="Balanced", runtime_configuration={"schema_version": 1, "colmap": {"executable": str(colmap)}})
    return service, tmp_path / "run"


def _wait(predicate, timeout: float = 20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("condition not reached")


def test_latest_progress_survives_log_lines() -> None:
    jobs = JobController(recent_limit=5)
    release = threading.Event()

    def operation() -> None:
        emit_event(kind="progress", phase="PatchMatch", current=3, total=48, message="PatchMatch: 3 / 48 images")
        for index in range(20):                                     # log lines flood the event buffer
            emit_event(kind="log", message=f"line {index}")
        release.wait(5)

    jobs.start("reconstruction", operation)
    snapshot = _wait(lambda: (s := jobs.snapshot())["active_job"] and (s["active_job"]["latest_event"] or {}).get("message") == "line 19" and s)
    assert snapshot["active_job"]["latest_progress"]["current"] == 3 and snapshot["active_job"]["latest_progress"]["total"] == 48
    assert all(event["kind"] != "progress" for event in snapshot["recent_events"])   # gone from the buffer, kept here
    release.set(); jobs.wait(5)


def test_duplicate_audit_start_keeps_the_running_audit_selected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import reconframe.application.service as service_module

    first = tmp_path / "first"; first.mkdir()
    second = tmp_path / "second"; second.mkdir()
    entered = threading.Event(); release = threading.Event()

    def blocking_audit(source: Path, output: Path, settings: object) -> None:
        entered.set()
        release.wait(5)
        output.mkdir()
        (output / "audit.json").write_text(json.dumps({"source_root": str(source)}))

    monkeypatch.setattr(service_module, "run_audit", blocking_audit)
    service = ReconFrameService()
    service.start_audit(first, tmp_path / "first-audit")
    assert entered.wait(2)

    with pytest.raises(JobConflictError):
        service.start_audit(second, tmp_path / "second-audit")

    status = service.audit_status()
    assert status["status"] == "running" and status["source_root"] == str(first.resolve())
    release.set(); service.jobs.wait(5)
    assert service._audit_path() == (tmp_path / "first-audit/audit.json").resolve()


def test_progress_conflicts_cancel_resume_and_failure_with_colmap_test_double(tmp_path: Path) -> None:
    service, run = _run(tmp_path, images=40, delay=0.15)
    service.start_reconstruction(resume=False)
    status = _wait(lambda: (s := service.status())["active_job"] and (s["active_job"].get("latest_progress") or {}).get("current", 0) >= 2 and s)
    progress = status["active_job"]["latest_progress"]
    assert status["pipeline"]["status"] == "running" and status["pipeline"]["current_stage"] == "features"
    assert progress["stage"] == "features" and progress["total"] == 40 and 2 <= progress["current"] <= 40

    # One task at a time: every second heavy operation is refused while the reconstruction runs.
    with pytest.raises(JobConflictError):
        service.start_reconstruction(resume=True)
    with pytest.raises(JobConflictError):
        service.open_run(run)
    with pytest.raises(JobConflictError):
        service.start_audit(tmp_path / "photos", tmp_path / "audit-2")
    server = LocalApiServer(service=service).start()
    try:
        request = urllib.request.Request(server.url + "/api/reconstruction/start", data=b"{}", headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(request, timeout=3)
        assert refused.value.code == 409 and "already running" in json.loads(refused.value.read())["error"]
    finally:
        server.close()

    service.cancel()
    status = _wait(lambda: (s := service.status())["active_job"] is None and s["pipeline"]["status"] == "cancelled" and s)
    assert status["pipeline_error"]["category"] == "cancelled"
    features = next(stage for stage in status["stages"] if stage["name"] == "features")
    assert features["state"] == "cancelled" and features["error_report"]["title"] == "Feature extraction was cancelled"

    # Resume restarts the cancelled stage from its beginning (a new attempt); the test double then exits without a
    # database, so validation fails and the 2B error report is shown instead of a fabricated success.
    service.start_reconstruction(resume=True)
    status = _wait(lambda: (s := service.status())["active_job"] is None and s["pipeline"]["status"] == "failed" and s, timeout=30)
    commands = json.loads((run / "logs/commands.json").read_text())["commands"]
    assert [record["attempt"] for record in commands if record["name"] == "feature_extraction_group_0001"] == [1, 2]
    assert status["pipeline_error"] is not None and status["pipeline_error"]["category"] != "gpu_out_of_memory"
    assert status["pipeline_error"]["logs"] and status["pipeline"]["current_stage"] == "features"


def test_progress_rules_in_the_interface_module() -> None:
    from test_web_navigation import NODE, _evaluate
    if NODE is None:
        pytest.skip("Node.js is required")
    job = "{stage: 'reconstruction', latest_progress: %s}"
    running = lambda progress, stage="'features'": f"{{pipeline: {{status: 'running', current_stage: {stage}}}, active_job: {job % progress}, stages: []}}"  # noqa: E731
    def view(progress: str, stage: str = "'features'"):
        return _evaluate(f"nav.progressView({running(progress, stage)})")

    measured = view("{stage: 'features', current: 12, total: 48, phase: null}")
    assert measured == {"kind": "measured", "stage": "features", "phase": None, "current": 12, "total": 48, "percent": 25}
    capped = view("{stage: 'features', current: 60, total: 48}")
    assert capped["percent"] == 100 and capped["current"] == 48
    count = view("{stage: 'sparse', current: 31, total: null, phase: 'Sparse reconstruction'}", "'sparse'")
    assert count == {"kind": "count", "stage": "sparse", "phase": "Sparse reconstruction", "current": 31}
    # No counter, or a counter of an earlier stage: activity only, never a fabricated percentage.
    assert view("null", "'matching'") == {"kind": "activity", "stage": "matching"}
    assert view("{stage: 'features', current: 48, total: 48}", "'matching'")["kind"] == "activity"
    assert _evaluate("nav.progressView({pipeline: {status: 'completed', current_stage: null}, active_job: null})")["kind"] == "none"
    labels = _evaluate("""[
      nav.stateLabel({pipeline: {status: 'running'}, active_job: {stage: 'reconstruction'}}),
      nav.stateLabel({pipeline: {status: 'review_required'}, active_job: null}),
      nav.stateLabel({pipeline: {status: 'failed'}, active_job: null}),
      nav.stateLabel({pipeline: {status: 'cancelled'}, active_job: null}),
      nav.stateLabel({pipeline: {status: 'completed'}, active_job: null}),
      nav.stateLabel({pipeline: {status: 'idle'}, active_job: null, stages: [stage('features', 'completed')]}),
      nav.stateLabel({pipeline: {status: 'idle'}, active_job: null, stages: pending}),
    ]""")
    assert labels == ["Running", "Waiting for your decision", "Failed", "Cancelled", "Completed", "Stopped — can be resumed", "Not started"]
    guard = _evaluate("[nav.jobGuard({active_job: {stage: 'reconstruction'}}), nav.jobGuard({active_job: {stage: 'audit'}}), nav.jobGuard({active_job: null})]")
    assert guard[0]["busy"] and "one task at a time" in guard[0]["message"] and "cancel it in Reconstruct" in guard[0]["message"]
    assert guard[1]["busy"] and "cancel" not in guard[1]["message"] and guard[2] == {"busy": False, "message": None}
    assert _evaluate("[0, 59.9, 61, 3600, 5004.7, -1].map(nav.formatDuration)") == ["0 s", "59 s", "1 min 01 s", "1 h 00 min", "1 h 23 min", "—"]


def test_interface_markup_for_progress_and_cancel() -> None:
    html = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
    script = (WEB_ROOT / "app.js").read_text(encoding="utf-8")
    assert 'id="stageHero"' in html and 'id="stageProgress"' in html and 'id="cancelDialog"' in html and 'id="resumeNote"' in html
    assert "Overall status" in html and "Total time" in html
    assert "act('/api/job/cancel',{})" in script and "$('cancelDialog').showModal()" in script   # cancel only after confirmation
    assert "are not reused: Resume starts that stage again from its beginning" in script
    assert "remaining" not in html.lower() and "eta" not in html.lower().split()                 # no time estimate in the UI
