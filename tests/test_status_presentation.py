from __future__ import annotations

import json
from pathlib import Path

import pytest

from reconframe.application import ReconFrameService
from reconframe.server import WEB_ROOT

SIX_STAGES = ["features", "matching", "sparse", "dense_preparation", "patchmatch", "fusion"]
STAGE_KEYS = ["feature_extraction", "matching", "sparse_reconstruction", "dense_preparation", "patchmatch_stereo", "stereo_fusion"]


def _run(tmp_path: Path, *, status: str, completed: list[str], records: list[str]) -> Path:
    root = tmp_path / "run"
    (root / "state").mkdir(parents=True)
    (root / "state/stages.json").write_text(json.dumps({"schema_version": 1, "stages": {
        key: {"status": "completed", "attempt": 1, "started_at": "2026-10-08T14:44:18+00:00", "finished_at": "2026-10-08T14:45:18+00:00"}
        for key in records}}))
    (root / "state/pipeline.json").write_text(json.dumps({
        "schema_version": 1, "status": status, "current_stage": None, "next_stage": None, "completed_stages": completed,
        "elapsed_seconds": 60.0, "error": None, "message": "Reconstruction complete" if status == "completed" else "Ready"}))
    (root / "run.json").write_text(json.dumps({"schema_version": 1, "artifacts": {
        "stage_state": "state/stages.json", "pipeline_state": "state/pipeline.json"}}))
    return root


def test_completed_run_from_the_six_stage_pipeline_shows_metric_as_not_run(tmp_path: Path) -> None:
    root = _run(tmp_path, status="completed", completed=SIX_STAGES, records=STAGE_KEYS)
    stored = (root / "state/pipeline.json").read_text()
    status = ReconFrameService().open_run(root)
    metric = next(stage for stage in status["stages"] if stage["name"] == "metric")
    assert status["pipeline"]["status"] == "completed"
    assert metric["state"] == "not_run" and "completed before this stage was part of the pipeline" in metric["message"]
    assert all(stage["state"] == "completed" for stage in status["stages"] if stage["name"] not in {"audit", "metric"})
    assert (root / "state/pipeline.json").read_text() == stored          # presentation only, nothing rewritten
    assert json.loads((root / "state/stages.json").read_text())["stages"].keys() == set(STAGE_KEYS)


def test_modern_completed_run_keeps_metric_completed(tmp_path: Path) -> None:
    root = _run(tmp_path, status="completed", completed=SIX_STAGES + ["metric"], records=STAGE_KEYS + ["metric_calibration"])
    metric = next(stage for stage in ReconFrameService().open_run(root)["stages"] if stage["name"] == "metric")
    assert metric["state"] == "completed"


@pytest.mark.parametrize("status", ["idle", "failed", "cancelled"])
def test_unfinished_runs_keep_pending_stages_pending(tmp_path: Path, status: str) -> None:
    root = _run(tmp_path, status=status, completed=SIX_STAGES, records=STAGE_KEYS)
    metric = next(stage for stage in ReconFrameService().open_run(root)["stages"] if stage["name"] == "metric")
    assert metric["state"] == "pending"                                   # still the next stage to run


def test_readable_statuses_compact_paths_and_favicon() -> None:
    html = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
    script = (WEB_ROOT / "app.js").read_text(encoding="utf-8")
    css = (WEB_ROOT / "styles.css").read_text(encoding="utf-8")
    assert '<link rel="icon" href="data:image/svg+xml,' in html
    assert "source_changed:'Photos changed'" in script and "$('auditBadge').textContent=statusText(value.status)" in script
    assert "$('auditBadge').textContent=value.status;" not in script
    assert "function compactPath" in script and "short.className='standard-only'" in script and "full.className='advanced-only'" in script
    assert ".not_run .dot" in css and ".interrupted .dot" in css
    # A progress phase that only repeats the stage name ("PatchMatch stereo: PatchMatch stereo: ...") is not shown.
    assert "progress.phase.toLowerCase()!==stageLabel(progress.stage).toLowerCase()" in script


def test_stage_left_running_by_an_ended_process_is_shown_as_interrupted(tmp_path: Path) -> None:
    root = _run(tmp_path, status="failed", completed=[], records=[])
    stages_path = root / "state/stages.json"
    stages_path.write_text(json.dumps({"schema_version": 1, "stages": {"feature_extraction": {
        "status": "running", "attempt": 1, "started_at": "2026-10-24T21:00:00+00:00"}}}))
    pipeline = json.loads((root / "state/pipeline.json").read_text())
    pipeline.update(current_stage="features", error="Interrupted: The previous ReconFrame process ended while reconstruction was running")
    (root / "state/pipeline.json").write_text(json.dumps(pipeline))
    stored = stages_path.read_text()
    status = ReconFrameService().open_run(root)
    features = next(stage for stage in status["stages"] if stage["name"] == "features")
    assert features["state"] == "interrupted" and features["message"].startswith("Interrupted")
    assert status["pipeline_error"]["category"] == "interrupted"
    assert stages_path.read_text() == stored                                # the stored record is unchanged
