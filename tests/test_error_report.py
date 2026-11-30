from __future__ import annotations

import json
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from reconframe.application import ReconFrameService
from reconframe.application.workflow import workflow_status
from reconframe.error_report import describe_error, read_log, stage_logs
from reconframe.errors import WorkspaceError
from reconframe.server import LocalApiServer, WEB_ROOT

NAMES = [f"SYNTHETIC_IMAGE_{index:03d}.JPG" for index in range(48)]
LONG_VALIDATION = f"DatabaseValidationError: Database image set differs from manifest; missing={NAMES!r}, extra=[]"
SIFTGPU_LOG = "COMMAND: colmap feature_extractor\n" + "CuTexImage::InitTexture2D:\tout of memory\n" * 3 + "PyramidCU::GenerateFeatureList:\tout of memory\n"
_REAL_V1_VALUE = os.environ.get("RECONFRAME_HIGH_V1_RUN")
REAL_V1 = Path(_REAL_V1_VALUE) if _REAL_V1_VALUE else None


def _run(tmp_path: Path, *, stage_error: str | None, stage: str = "feature_extraction", log_text: str | None = SIFTGPU_LOG,
         log_name: str = "feature_extraction_group_0001", pipeline_status: str = "failed", current: str = "features") -> Path:
    root = tmp_path / "run"
    (root / "logs").mkdir(parents=True); (root / "state").mkdir()
    log = f"logs/{log_name}.attempt-01.log"
    if log_text is not None:
        (root / log).write_text(log_text)
    (root / "logs/commands.json").write_text(json.dumps({"schema_version": 1, "commands": [
        {"name": log_name, "attempt": 1, "log": log, "exit_status": 0,
         "started_at": "2026-10-24T18:13:03+00:00", "finished_at": "2026-10-24T18:13:12+00:00"}]}))
    stages = {stage: {"status": "failed", "attempt": 1, "error": stage_error}} if stage_error else {}
    if stage_error:
        stages[stage].update(started_at="2026-10-24T18:13:02+00:00", finished_at="2026-10-24T18:13:13+00:00")
    (root / "state/stages.json").write_text(json.dumps({"schema_version": 1, "stages": stages}))
    (root / "state/pipeline.json").write_text(json.dumps({"schema_version": 1, "status": pipeline_status, "current_stage": current,
                                                          "next_stage": current, "completed_stages": [], "error": stage_error,
                                                          "message": (stage_error or "").split(": ", 1)[-1]}))
    (root / "run.json").write_text(json.dumps({"schema_version": 1, "artifacts": {"stage_state": "state/stages.json",
                                                                                  "pipeline_state": "state/pipeline.json"}}))
    return root


def test_old_validation_error_is_explained_from_log_evidence(tmp_path: Path) -> None:
    root = _run(tmp_path, stage_error=LONG_VALIDATION)
    report = describe_error(LONG_VALIDATION, "features", root)
    assert report["category"] == "gpu_out_of_memory" and report["title"] == "Feature extraction ran out of GPU memory"
    assert "4 out-of-memory lines" in report["note"] and report["error_type"] == "DatabaseValidationError"
    assert report["technical"] == LONG_VALIDATION                   # long text kept complete, only shown on request
    assert report["logs"] == ["logs/feature_extraction_group_0001.attempt-01.log"]
    stage = next(item for item in workflow_status(root, {}) if item["name"] == "features")
    assert stage["state"] == "failed" and stage["error_report"]["category"] == "gpu_out_of_memory"


def test_validation_error_without_log_evidence_is_not_called_out_of_memory(tmp_path: Path) -> None:
    root = _run(tmp_path, stage_error=LONG_VALIDATION, log_text="COMMAND: colmap feature_extractor\nW ... FAILURE: Failed to process the image.\n")
    report = describe_error(LONG_VALIDATION, "features", root)
    assert report["category"] == "invalid_result"
    assert report["title"] == "Feature extraction did not produce a valid result: 48 images missing"
    assert "Open the log" in report["advice"]


@pytest.mark.parametrize("category, log_text", [("colmap_failed", "std::bad_alloc\n"), ("gpu_out_of_memory", SIFTGPU_LOG)])
def test_command_failure_uses_its_own_log(tmp_path: Path, category: str, log_text: str) -> None:
    failed = "logs/feature_extraction_group_0002.attempt-02.log"
    error = f"ColmapError: COLMAP command 'feature_extraction_group_0002' failed with exit status 1; see {failed}"
    root = _run(tmp_path, stage_error=error)
    (root / failed).write_text(log_text)
    report = describe_error(error, "features", root)
    assert report["category"] == category
    assert report["logs"] == [failed, "logs/feature_extraction_group_0001.attempt-01.log"]


@pytest.mark.parametrize("have_current_window", [False, True])
def test_legacy_validation_needs_evidence_from_the_failed_attempt(tmp_path: Path, have_current_window: bool) -> None:
    root = _run(tmp_path, stage_error=LONG_VALIDATION)
    stages = root / "state/stages.json"
    state = json.loads(stages.read_text())
    current = state["stages"]["feature_extraction"]
    current["attempt"] = 2
    current["started_at"] = "2026-10-24T18:15:00+00:00" if have_current_window else None
    current["finished_at"] = "2026-10-24T18:16:00+00:00"
    commands_path = root / "logs/commands.json"
    commands = json.loads(commands_path.read_text())
    current_log = "logs/feature_extraction_group_0002.attempt-02.log"
    (root / current_log).write_text("Killed\n")
    commands["commands"].append({"name": "feature_extraction_group_0002", "attempt": 2, "log": current_log,
                                 "started_at": "2026-10-24T18:15:01+00:00", "finished_at": "2026-10-24T18:15:30+00:00"})
    commands_path.write_text(json.dumps(commands))
    stages.write_text(json.dumps(state))
    report = describe_error(LONG_VALIDATION, "features", root)
    assert report["category"] == "invalid_result"
    assert "logs/feature_extraction_group_0001.attempt-01.log" in report["logs"]


@pytest.mark.skipif(
    REAL_V1 is None or not (REAL_V1 / "logs/commands.json").is_file(),
    reason="set RECONFRAME_HIGH_V1_RUN to an available historical High v1 run",
)
def test_real_high_v1_run_copy(tmp_path: Path) -> None:
    assert REAL_V1 is not None
    copy = tmp_path / "high-v1"
    for part in ("run.json", "state", "logs", "config", "input", "diagnostics"):
        source = REAL_V1 / part
        if source.is_dir():
            shutil.copytree(source, copy / part)
        elif source.is_file():
            copy.mkdir(exist_ok=True); shutil.copy(source, copy / part)
    status = ReconFrameService().open_run(copy)
    report = status["pipeline_error"]
    assert report["category"] == "gpu_out_of_memory" and report["technical"].startswith("DatabaseValidationError")
    assert report["logs"] == ["logs/feature_extraction_group_0001.attempt-01.log"]
    assert json.loads((copy / "state/pipeline.json").read_text())["error"] == report["technical"]   # stored data untouched


@pytest.mark.parametrize(("error", "stage", "category", "title"), [
    ("GpuOutOfMemoryError: PatchMatch stereo ran out of GPU memory: COLMAP reported CUDA out-of-memory (1 log lines, e.g. 'CUDA error'; "
     "see logs/patch_match_stereo.attempt-01.log). No result was accepted.", "patchmatch", "gpu_out_of_memory", "PatchMatch stereo ran out of GPU memory"),
    ("ColmapError: COLMAP was not configured and no 'colmap' executable was found on PATH", "features", "colmap_missing", "COLMAP is not available"),
    ("ColmapError: Configured COLMAP executable does not exist: /opt/colmap", "matching", "colmap_missing", "COLMAP is not available"),
    ("ColmapError: COLMAP command 'sparse_mapper' failed with exit status 1; see logs/sparse_mapper.attempt-01.log", "sparse", "colmap_failed",
     "COLMAP stopped with an error during sparse reconstruction"),
    ("VerificationError: Audit verification failed: - Missing audited image: a.jpg", "features", "source_changed", "The photos changed after the audit"),
    ("SparseModelError: No valid sparse model was produced", "sparse", "sparse_failed", "Sparse reconstruction did not produce a usable model"),
    ("Interrupted: The previous ReconFrame process ended while reconstruction was running", "patchmatch", "interrupted", "Reconstruction was interrupted"),
    ("JobCancelledError: patch_match_stereo was cancelled; attempt output and log were preserved", "patchmatch", "cancelled", "PatchMatch stereo was cancelled"),
    ("OSError: [Errno 28] No space left on device: '/runs/a/colmap'", "patchmatch", "disk_full", "Not enough disk space"),
    ("PermissionError: [Errno 13] Permission denied: '/runs/a'", "dense_preparation", "permission_denied", "A reconstruction folder is not accessible"),
    ("RuntimeError: unexpected internal state", "fusion", "unknown", "Stereo fusion failed"),
    ("something without a type", None, "unknown", "The operation failed"),
])
def test_categories_come_only_from_error_types_and_explicit_messages(error: str, stage: str | None, category: str, title: str) -> None:
    report = describe_error(error, stage, None)
    assert report["category"] == category and report["title"] == title and report["technical"] == error
    if category == "unknown":
        assert report["advice"] is None                             # no invented cause or advice


def test_gpu_error_from_another_stage_type_needs_evidence(tmp_path: Path) -> None:
    root = _run(tmp_path, stage_error="ColmapError: COLMAP command 'stereo_fusion' failed with exit status 1",
                stage="stereo_fusion", log_name="stereo_fusion", current="fusion")
    assert describe_error("ColmapError: COLMAP command 'stereo_fusion' failed with exit status 1", "fusion", root)["category"] == "colmap_failed"


def test_missing_log_file_is_not_offered(tmp_path: Path) -> None:
    root = _run(tmp_path, stage_error=LONG_VALIDATION, log_text=None)
    assert stage_logs(root, "features") == []
    report = describe_error(LONG_VALIDATION, "features", root)
    assert report["logs"] == [] and report["category"] == "invalid_result" and "Open the log" not in report["advice"]
    with pytest.raises(WorkspaceError, match="not available"):
        read_log(root, "logs/feature_extraction_group_0001.attempt-01.log")


def test_log_access_is_limited_to_logs_of_the_open_run(tmp_path: Path) -> None:
    root = _run(tmp_path, stage_error=LONG_VALIDATION)
    secret = tmp_path / "secret.log"; secret.write_text("outside")
    (root / "logs/escape.log").symlink_to(secret)
    (root / "notes.log").write_text("not in logs/")
    for attempt in ("../secret.log", str(secret), "logs/../run.json", "logs/../../secret.log", "logs/escape.log",
                    "logs/commands.json", "notes.log", "", "logs/\x00.log"):
        with pytest.raises(WorkspaceError):
            read_log(root, attempt)
    value = read_log(root, "logs/feature_extraction_group_0001.attempt-01.log")
    assert value["text"] == SIFTGPU_LOG and value["truncated"] is False
    (root / "logs/feature_extraction_group_0001.attempt-01.log").write_text("\x1b[0;33mW warning\x1b[m\n")
    assert read_log(root, "logs/feature_extraction_group_0001.attempt-01.log")["text"] == "W warning\n"


def test_large_log_shows_only_the_tail(tmp_path: Path) -> None:
    lines = "".join(f"I line {index:06d}\n" for index in range(40000))
    root = _run(tmp_path, stage_error=LONG_VALIDATION, log_text=lines)
    value = read_log(root, "logs/feature_extraction_group_0001.attempt-01.log", max_bytes=4096)
    assert value["truncated"] is True and value["size_bytes"] == len(lines)
    assert value["text"].endswith("I line 039999\n") and value["text"].startswith("I line ") and len(value["text"]) <= 4096


def test_log_api_and_switching_runs(tmp_path: Path) -> None:
    failed = _run(tmp_path / "a", stage_error=LONG_VALIDATION)
    clean = _run(tmp_path / "b", stage_error=None, pipeline_status="idle", current=None, log_text=None)
    server = LocalApiServer().start()

    def get(path: str) -> tuple[int, bytes, dict[str, str]]:
        try:
            with urllib.request.urlopen(server.url + path, timeout=3) as response:
                return response.status, response.read(), dict(response.headers)
        except urllib.error.HTTPError as error:
            return error.code, error.read(), dict(error.headers)

    def post(path: str, body: dict[str, str]) -> dict[str, object]:
        request = urllib.request.Request(server.url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=3) as response:
            return json.loads(response.read())
    try:
        assert get("/api/log?path=logs/feature_extraction_group_0001.attempt-01.log")[0] == 400   # no run open
        status = post("/api/run/open", {"run_directory": str(failed)})
        assert status["pipeline_error"]["category"] == "gpu_out_of_memory"
        code, body, _ = get("/api/log?path=logs/feature_extraction_group_0001.attempt-01.log")
        assert code == 200 and json.loads(body)["text"] == SIFTGPU_LOG
        code, body, headers = get("/api/log/download?path=logs/feature_extraction_group_0001.attempt-01.log")
        assert code == 200 and body.decode() == SIFTGPU_LOG and "attachment" in headers["Content-Disposition"]
        for attempt in ("../run.json", "%2Fetc%2Fpasswd", "logs%2F..%2Frun.json"):
            assert get(f"/api/log?path={attempt}")[0] == 400 and get(f"/api/log/download?path={attempt}")[0] == 400
        status = post("/api/run/open", {"run_directory": str(clean)})                # no stale error from run A
        assert status["pipeline_error"] is None and all(stage["error_report"] is None for stage in status["stages"])
        assert get("/api/log?path=logs/feature_extraction_group_0001.attempt-01.log")[0] == 400     # run B has no such log
    finally:
        server.close()


def test_opening_a_missing_run_gives_a_readable_message(tmp_path: Path) -> None:
    with pytest.raises(WorkspaceError, match="Reconstruction folder not found"):
        ReconFrameService().open_run(tmp_path / "missing")
    (tmp_path / "file").write_text("x")
    with pytest.raises(WorkspaceError, match="Not a folder"):
        ReconFrameService().open_run(tmp_path / "file")


def test_interface_renders_reports_safely_and_gates_start() -> None:
    html = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
    script = (WEB_ROOT / "app.js").read_text(encoding="utf-8")
    assert 'id="pipelineError"' in html and 'id="logViewer"' in html and 'id="colmapWarning"' in html and 'id="startBlocked"' in html
    assert "COLMAP was not found" in html and "cannot start processing without COLMAP" in html
    assert "stage-message\">${stage.message}" not in script                     # stored messages are not injected as HTML
    assert "/api/log?path=${encodeURIComponent(path)}" in script and "/api/log/download?path=" in script
    assert "runPathValid===false" in script and "runtimeStatus==='blocked'" in script


def test_missing_colmap_explains_the_external_cuda_requirement(monkeypatch: pytest.MonkeyPatch) -> None:
    from reconframe.colmap import discover_colmap
    from reconframe.errors import ColmapError
    from reconframe.server import WEB_ROOT
    monkeypatch.delenv("RECONFRAME_COLMAP", raising=False)
    monkeypatch.setenv("PATH", "")
    with pytest.raises(ColmapError) as error:
        discover_colmap()
    assert "no 'colmap' executable was found on PATH" in str(error.value) and "built with CUDA" in str(error.value)
    report = describe_error(f"ColmapError: {error.value}", "features", None)
    assert report["category"] == "colmap_missing" and "built with CUDA" in report["advice"]
    page = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
    assert "COLMAP 4.x built with CUDA" in page and "switch to Advanced" in page
