from __future__ import annotations

import json
import shutil
import subprocess
import urllib.request

import pytest

from reconframe.server import LocalApiServer, WEB_ROOT

NODE = shutil.which("node")


def _evaluate(expression: str):
    """Evaluate a JavaScript expression against web/navigation.js in Node and return its JSON value."""
    script = (
        f"const nav = require({json.dumps(str(WEB_ROOT / 'navigation.js'))});\n"
        "const stage = (name, state) => ({name, state});\n"
        "const pending = ['audit','features','matching','sparse','dense_preparation','patchmatch','fusion','metric'].map(n => stage(n, 'pending'));\n"
        f"process.stdout.write(JSON.stringify({expression}));\n"
    )
    result = subprocess.run([NODE, "-e", script], capture_output=True, text=True, check=True, timeout=20)
    return json.loads(result.stdout)


def _status(pipeline: str, *, run: bool = True, audit: bool = True, stages: str = "null", active: bool = False) -> str:
    """JavaScript literal of a /api/status subset; `stages` is a JavaScript expression."""
    return (
        f"{{run_directory: {json.dumps('/runs/a' if run else None)}, pipeline: {{status: {json.dumps(pipeline)}}}, "
        f"audit: {{available: {json.dumps(audit)}}}, stages: {stages}, "
        f"active_job: {'{stage: \'reconstruction\'}' if active else 'null'}}}"
    )


needs_node = pytest.mark.skipif(NODE is None, reason="Node.js is required to evaluate the browser navigation module")


@needs_node
@pytest.mark.parametrize(("status", "result_available", "expected"), [
    (_status("completed"), "true", "result"),             # completed with a validated cloud opens on Result
    (_status("completed"), "false", "reconstruct"),       # completed state alone is not enough
    (_status("completed"), "null", "reconstruct"),
    (_status("running", active=True), "null", "reconstruct"),
    (_status("failed"), "null", "reconstruct"),
    (_status("cancelled"), "null", "reconstruct"),
    (_status("review_required"), "null", "reconstruct"),  # sparse-model review lives in Reconstruct
    (_status("idle", stages="pending.map(s => s.name === 'features' ? stage('features', 'completed') : s)"), "null", "reconstruct"),
    (_status("idle", stages="pending"), "null", "quality"),  # created, never started: frozen settings first
    (_status("idle", audit=False, stages="pending"), "null", "photos"),
    (_status("idle", run=False), "null", "photos"),
])
def test_initial_section_follows_actual_run_state(status: str, result_available: str, expected: str) -> None:
    assert _evaluate(f"nav.initialSection({status}, {result_available})") == expected


@needs_node
def test_sections_cannot_bypass_required_steps() -> None:
    new_before_audit = _evaluate(f"nav.availability({_status('idle', run=False)}, {{mode: 'new', auditReady: false, resultAvailable: null}})")
    assert new_before_audit == {"photos": True, "quality": False, "reconstruct": False, "result": False}
    new_after_audit = _evaluate(f"nav.availability({_status('idle', run=False)}, {{mode: 'new', auditReady: true, resultAvailable: null}})")
    assert new_after_audit == {"photos": True, "quality": True, "reconstruct": False, "result": False}
    # A run left open in the server does not unlock Reconstruct/Result while preparing a new reconstruction.
    stale_run = _evaluate(f"nav.availability({_status('completed')}, {{mode: 'new', auditReady: false, resultAvailable: true}})")
    assert stale_run["reconstruct"] is False and stale_run["result"] is False
    running = _evaluate(f"nav.availability({_status('running', active=True)}, {{mode: 'run', auditReady: false, resultAvailable: null}})")
    assert running == {"photos": True, "quality": True, "reconstruct": True, "result": False}
    unvalidated = _evaluate(f"nav.availability({_status('completed')}, {{mode: 'run', auditReady: false, resultAvailable: false}})")
    assert unvalidated["result"] is False
    validated = _evaluate(f"nav.availability({_status('completed')}, {{mode: 'run', auditReady: false, resultAvailable: true}})")
    assert validated["result"] is True
    assert _evaluate("nav.availability({}, {mode: null})") == {"photos": False, "quality": False, "reconstruct": False, "result": False}


@needs_node
def test_disallowed_section_falls_back_to_closest_earlier_one() -> None:
    allowed = '{photos: true, quality: true, reconstruct: false, result: false}'
    assert _evaluate(f"nav.resolveSection('result', {allowed})") == "quality"
    assert _evaluate(f"nav.resolveSection('photos', {allowed})") == "photos"
    assert _evaluate("nav.resolveSection('quality', {photos: false, quality: false, reconstruct: false, result: false})") is None


def test_workspace_markup_and_navigation_module_are_served() -> None:
    html = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
    script = (WEB_ROOT / "app.js").read_text(encoding="utf-8")
    assert 'id="home"' in html and "New reconstruction" in html and "Open existing reconstruction" in html
    for section in ("photos", "quality", "reconstruct", "result"):
        assert f'data-section="{section}"' in html and f'data-panel="{section}"' in html
    assert html.index("/navigation.js") < html.index("/app.js")
    assert "Nav.initialSection" in script and "Nav.availability" in script
    server = LocalApiServer().start()
    try:
        with urllib.request.urlopen(server.url + "/navigation.js", timeout=3) as response:
            assert response.status == 200 and b"initialSection" in response.read()
    finally:
        server.close()


def test_step_primary_actions_share_the_sticky_navigation() -> None:
    html = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
    script = (WEB_ROOT / "app.js").read_text(encoding="utf-8")
    css = (WEB_ROOT / "styles.css").read_text(encoding="utf-8")
    navigation = html[html.index('<div class="workflow-navigation">'):html.index('<p id="current"')]

    primary_actions = (
        "continueSetup", "startReconstruction", "frozenContinue",
        "resumeReconstruction", "viewResult", "openResultFolder",
    )
    for action in primary_actions:
        assert html.count(f'id="{action}"') == 1
        assert f'id="{action}"' in navigation

    assert 'id="cancel"' not in navigation and 'id="continueReconstruction"' not in navigation
    assert 'id="regeneratePreview"' not in navigation and 'id="selectSparseModel"' not in navigation
    assert "$('startReconstruction').hidden=mode!=='new' || section!=='quality'" in script
    assert "$('resumeReconstruction').hidden=section!=='reconstruct' || !resumable" in script
    assert "$('viewResult').hidden=section!=='reconstruct' || !allowed.result" in script
    assert "$('openResultFolder').hidden=section!=='result' || !allowed.result" in script
    assert "if (startPending || $('startReconstruction').disabled) return" in script
    assert ".workflow-navigation { position: sticky" in css and ".workflow-actions" in css


def test_quality_pending_checks_do_not_create_navigation_warnings() -> None:
    html = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
    script = (WEB_ROOT / "app.js").read_text(encoding="utf-8")
    navigation = html[html.index('<div class="workflow-navigation">'):html.index('<p id="current"')]
    quality = html[html.index('data-panel="quality"'):html.index('data-panel="reconstruct"')]

    assert 'id="startBlocked"' not in navigation
    assert 'id="startBlocked"' in quality
    assert "Checking the configuration." not in script
    assert "Checking COLMAP availability." not in script
    assert "Checking the results folder." not in script
    assert "const generation=++previewGeneration" in script
    assert "if (generation!==previewGeneration) return null" in script
    assert ".workflow-actions { display: flex; width: 176px; min-width: 176px" in (WEB_ROOT / "styles.css").read_text(encoding="utf-8")
