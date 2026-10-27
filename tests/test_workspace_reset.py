from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

from reconframe.server import WEB_ROOT

NODE = shutil.which("node")
SCRIPT = (WEB_ROOT / "app.js").read_text(encoding="utf-8")


def _function_source(name: str) -> str:
    # One-line functions end on their own line; multi-line ones at the first line that is only "}".
    match = re.search(rf"^function {name}\(\) \{{[^\n]*\}}$", SCRIPT, re.M) or re.search(
        rf"^function {name}\(\) \{{\n.*?^\}}$", SCRIPT, re.S | re.M)
    assert match, f"{name} not found in app.js"
    return match.group(0)


@pytest.mark.skipif(NODE is None, reason="Node.js is required to run the app.js function")
def test_new_reconstruction_resets_stale_log_error_and_check_state() -> None:
    # Runs the real resetWorkspaceState and clearError from app.js against stub elements, starting from the state a
    # previous run leaves behind: open COLMAP log, error message, rejected results folder, COLMAP without CUDA.
    harness = "\n".join([
        "const elements = {};",
        "const $ = (id) => elements[id] ??= {",
        "  hidden: false, open: false, dataset: {}, closed: 0,",
        "  classList: { items: new Set(), add(c) { this.items.add(c); }, remove(c) { this.items.delete(c); } },",
        "  close() { this.open = false; this.closed += 1; },",
        "};",
        "let setupUnlocked = true, auditSignature = 'a', resultSignature = 'r';",
        "let resultAvailable = true, reviewSignature = 'v', previewed = true, autoResult = true;",
        "let currentConfigurationPreset = 'Fast', customWorkingConfiguration = {dense: {}}, customBasePreset = 'Fast', customBaseConfiguration = {dense: {}};",
        "let startPending = true, previewGeneration = 7;",
        "let lastPipelineStatus = 'failed', pipelineErrorSignature = 's';",
        "let uiError = 'COLMAP failed', runPathValid = false, colmapAvailable = true, colmapCuda = false, gpuAvailable = true, configurationValid = false;",
        "let automaticAudit = {state: 'running'}, auditGeneration = 3, locationRequestSerial = 4;",
        "const renderPipelineError = () => {};",
        "$('logViewer').open = true; $('current').classList.add('error');",
        _function_source("clearError"),
        _function_source("resetWorkspaceState"),
        "resetWorkspaceState();",
        "process.stdout.write(JSON.stringify({",
        "  logOpen: $('logViewer').open, logClosed: $('logViewer').closed, uiError,",
        "  currentError: $('current').classList.items.has('error'), runPathValid, colmapAvailable, colmapCuda, gpuAvailable, configurationValid, startPending, previewGeneration,",
        "  currentConfigurationPreset, customWorkingConfiguration, customBasePreset, customBaseConfiguration,",
        "}));",
    ])
    result = subprocess.run([NODE, "-e", harness], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "logOpen": False, "logClosed": 1, "uiError": None, "currentError": False,
        "runPathValid": None, "colmapAvailable": None, "colmapCuda": None,
        "gpuAvailable": None, "configurationValid": None, "startPending": False, "previewGeneration": 8,
        "currentConfigurationPreset": None, "customWorkingConfiguration": None, "customBasePreset": None, "customBaseConfiguration": None,
    }


def test_reset_statements_are_not_inside_a_comment() -> None:
    code = "\n".join(line.split("//", 1)[0] for line in _function_source("resetWorkspaceState").splitlines())
    for statement in ("$('logViewer').close()", "clearError()", "runPathValid=null", "colmapAvailable=null", "colmapCuda=null"):
        assert statement in code, statement
