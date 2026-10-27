from __future__ import annotations

import re
from html.parser import HTMLParser

from reconframe.presets import PRESETS, list_presets, resolve_preset
from reconframe.server import WEB_ROOT


class _Classes(HTMLParser):
    """id -> (classes, hidden) for every element with an id, plus the classes of its ancestors."""

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[set[str]] = []
        self.elements: dict[str, set[str]] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        classes = set((values.get("class") or "").split())
        inherited = set().union(*self.stack) if self.stack else set()
        if values.get("id"):
            self.elements[values["id"]] = classes | inherited
        if tag not in {"input", "img", "br", "meta", "link"}:
            self.stack.append(classes)

    def handle_endtag(self, tag: str) -> None:
        if tag not in {"input", "img", "br", "meta", "link"} and self.stack:
            self.stack.pop()


def _elements() -> dict[str, set[str]]:
    parser = _Classes()
    parser.feed((WEB_ROOT / "index.html").read_text(encoding="utf-8"))
    return parser.elements


def test_technical_details_are_advanced_only() -> None:
    elements = _elements()
    for element in ("resourceChecks", "advanced", "storageNote", "presetStatus", "runLabel", "manualStages", "events",
                    "cloudBounds", "cloudPath", "regeneratePreview", "cameraPolicy", "auditDiagnostics", "colmapField"):
        assert "advanced-only" in elements[element], element
    assert "standard-only" in elements["readiness"]


def test_critical_messages_and_main_actions_are_visible_in_both_modes() -> None:
    elements = _elements()
    for element in ("current", "pipelineError", "colmapWarning", "startBlocked", "runPathMessage", "auditWarnings",
                    "locationSummary", "startReconstruction", "startAudit", "cancel", "resumeReconstruction",
                    "continueReconstruction", "selectSparseModel", "stageHero", "stages", "cloudViewer", "resultSummary",
                    "openResultFolder", "steps", "displayMode", "homeContinue", "newReconstruction", "openRun"):
        assert "advanced-only" not in elements[element] and "standard-only" not in elements[element], element


def test_display_mode_is_presentation_only_and_remembered_locally() -> None:
    script = (WEB_ROOT / "app.js").read_text(encoding="utf-8")
    block = script[script.index("// ---- Display level"):script.index("// ---- Error cards and logs ----")]
    assert "localStorage.getItem(DISPLAY_KEY)" in block and "localStorage.setItem(DISPLAY_KEY, value)" in block
    assert "catch(_error)" in block                                            # storage may be unavailable
    assert "request(" not in block and "selectedPreset" not in block           # no API call, no setting changed
    assert "'standard'" in block                                               # Standard is the default
    css = (WEB_ROOT / "styles.css").read_text(encoding="utf-8")
    assert "body:not(.display-advanced) .advanced-only { display: none !important; }" in css
    assert "body.display-advanced .standard-only { display: none !important; }" in css
    # The COLMAP path stays reachable in Standard whenever COLMAP is missing or built without CUDA.
    assert "$('colmapField').classList.toggle('advanced-only', colmapAvailable!==false && colmapCuda!==false)" in script


def test_preset_display_names_keep_technical_identifiers() -> None:
    script = (WEB_ROOT / "app.js").read_text(encoding="utf-8")
    assert "const PRESET_DISPLAY = {Fast: 'Fast', Balanced: 'Quality', Custom: 'Custom', High: 'High'};" in script
    assert "Efficient" not in script and "High Density" not in script
    assert "preset.name==='Custom' && selectedPreset!=='Custom'" in script     # Custom is offered in Advanced
    listed = [item["name"] for item in list_presets()["presets"]]
    assert listed == ["Fast", "Balanced", "Custom"]                            # identifiers and order unchanged; High hidden
    assert PRESETS["High"].offered is False and resolve_preset("High")["preset"]["version"] == 2
    balanced = resolve_preset("Balanced")
    assert balanced["preset"]["name"] == "Balanced" and balanced["resolved_configuration"]["dense"]["max_image_size"] == 3200


def test_flat_palette_without_decorative_effects() -> None:
    css = (WEB_ROOT / "styles.css").read_text(encoding="utf-8")
    root, rest = css.split(":root {", 1)[1].split("}", 1)
    assert "--bg: #0b0d0f" in root and "--accent:" in root
    assert "gradient" not in css and "backdrop-filter" not in css and "blur(" not in css
    assert re.findall(r"#[0-9a-fA-F]{3,8}\b", rest) == []                      # every colour comes from the palette
    shadows = re.findall(r"box-shadow:[^;]+", rest)
    assert shadows == ["box-shadow: inset 0 0 0 2px var(--accent)"]            # only the functional selection outline
    assert "background: var(--bg)" in rest.split("body {", 1)[1].split("}", 1)[0]
    viewer = (WEB_ROOT / "viewer.js").read_text(encoding="utf-8")
    assert "gl.clearColor(0.031, 0.035, 0.039, 1)" in viewer                   # neutral viewer background
