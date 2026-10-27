from __future__ import annotations

import json
from pathlib import Path

import pytest

from reconframe.application import ReconFrameService
from reconframe.server import WEB_ROOT

def _run(tmp_path: Path, sparse: object) -> Path:
    root = tmp_path / "run"
    (root / "state").mkdir(parents=True); (root / "diagnostics").mkdir()
    (root / "state/stages.json").write_text(json.dumps({"schema_version": 1, "stages": {}}))
    (root / "diagnostics/sparse.json").write_text(sparse if isinstance(sparse, str) else json.dumps(sparse))
    (root / "run.json").write_text(json.dumps({"schema_version": 1, "artifacts": {"stage_state": "state/stages.json",
                                                                                  "sparse_diagnostics": "diagnostics/sparse.json"}}))
    return root


def _model(model_id: str, registered: int, unregistered: int) -> dict[str, object]:
    return {"model_id": model_id, "registered_image_count": registered, "unregistered_image_count": unregistered}


@pytest.mark.parametrize(("sparse", "expected"), [
    ({"selected_model": "0", "models": [_model("0", 6, 6)]}, {"model_id": "0", "registered": 6, "total": 12, "partial": True}),
    ({"selected_model": "1", "models": {"0": _model("0", 2, 46), "1": _model("1", 48, 0)}}, {"model_id": "1", "registered": 48, "total": 48, "partial": False}),
    ({"selected_model": None, "models": [_model("0", 6, 6), _model("1", 6, 6)]}, None),   # review pending: the review shows counts
    ("not json", None),
    ({"selected_model": "7", "models": [_model("0", 6, 6)]}, None),
])
def test_registration_summary_uses_the_selected_model_counts(tmp_path: Path, sparse: object, expected: object) -> None:
    root = _run(tmp_path, sparse)
    stored = (root / "diagnostics/sparse.json").read_text()
    assert ReconFrameService().open_run(root)["registration"] == expected
    assert (root / "diagnostics/sparse.json").read_text() == stored          # read-only


def test_notice_is_rendered_with_actual_counts_only() -> None:
    html = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
    script = (WEB_ROOT / "app.js").read_text(encoding="utf-8")
    assert 'id="registrationNotice"' in html and 'id="resultRegistrationNotice"' in html
    assert "Only ${registered} of ${total} photos were registered" in script
    assert "renderRegistrationNotice($('registrationNotice'), status.registration?.registered, status.registration?.total)" in script
    assert "renderRegistrationNotice($('resultRegistrationNotice'), reconstruction.registered_images, reconstruction.total_audited_images)" in script
