from __future__ import annotations

from pathlib import Path

import pytest

from reconframe.errors import PipelineReviewRequired
from reconframe.orchestration import ReconstructionOrchestrator, note_model_selection, pipeline_state

from test_orchestration import _operations, _run


def test_resume_without_a_selected_model_cannot_skip_the_review(tmp_path: Path) -> None:
    """Fixture: several sparse models and no selection. Resuming again pauses again; no dense stage runs."""
    root = _run(tmp_path / "run")
    with pytest.raises(PipelineReviewRequired):
        ReconstructionOrchestrator(root, _operations(root, [], selected=None)).run(resume=False)
    for _attempt in range(2):
        calls: list[str] = []
        with pytest.raises(PipelineReviewRequired):
            ReconstructionOrchestrator(root, _operations(root, calls, selected=None)).run(resume=True)
        assert "dense_preparation" not in calls and calls[-1] == "sparse"
        state = pipeline_state(root)
        assert state["status"] == "review_required" and state["review_resolved"] is False
    note_model_selection(root, "0")
    assert pipeline_state(root)["review_resolved"] is True
    continued: list[str] = []
    assert ReconstructionOrchestrator(root, _operations(root, continued, selected="0")).run(resume=True)["status"] == "completed"
    assert "dense_preparation" in continued
