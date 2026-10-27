from __future__ import annotations

import json
import struct
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from reconframe.application import ReconFrameService
from reconframe.errors import SparseModelError
from reconframe.server import LocalApiServer, WEB_ROOT
from reconframe.sparse_model import analyze_sparse_root
from reconframe.sparse_review import (
    generate_sparse_preview, sparse_model_detail, sparse_preview_data_path, sparse_review_summary,
)


def _write_model(path: Path, model_id: str, images: list[tuple[int, str, tuple[float, float, float]]], rgb: tuple[int, int, int]) -> None:
    model = path / model_id
    model.mkdir(parents=True)
    (model / "cameras.txt").write_text("1 SIMPLE_RADIAL 100 80 50 50 40 0.01\n", encoding="utf-8")
    image_lines: list[str] = []
    track: list[str] = []
    for image_id, name, tvec in images:
        image_lines.extend([f"{image_id} 1 0 0 0 {tvec[0]} {tvec[1]} {tvec[2]} 1 {name}", "10 20 7"])
        track.extend([str(image_id), "0"])
    (model / "images.txt").write_text("\n".join(image_lines) + "\n", encoding="utf-8")
    (model / "points3D.txt").write_text(
        f"7 1.25 -2 3.5 {rgb[0]} {rgb[1]} {rgb[2]} 0.5 {' '.join(track)}\n", encoding="utf-8",
    )


def _run(root: Path, *, multiple: bool = True, selected: str | None = None) -> Path:
    for relative in ("colmap/sparse", "diagnostics", "input", "state"):
        (root / relative).mkdir(parents=True, exist_ok=True)
    _write_model(root / "colmap/sparse", "0", [(1, "one.jpg", (0, 0, 0)), (2, "two.jpg", (1, 0, 0))], (12, 34, 56))
    if multiple:
        _write_model(root / "colmap/sparse", "1", [(2, "two.jpg", (0, 1, 0))], (200, 150, 100))
    manifest = {"schema_version": 1, "images": [{"relative_path": "one.jpg"}, {"relative_path": "two.jpg"}]}
    (root / "input/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "input/audit.json").write_text(json.dumps({"images": [{"relative_path": "one.jpg"}, {"relative_path": "two.jpg"}]}), encoding="utf-8")
    sparse, poses = analyze_sparse_root(root / "colmap/sparse", {"one.jpg", "two.jpg"})
    sparse["selected_model"] = selected if multiple else "0"
    sparse["selection_mode"] = "explicit_selection_required" if multiple and selected is None else ("explicit" if multiple else "automatic_single_model")
    poses["selected_model"] = sparse["selected_model"]
    (root / "diagnostics/sparse.json").write_text(json.dumps(sparse), encoding="utf-8")
    (root / "diagnostics/camera_poses.json").write_text(json.dumps(poses), encoding="utf-8")
    (root / "state/stages.json").write_text(json.dumps({"schema_version": 1, "stages": {"sparse_reconstruction": {"status": "completed"}}}), encoding="utf-8")
    (root / "run.json").write_text(json.dumps({
        "schema_version": 1, "status": "sparse_review_required" if sparse["selected_model"] is None else "sparse_complete",
        "source_root": str(root / "images"), "artifacts": {
            "sparse": "colmap/sparse", "sparse_diagnostics": "diagnostics/sparse.json",
            "camera_poses": "diagnostics/camera_poses.json", "input_manifest": "input/manifest.json",
            "stage_state": "state/stages.json", "audit": "input/audit.json",
        },
    }), encoding="utf-8")
    return root


def _get_json(url: str) -> tuple[int, dict[str, object]]:
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_sparse_review_summary_and_one_or_multiple_model_behavior(tmp_path: Path) -> None:
    multiple = sparse_review_summary(_run(tmp_path / "multiple"))
    assert multiple["status"] == "review_required"
    assert multiple["selected_model"] is None
    assert multiple["model_count"] == 2
    assert multiple["models"][0]["registered_image_count"] == 2
    assert multiple["models"][1]["unregistered_images"] == ["one.jpg"]
    assert multiple["models"][0]["camera_models"] == ["SIMPLE_RADIAL"]
    single = sparse_review_summary(_run(tmp_path / "single", multiple=False))
    assert single["status"] == "available"
    assert single["selected_model"] == "0"
    assert single["selection_mode"] == "automatic_single_model"


def test_sparse_preview_is_deterministic_preserves_rgb_and_cameras(tmp_path: Path) -> None:
    run = _run(tmp_path / "run")
    first = generate_sparse_preview(run, "0")
    assert first["cache_reused"] is False
    assert first["point_count"] == 1 and first["camera_count"] == 2
    assert first["bounds"] == {"min": [1.25, -2.0, 3.5], "max": [1.25, -2.0, 3.5]}
    assert first["cameras"][0]["direction"] == pytest.approx([0, 0, 1])
    data_path, _metadata = sparse_preview_data_path(run, "0")
    assert struct.unpack("<3f3B", data_path.read_bytes()) == pytest.approx((1.25, -2.0, 3.5, 12, 34, 56))
    second = generate_sparse_preview(run, "0")
    assert second["cache_reused"] is True
    assert second["model_identity"] == first["model_identity"]


def test_sparse_preview_cache_invalidates_when_model_identity_changes(tmp_path: Path) -> None:
    run = _run(tmp_path / "run")
    first = generate_sparse_preview(run, "0")
    points = run / "colmap/sparse/0/points3D.txt"
    points.write_text("# identity change\n" + points.read_text(encoding="utf-8"), encoding="utf-8")
    second = generate_sparse_preview(run, "0")
    assert second["cache_reused"] is False
    assert second["model_identity"] != first["model_identity"]


def test_sparse_detail_separates_inspection_selection_and_images(tmp_path: Path) -> None:
    run = _run(tmp_path / "run", selected="1")
    inspected = sparse_model_detail(run, "0")
    assert inspected["selected"] is False and inspected["selection_locked"] is True
    assert [image["registered"] for image in inspected["images"]] == [True, True]
    assert inspected["images"][0]["thumbnail_url"] == "/api/audit/thumbnail/0"
    selected = sparse_model_detail(run, "1")
    assert selected["selected"] is True
    assert [image["relative_path"] for image in selected["images"] if not image["registered"]] == ["one.jpg"]


def test_invalid_or_corrupt_sparse_model_is_rejected(tmp_path: Path) -> None:
    run = _run(tmp_path / "run")
    (run / "colmap/sparse/0/points3D.txt").write_text("malformed\n", encoding="utf-8")
    with pytest.raises(SparseModelError, match="Malformed 3D point"):
        sparse_review_summary(run)
    with pytest.raises(SparseModelError, match="Unknown sparse model"):
        sparse_model_detail(_run(tmp_path / "other"), "../../outside")


def test_sparse_review_api_preview_data_and_ui_contract(tmp_path: Path) -> None:
    run = _run(tmp_path / "run")
    service = ReconFrameService()
    service.open_run(run)
    server = LocalApiServer(service=service).start()
    try:
        status, summary = _get_json(server.url + "/api/sparse")
        assert status == 200 and summary["status"] == "review_required"
        status, detail = _get_json(server.url + "/api/sparse/model/0")
        assert status == 200 and detail["selected"] is False
        status, metadata = _get_json(server.url + "/api/sparse/model/0/preview/metadata")
        assert status == 200 and metadata["preview_format_version"] == 1
        with urllib.request.urlopen(server.url + "/api/sparse/model/0/preview/data", timeout=3) as response:
            assert response.status == 200 and len(response.read()) == 15
        status, error = _get_json(server.url + "/api/sparse/model/not-a-model")
        assert status == 400 and "Unknown sparse model" in error["error"]
    finally:
        server.close()
    html = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
    script = (WEB_ROOT / "app.js").read_text(encoding="utf-8")
    assert "Sparse Reconstruction Review" in html and "Select Model for Reconstruction" in html
    assert "Inspection does not select this model" in script
    assert "/api/model/select" in script and "/api/reconstruction/resume" in script
