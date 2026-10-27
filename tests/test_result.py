from __future__ import annotations

import json
import struct
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import reconframe.result as result_module
from reconframe.application import ReconFrameService
from reconframe.ply import validate_ply
from reconframe.result import generate_preview, result_summary
from reconframe.server import LocalApiServer, WEB_ROOT
from test_fusion import _write_ply


def _completed_run(root: Path, *, point_count: int = 20, rgb: bool = True) -> Path:
    for relative in ("outputs", "diagnostics", "state", "input"):
        (root / relative).mkdir(parents=True, exist_ok=True)
    points = [(float(index), float(index % 5), float(-(index % 3))) for index in range(point_count)]
    cloud = root / "outputs/cloud.ply"
    _write_ply(cloud, points, rgb=rgb, normals=True)
    dense = {"schema_version": 1, **validate_ply(cloud), "fusion_input_type": "geometric", "runtime_seconds": 2.5}
    (root / "diagnostics/dense.json").write_text(json.dumps(dense), encoding="utf-8")
    (root / "diagnostics/sparse.json").write_text(json.dumps({
        "selected_model": "0", "input_image_count": 12,
        "models": [{"model_id": "0", "registered_image_count": 10, "sparse_point_count": 1234,
                    "mean_track_length": 4.25, "mean_reprojection_error": 0.42}],
    }), encoding="utf-8")
    (root / "diagnostics/patchmatch.json").write_text(json.dumps({
        "consistency_mode": "geometric", "runtime_seconds": 8.5,
    }), encoding="utf-8")
    (root / "input/manifest.json").write_text(json.dumps({
        "images": [{"relative_path": f"{index}.jpg"} for index in range(12)],
    }), encoding="utf-8")
    stages = {
        "feature_extraction": {}, "matching": {}, "sparse_reconstruction": {}, "dense_preparation": {},
        "patchmatch_stereo": {"status": "completed", "started_at": "2026-01-01T00:00:00+00:00", "finished_at": "2026-01-01T00:00:09+00:00"},
        "stereo_fusion": {"status": "completed", "started_at": "2026-01-01T00:00:09+00:00", "finished_at": "2026-01-01T00:00:12+00:00"},
    }
    (root / "state/stages.json").write_text(json.dumps({"schema_version": 1, "stages": stages}), encoding="utf-8")
    (root / "state/pipeline.json").write_text(json.dumps({
        "schema_version": 1, "status": "completed", "current_stage": None,
        "completed_stages": ["features", "matching", "sparse", "dense_preparation", "patchmatch", "fusion"],
        "next_stage": None, "started_at": "2026-01-01T00:00:00+00:00", "finished_at": "2026-01-01T00:00:12+00:00",
        "elapsed_seconds": 12.0, "active_started_at": None, "message": "Reconstruction complete", "error": None,
    }), encoding="utf-8")
    (root / "run.json").write_text(json.dumps({
        "status": "complete", "source_root": str(root / "images"),
        "preset": {"name": "Balanced", "version": 1, "validation_status": "verified"},
        "artifacts": {
            "point_cloud": "outputs/cloud.ply", "dense_diagnostics": "diagnostics/dense.json",
            "sparse_diagnostics": "diagnostics/sparse.json", "patchmatch_diagnostics": "diagnostics/patchmatch.json",
            "input_manifest": "input/manifest.json", "stage_state": "state/stages.json", "pipeline_state": "state/pipeline.json",
        },
    }), encoding="utf-8")
    return root


def _request(url: str, path: str, body: dict[str, object] | None = None) -> tuple[int, bytes, str]:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, response.read(), response.headers.get_content_type()
    except urllib.error.HTTPError as error:
        return error.code, error.read(), error.headers.get_content_type()


def test_preview_is_deterministic_limited_and_preserves_rgb(tmp_path: Path) -> None:
    run = _completed_run(tmp_path / "run", point_count=31)
    first = generate_preview(run, max_points=7)
    first_bytes = (run / "preview/cloud-preview.bin").read_bytes()
    second = generate_preview(run, max_points=7, force=True)
    assert first["preview_point_count"] == 7 and len(first_bytes) == 7 * 15
    assert first_bytes == (run / "preview/cloud-preview.bin").read_bytes()
    assert first["source_sha256"] == validate_ply(run / "outputs/cloud.ply")["sha256"]
    assert first["sampling_method"] == "stratified-index-center" and second["cache_reused"] is False
    for index in range(7):
        assert struct.unpack_from("BBB", first_bytes, index * 15 + 12) == (10, 20, 30)


def test_preview_streams_bounded_chunks_and_reuses_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _completed_run(tmp_path / "run", point_count=103)
    original = result_module.iter_ply_vertex_chunks
    seen: list[int] = []

    def small_chunks(path: Path):
        for xyz, rgb in original(path, chunk_size=7):
            seen.append(len(xyz))
            yield xyz, rgb

    monkeypatch.setattr(result_module, "iter_ply_vertex_chunks", small_chunks)
    first = generate_preview(run, max_points=11)
    modified = (run / "preview/cloud-preview.bin").stat().st_mtime_ns
    second = generate_preview(run, max_points=11)
    assert max(seen) <= 7 and first["preview_point_count"] == 11
    assert second["cache_reused"] is True
    assert (run / "preview/cloud-preview.bin").stat().st_mtime_ns == modified


def test_preview_cache_invalidates_when_source_identity_changes(tmp_path: Path) -> None:
    run = _completed_run(tmp_path / "run", point_count=10)
    first = generate_preview(run, max_points=5)
    _write_ply(run / "outputs/cloud.ply", [(float(index), 2.0, 3.0) for index in range(12)])
    dense = {"schema_version": 1, **validate_ply(run / "outputs/cloud.ply"), "fusion_input_type": "geometric", "runtime_seconds": 2.5}
    (run / "diagnostics/dense.json").write_text(json.dumps(dense), encoding="utf-8")
    second = generate_preview(run, max_points=5)
    assert second["cache_reused"] is False
    assert second["source_sha256"] != first["source_sha256"]
    assert second["source_point_count"] == 12


def test_completed_result_summary_and_existing_run(tmp_path: Path) -> None:
    run = _completed_run(tmp_path / "run")
    service = ReconFrameService()
    opened = service.open_run(run)
    result = service.result()
    assert opened["pipeline"]["status"] == "completed"
    assert result["available"] is True and result["cloud"]["point_count"] == 20
    assert result["reconstruction"]["registered_images"] == 10
    assert result["reconstruction"]["total_audited_images"] == 12
    assert result["reconstruction"]["preset"]["name"] == "Balanced"
    assert result["reconstruction"]["runtimes_seconds"]["patchmatch"] == 8.5


def test_result_api_preview_and_ui_state(tmp_path: Path) -> None:
    run = _completed_run(tmp_path / "run")
    service = ReconFrameService(); service.open_run(run)
    server = LocalApiServer(service=service).start()
    try:
        status, raw, content_type = _request(server.url, "/api/result")
        assert status == 200 and content_type == "application/json"
        assert json.loads(raw)["available"] is True
        status, raw, _ = _request(server.url, "/api/result/preview", {"max_points": 6})
        preview = json.loads(raw)
        assert status == 200 and preview["preview_point_count"] == 6
        status, raw, content_type = _request(server.url, "/api/result/preview/data")
        assert status == 200 and content_type == "application/octet-stream" and len(raw) == 6 * 15
    finally:
        server.close()
    html = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
    script = (WEB_ROOT / "app.js").read_text(encoding="utf-8")
    viewer = (WEB_ROOT / "viewer.js").read_text(encoding="utf-8")
    assert "Reconstruction result" in html and "Fit to cloud" in html and "Point size" in html
    assert "/api/result/preview" in script and "pipeline.status==='completed'" in script
    assert "mousedown" in viewer and "wheel" in viewer and "gl.POINTS" in viewer


@pytest.mark.parametrize("pipeline_status", ["idle", "failed", "cancelled"])
def test_incomplete_or_failed_result_is_unavailable(tmp_path: Path, pipeline_status: str) -> None:
    run = _completed_run(tmp_path / pipeline_status)
    state = json.loads((run / "state/pipeline.json").read_text())
    state.update(status=pipeline_status, message=f"Pipeline {pipeline_status}")
    (run / "state/pipeline.json").write_text(json.dumps(state), encoding="utf-8")
    result = result_summary(run)
    assert result["available"] is False and result["status"] == pipeline_status
    with pytest.raises(ValueError, match="Pipeline"):
        generate_preview(run, max_points=5)


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_completed_result_rejects_missing_or_corrupt_cloud(tmp_path: Path, damage: str) -> None:
    run = _completed_run(tmp_path / damage)
    cloud = run / "outputs/cloud.ply"
    if damage == "missing":
        cloud.unlink()
    else:
        cloud.write_bytes(cloud.read_bytes()[:-1])
    result = result_summary(run)
    assert result["available"] is False and result["status"] == "invalid"
    assert "missing" in result["message"].lower() if damage == "missing" else "validation" in result["message"].lower()
