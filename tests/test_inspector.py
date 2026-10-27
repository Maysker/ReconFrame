from __future__ import annotations

import json
import os
import sqlite3
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from reconframe.application import ReconFrameService
from reconframe.application.workflow import workflow_status
from reconframe.inspector import overview, stage_detail
from reconframe.server import LocalApiServer, WEB_ROOT


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) if not isinstance(value, str) else value, encoding="utf-8")


def _run(tmp_path: Path) -> Path:
    """A small run in the current on-disk format, with deliberate gaps and hostile paths."""
    root = tmp_path / "run"
    artifacts = {
        "audit": "input/audit/audit.json", "stage_state": "state/stages.json", "pipeline_state": "state/pipeline.json",
        "commands": "logs/commands.json", "database": "colmap/database.db", "sparse": "colmap/sparse",
        "sparse_diagnostics": "diagnostics/sparse.json", "matching_diagnostics": "diagnostics/matching.json",
        "metric_diagnostics": "diagnostics/metric_calibration.json", "resolved_config": "config/reconstruction-resolved.json",
        "camera_poses": "../outside/camera_poses.json", "point_cloud": "outputs/cloud.ply",
    }
    _write(root / "run.json", {"schema_version": 1, "created_at": "2026-10-25T08:00:00+00:00", "source_root": "/photos",
                               "artifacts": artifacts, "preset": {"name": "Fast", "version": 1, "validation_status": "candidate"}})
    _write(root / "input/audit/audit.json", {"counts": {"discovered_images": 2, "decoded_images": 2, "decode_failures": 0,
                                                         "proposed_camera_groups": 1, "exact_duplicate_groups": 0,
                                                         "physical_aliases": 0}, "images": []})
    _write(root / "state/pipeline.json", {"status": "completed", "completed_stages": ["features", "matching", "sparse"]})
    _write(root / "state/stages.json", {"schema_version": 1, "stages": {
        "feature_extraction": {"status": "completed", "attempt": 3, "started_at": "2026-10-25T08:00:00+00:00",
                               "finished_at": "2026-10-25T08:00:30+00:00", "outputs": ["colmap/database.db"],
                               "details": {"image_count": 2, "camera_count": 1, "total_keypoints": 30}, "error": None,
                               "attempts": [{"attempt": 2, "status": "failed", "started_at": "2026-10-25T07:59:00+00:00",
                                             "finished_at": "2026-10-25T07:59:10+00:00", "error": "RuntimeError: boom"}]},
        "matching": {"status": "completed", "attempt": 1, "started_at": "2026-10-25T08:01:00+00:00",
                     "finished_at": "2026-10-25T08:01:05+00:00", "outputs": [], "details": None, "error": None, "attempts": []},
        "sparse_reconstruction": {"status": "completed", "attempt": 1, "started_at": "2026-10-25T08:02:00+00:00",
                                  "finished_at": "2026-10-25T08:02:20+00:00", "outputs": [], "details": None, "error": None,
                                  "attempts": []},
    }})
    # total_verified_inliers deliberately absent; sqlite_integrity present.
    _write(root / "diagnostics/matching.json", {"strategy": "exhaustive", "image_count": 2, "maximum_possible_pair_count": 1,
                                                "raw_matched_pair_count": 1, "geometrically_verified_pair_count": 0,
                                                "total_raw_correspondences": 12, "sqlite_integrity": "ok",
                                                "per_image_connectivity": [
                                                    {"name": "a.jpg", "raw_correspondences": 12, "raw_matched_image_count": 1,
                                                     "verified_image_count": 0, "verified_inliers": 0},
                                                    {"name": "b.jpg", "raw_correspondences": 12, "raw_matched_image_count": 1,
                                                     "verified_image_count": 0, "verified_inliers": 0}]})
    _write(root / "diagnostics/sparse.json", {"input_image_count": 2, "model_count": 1, "selected_model": "0",
                                              "selection_mode": "automatic_single_model", "models": [{
                                                  "model_id": "0", "registered_image_count": 1, "unregistered_image_count": 1,
                                                  "registration_percent": 50.0, "sparse_point_count": 7, "total_observations": 14,
                                                  "mean_track_length": 2.0, "mean_reprojection_error": 0.5,
                                                  "reprojection_error_aggregation": "test aggregation",
                                                  "cameras": [{"camera_id": 1, "model": "SIMPLE_RADIAL", "width": 4, "height": 3,
                                                               "params": [1.0, 2.0, 1.5, 0.0]}],
                                                  "per_image_observations": [{"image_name": "a.jpg", "observation_count": 14}],
                                                  "unregistered_images": ["b.jpg"]}]})
    _write(root / "diagnostics/metric_calibration.json", {"status": "metric_estimated", "control_validation": None,
                                                          "transform": {"scale": 2.5}, "checks": {"cameras_with_gps": 2},
                                                          "reasons": [], "warnings": ["few cameras"], "identity": {"method": "m"}})
    _write(root / "config/reconstruction-resolved.json", {"feature_extraction": {"max_image_size": 2400, "use_gpu": True},
                                                          "matching": {"strategy": "exhaustive"}, "mapper": {"min_model_size": 3}})
    _write(root / "logs/feature_extraction_group_0001.attempt-03.log",
           "I20261025 08:00:01 sift.cc] ok\n\x1b[0;33mW20261025 08:00:02 sift.cc] low texture\nE20261025 08:00:03 x.cc] bad\n")
    (tmp_path / "secret.log").write_text("E20261025 secret\n", encoding="utf-8")
    _write(root / "logs/commands.json", {"schema_version": 1, "commands": [
        {"name": "feature_extraction_group_0001", "attempt": 3, "argv": ["colmap", "feature_extractor", "--x", "1"],
         "shell_escaped": "colmap feature_extractor --x 1", "working_directory": ".", "exit_status": 0,
         "started_at": "2026-10-25T08:00:00+00:00", "finished_at": "2026-10-25T08:00:29+00:00",
         "log": "logs/feature_extraction_group_0001.attempt-03.log"},
        {"name": "matching_exhaustive", "attempt": 1, "argv": ["colmap", "exhaustive_matcher"], "exit_status": 0,
         "started_at": "2026-10-25T08:01:00+00:00", "finished_at": "2026-10-25T08:01:04+00:00", "log": "../secret.log"},
    ]})
    database = root / "colmap/database.db"
    database.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database) as connection:
        connection.executescript(
            "CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER);"
            "CREATE TABLE keypoints (image_id INTEGER, rows INTEGER, cols INTEGER, data BLOB);"
            "CREATE TABLE descriptors (image_id INTEGER, rows INTEGER, cols INTEGER, data BLOB);"
            "INSERT INTO images VALUES (1, 'a.jpg', 1), (2, 'b.jpg', 1);"
            "INSERT INTO keypoints VALUES (1, 30, 6, NULL), (2, 0, 6, NULL);"
            "INSERT INTO descriptors VALUES (1, 30, 128, NULL), (2, 0, 128, NULL);"
            "CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);"
            "CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB,"
            " config INTEGER);"
            f"INSERT INTO matches VALUES ({2**31 + 1}, 12, 2, NULL);"
            f"INSERT INTO two_view_geometries VALUES ({2**31 + 1}, 0, 2, NULL, 0);")
    (root / "colmap/sparse/0").mkdir(parents=True)
    (root / "colmap/sparse/0/points3D.bin").write_bytes(b"x" * 10)
    (root / "colmap/sparse-attempt-01").mkdir()
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside/camera_poses.json").write_text("{}", encoding="utf-8")
    (root / "outputs").mkdir()
    os.symlink(tmp_path / "outside/camera_poses.json", root / "outputs/cloud.ply")   # symlink escaping the run
    return root


def _snapshot(root: Path) -> dict[str, tuple[int, int]]:
    result = {}
    for directory, _subdirectories, files in os.walk(root):
        for name in files:
            stat = os.lstat(os.path.join(directory, name))
            result[os.path.join(directory, name)] = (stat.st_size, stat.st_mtime_ns)
    return result


def _rows(root: Path) -> dict[str, dict[str, Any]]:
    return {row["name"]: row for row in workflow_status(root, {})}


def _resolve(root: Path, source: str, key: str) -> Any:
    value = json.loads((root / source).read_text(encoding="utf-8"))
    for part in key.split("."):
        value = value[part]
    return value


def test_every_measured_value_equals_its_source(tmp_path: Path) -> None:
    root = _run(tmp_path)
    rows = _rows(root)
    for stage in ("audit", "features", "matching", "sparse", "metric"):
        detail = stage_detail(root, stage, rows[stage])
        for item in detail["measurements"]["values"]:
            if item["derived"]:
                continue
            assert item["value"] == _resolve(root, item["source"], item["key"]), (stage, item)


def test_missing_keys_nulls_and_derived_values_are_kept_apart(tmp_path: Path) -> None:
    root = _run(tmp_path)
    rows = _rows(root)
    matching = stage_detail(root, "matching", rows["matching"])
    assert {"label": "Verified inlier correspondences", "source": "diagnostics/matching.json",
            "key": "total_verified_inliers"} in matching["measurements"]["not_recorded"]
    assert not any(item["label"] == "Verified / raw correspondences" for item in matching["measurements"]["values"])
    assert any("no geometrically verified pair" in warning["message"] for warning in matching["warnings"])
    metric = stage_detail(root, "metric", rows["metric"])
    validation = next(item for item in metric["measurements"]["values"] if item["key"] == "control_validation")
    assert validation["stored_null"] is True and validation["value"] is None
    assert [warning["message"] for warning in metric["warnings"]] == ["few cameras"]
    assert "quality" not in json.dumps(matching).lower().replace("does not mean good quality", "")


def test_features_attempts_database_and_logs(tmp_path: Path) -> None:
    root = _run(tmp_path)
    detail = stage_detail(root, "features", _rows(root)["features"])
    assert detail["attempts"]["history"][0]["status"] == "failed"
    assert detail["attempts"]["missing_history"] == 1                 # attempt 3, only attempt 2 kept
    assert detail["database"]["features"]["per_image"] == [["a.jpg", 1, 30, 30], ["b.jpg", 1, 0, 0]]
    assert any("zero keypoints (keypoints.rows = 0): b.jpg" in warning["message"] for warning in detail["warnings"])
    assert detail["commands"]["items"][0]["argv"] == ["colmap", "feature_extractor", "--x", "1"]
    assert detail["commands"]["items"][0]["duration_seconds"] == 29.0
    log = detail["logs"][0]
    assert log["counts"] == {"W": 1, "E": 1, "F": 0} and log["lines"][0]["text"].startswith("W20261025")
    assert detail["settings"]["values"] == {"feature_extraction": {"max_image_size": 2400, "use_gpu": True}}


def test_paths_outside_the_run_are_never_read(tmp_path: Path) -> None:
    root = _run(tmp_path)
    rows = _rows(root)
    matching = stage_detail(root, "matching", rows["matching"])
    assert matching["logs"] == [{"path": "../secret.log", "available": False}]
    fusion = stage_detail(root, "fusion", rows["fusion"])
    poses = next(item for item in fusion["inputs"] if item["purpose"].startswith("Camera poses"))
    cloud = next(item for item in fusion["outputs"] if item["path"] == "outputs/cloud.ply")
    assert poses["exists"] is False and cloud["exists"] is False


def test_inspector_is_read_only_and_tolerates_gaps(tmp_path: Path) -> None:
    root = _run(tmp_path)
    before = _snapshot(root)
    rows = _rows(root)
    summary = overview(root, list(rows.values()))
    details = {stage: stage_detail(root, stage, row) for stage, row in rows.items()}
    assert _snapshot(root) == before                                  # no file written, no -wal/-shm created
    assert summary["preset"]["name"] == "Fast" and summary["commands_recorded"] is True
    assert details["patchmatch"]["measurements"]["note"] == "This stage has not run."
    assert details["sparse"]["intermediate"][0]["path"] == "colmap/sparse-attempt-01"
    assert details["metric"]["commands"]["note"].startswith("No external command")
    # A legacy run without command record, pipeline state or diagnostics still opens.
    (root / "logs/commands.json").unlink()
    (root / "state/pipeline.json").unlink()
    (root / "diagnostics/sparse.json").unlink()
    rows = _rows(root)
    assert overview(root, list(rows.values()))["commands_recorded"] is False
    sparse = stage_detail(root, "sparse", rows["sparse"])
    assert sparse["commands"]["recorded"] is False
    assert sparse["measurements"]["note"].startswith("No diagnostics file")


def test_inspector_api_and_markup(tmp_path: Path) -> None:
    root = _run(tmp_path)
    service = ReconFrameService()
    server = LocalApiServer(service=service).start()
    try:
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{server.url}/api/inspector", timeout=10)
        service.open_run(root)
        before = _snapshot(root)
        with urllib.request.urlopen(f"{server.url}/api/inspector", timeout=10) as response:
            value = json.loads(response.read())
        assert [stage["name"] for stage in value["stages"]][:3] == ["audit", "features", "matching"]
        with urllib.request.urlopen(f"{server.url}/api/inspector/stage/sparse", timeout=10) as response:
            assert json.loads(response.read())["label"] == "Sparse reconstruction"
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{server.url}/api/inspector/stage/nope", timeout=10)
        with urllib.request.urlopen(f"{server.url}/inspector.js", timeout=10) as response:
            assert b"ReconFrameInspector" in response.read()
        assert _snapshot(root) == before
    finally:
        server.close()
    html = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
    assert '<button id="openInspector" class="advanced-only"' in html and '<dialog id="inspector"' in html
    script = (WEB_ROOT / "inspector.js").read_text(encoding="utf-8")
    for forbidden in ("method:'POST'", "/start", "/api/stage/", "/api/model/select", "/api/job/cancel"):
        assert forbidden not in script, forbidden                     # the Inspector never triggers an action
