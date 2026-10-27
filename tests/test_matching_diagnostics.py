from __future__ import annotations

import json
import os
import sqlite3
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from reconframe.application import ReconFrameService
from reconframe.matching_diagnostics import PAIR_ID_FACTOR, database_report, min_num_inliers, pairs_page
from reconframe.server import LocalApiServer, WEB_ROOT


def pair(a: int, b: int) -> int:
    low, high = sorted((a, b))
    return low * PAIR_ID_FACTOR + high


# Images 1..9. Verified chain 1-2-3-4 (weak link 2-3), triangle 5-6-7, image 8 matched but never verified,
# image 9 without any record. Pair 1-3 stored empty (raw matches below the threshold).
MATCHES = {pair(1, 2): 900, pair(2, 3): 40, pair(3, 4): 800, pair(5, 6): 700, pair(6, 7): 650, pair(5, 7): 600,
           pair(1, 3): 0, pair(4, 8): 30}
GEOMETRIES = {pair(1, 2): (850, 2), pair(2, 3): (20, 3), pair(3, 4): (760, 2), pair(5, 6): (690, 2),
              pair(6, 7): (640, 2), pair(5, 7): (590, 4), pair(1, 3): (0, 0), pair(4, 8): (0, 1)}


def _database(path: Path, *, keypoints: dict[int, int] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    keypoints = keypoints or {image: 1000 + 10 * image for image in range(1, 10)}
    with sqlite3.connect(path) as connection:
        connection.executescript(
            "CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER);"
            "CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);"
            "CREATE TABLE descriptors (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);"
            "CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);"
            "CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB,"
            " config INTEGER);")
        connection.executemany("INSERT INTO images VALUES (?, ?, 1)", [(i, f"img{i:02d}.jpg") for i in range(1, 10)])
        connection.executemany("INSERT INTO keypoints VALUES (?, ?, 6, zeroblob(4))", keypoints.items())
        connection.executemany("INSERT INTO descriptors VALUES (?, ?, 128, zeroblob(4))",
                               [(i, rows) for i, rows in keypoints.items() if i != 9])
        connection.executemany("INSERT INTO matches VALUES (?, ?, 2, zeroblob(8))", MATCHES.items())
        connection.executemany("INSERT INTO two_view_geometries VALUES (?, ?, 2, zeroblob(8), ?)",
                               [(p, rows, config) for p, (rows, config) in GEOMETRIES.items()])
    return path


@pytest.fixture
def run(tmp_path: Path) -> Path:
    root = tmp_path / "run"
    _database(root / "colmap/database.db")
    return root


def test_counts_follow_colmap_storage_semantics(run: Path) -> None:
    report = database_report(run, "colmap/database.db", ["colmap", "exhaustive_matcher"], None)
    m = report["matching"]
    assert m["possible_pairs"] == 36 and m["pairs_with_match_record"] == 8 and m["pairs_without_records"] == 28
    assert m["pairs_with_raw_matches"] == 7 and m["pairs_with_raw_matches_below_threshold"] == 1
    assert m["pairs_geometrically_verified"] == 6 and m["pairs_with_geometry_below_threshold"] == 2
    assert m["total_raw_correspondences"] == sum(MATCHES.values())
    assert m["total_verified_inliers"] == sum(rows for rows, _ in GEOMETRIES.values())
    assert m["configurations_all_records"] == {"CALIBRATED": 4, "DEGENERATE": 1, "PLANAR": 1, "UNCALIBRATED": 1,
                                               "UNDEFINED": 1}
    assert m["configurations_verified"] == {"CALIBRATED": 4, "PLANAR": 1, "UNCALIBRATED": 1}
    assert m["min_num_inliers"] == {"value": 15, "origin": "COLMAP 4.2.0 default (the recorded argv does not set it)"}
    f = report["features"]
    assert f["images_without_descriptor_record"] == ["img09.jpg"] and f["total_keypoints"] == sum(1000 + 10 * i for i in range(1, 10))


def test_graph_components_isolation_and_bridges(run: Path) -> None:
    g = database_report(run, "colmap/database.db", None, None)["graph"]
    assert [c["size"] for c in g["components"]] == [4, 3, 1, 1]
    assert g["isolated_images"] == ["img08.jpg", "img09.jpg"]
    assert g["isolated_without_records"] == ["img09.jpg"]           # img08 was matched; img09 never appears
    bridges = {tuple(b["images"]): b for b in g["bridges"]}
    assert set(bridges) == {("img01.jpg", "img02.jpg"), ("img02.jpg", "img03.jpg"), ("img03.jpg", "img04.jpg")}
    weakest = g["bridges"][0]
    assert weakest["images"] == ["img02.jpg", "img03.jpg"] and weakest["verified_inliers"] == 20
    assert weakest["configuration"] == "UNCALIBRATED" and weakest["sides"] == [2, 2] and weakest["raw_matches"] == 40
    per_image = {row[0]: row for row in g["per_image"]}
    assert per_image["img02.jpg"][2:] == [2, 2, 2, 940, 870]       # pair records, raw neighbours, verified, sums
    assert per_image["img08.jpg"][2:] == [1, 1, 0, 30, 0]


def test_hypotheses_are_relative_and_skip_degenerate_spread(run: Path, tmp_path: Path) -> None:
    report = database_report(run, "colmap/database.db", None, None)
    by_label = {h["label"]: h for h in report["hypotheses"]}
    pairs = by_label["Verified inliers of a pair low relative to the other verified pairs"]
    assert pairs["computed"] is False and "fewer than 8" in pairs["reason"]    # only 6 verified pairs
    flat = tmp_path / "flat/colmap/database.db"
    _database(flat, keypoints={image: 5000 for image in range(1, 10)})
    keypoints = next(h for h in database_report(tmp_path / "flat", "colmap/database.db", None, None)["hypotheses"]
                     if h["label"].startswith("Keypoint"))
    assert keypoints["computed"] is False and "interquartile range is zero" in keypoints["reason"]
    spread = tmp_path / "spread/colmap/database.db"
    _database(spread, keypoints={**{image: 5000 + image for image in range(1, 9)}, 9: 100})
    keypoints = next(h for h in database_report(tmp_path / "spread", "colmap/database.db", None, None)["hypotheses"]
                     if h["label"].startswith("Keypoint"))
    assert keypoints["computed"] is True and keypoints["images"] == ["img09.jpg"]


def test_consistency_with_stored_diagnostics(run: Path) -> None:
    stored = {"image_count": 9, "raw_matched_pair_count": 7, "geometrically_verified_pair_count": 6,
              "total_raw_correspondences": sum(MATCHES.values()), "total_verified_inliers": 1,
              "per_image_connectivity": [{"name": "img02.jpg", "verified_image_count": 2}]}
    rows = {row["label"]: row for row in database_report(run, "colmap/database.db", None, stored)["consistency"]}
    assert rows["Geometrically verified pairs"]["equal"] is True
    assert rows["Verified inliers"]["equal"] is False and rows["Verified inliers"]["stored"] == 1


def test_threshold_from_argv_and_pair_pages(run: Path) -> None:
    assert min_num_inliers(["colmap", "x", "--TwoViewGeometry.min_num_inliers", "30"]) == {"value": 30, "origin": "recorded matcher argv"}
    assert min_num_inliers(None)["origin"].endswith("no matcher argv recorded")
    page = pairs_page(run, "colmap/database.db", None, offset=0, limit=3, sort="verified_asc")
    assert page["total"] == 8 and len(page["rows"]) == 3
    assert page["rows"][0][:5] == ["img01.jpg", "img03.jpg", 0, 0, "UNDEFINED"]
    assert [row[3] for row in page["rows"]] == [0, 0, 20]
    assert pairs_page(run, "colmap/database.db", None, offset=3, limit=3, sort="verified_asc")["rows"][0][3] == 590
    image = pairs_page(run, "colmap/database.db", None, image="img03.jpg", sort="name")
    assert [row[:2] for row in image["rows"]] == [["img01.jpg", "img03.jpg"], ["img02.jpg", "img03.jpg"], ["img03.jpg", "img04.jpg"]]
    assert image["rows"][1][5] == 0.5
    assert pairs_page(run, "colmap/database.db", None, limit=10_000)["limit"] == 500
    with pytest.raises(ValueError):
        pairs_page(run, "colmap/database.db", None, sort="drop table")


def test_read_only_and_paths_stay_in_the_run(run: Path, tmp_path: Path) -> None:
    before = {name: os.stat(run / "colmap" / name).st_mtime_ns for name in os.listdir(run / "colmap")}
    database_report(run, "colmap/database.db", None, None)
    pairs_page(run, "colmap/database.db", None)
    assert {name: os.stat(run / "colmap" / name).st_mtime_ns for name in os.listdir(run / "colmap")} == before
    assert sorted(os.listdir(run / "colmap")) == ["database.db"]   # no -wal / -shm created
    _database(tmp_path / "elsewhere.db")
    from reconframe.matching_diagnostics import DatabaseUnavailable
    with pytest.raises(DatabaseUnavailable):
        database_report(run, "../elsewhere.db", None, None)


def test_pairs_api_and_ui_hooks(run: Path) -> None:
    (run / "run.json").write_text(json.dumps({"schema_version": 1, "artifacts": {
        "database": "colmap/database.db", "audit": "input/audit/audit.json"}}), encoding="utf-8")
    (run / "input/audit").mkdir(parents=True)
    (run / "input/audit/audit.json").write_text(json.dumps({"counts": {}, "images": []}), encoding="utf-8")
    service = ReconFrameService(); service.open_run(run)
    server = LocalApiServer(service=service).start()
    try:
        with urllib.request.urlopen(f"{server.url}/api/inspector/pairs?limit=2&sort=verified_desc", timeout=10) as response:
            page = json.loads(response.read())
        assert page["total"] == 8 and page["rows"][0][:4] == ["img01.jpg", "img02.jpg", 900, 850]
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(f"{server.url}/api/inspector/pairs?sort=bogus", timeout=10)
        assert error.value.code == 400
    finally:
        server.close()
    script = (WEB_ROOT / "inspector.js").read_text(encoding="utf-8")
    assert "/api/inspector/pairs?" in script and "matrixView" in script
