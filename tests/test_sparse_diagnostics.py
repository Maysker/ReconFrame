from __future__ import annotations

import json
import math
import shutil
import struct
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from reconframe.application import ReconFrameService
from reconframe.inspector import stage_detail
from reconframe.server import LocalApiServer, WEB_ROOT
from reconframe.sparse_diagnostics import (SparseUnavailable, image_detail, model_report, parse_mapper_log, project,
                                           public, triangulation_angles)

# Reference pixels computed with pycolmap 4.2.1 Camera.img_from_cam (COLMAP's own C++ projection), 1920×1440 cameras.
# The third point lies behind the camera, where COLMAP returns no projection.
REFERENCE_POINTS = [[0.657494516534312, 0.4993287088341197, 1.254818478606229],
                    [0.686554332664689, 0.3197856125031434, 2.5922414491523456], [0.3, -0.2, -1.0]]
REFERENCE = {
    "SIMPLE_PINHOLE": ([1200, 960, 720], [[1588.7709603364601, 1197.5148444311164], [1277.8196226539885, 868.0351049587819]]),
    "PINHOLE": ([1210, 1190, 955, 725], [[1589.0107183392638, 1198.535554060857], [1275.4681195094386, 871.8014790841253]]),
    "SIMPLE_RADIAL": ([1200, 960, 720, -0.08], [[1566.9954571044477, 1180.9776207134698], [1275.6492023490564, 867.0241592060864]]),
    "RADIAL": ([1200, 960, 720, -0.08, 0.02], [[1569.3521009129581, 1182.7673541340434], [1275.6955211172772, 867.0457337195097]]),
    "OPENCV": ([1210, 1190, 955, 725, -0.1, 0.03, 0.001, -0.002],
               [[1563.2570788142202, 1180.5980468421776], [1272.3355266354079, 870.5627007690766]]),
    "OPENCV_FISHEYE": ([600, 610, 960, 720, 0.05, -0.01, 0.002, -0.0005],
                       [[1242.4770620856218, 938.1002551227007], [1115.2211493662753, 793.5044255464271]]),
    "FULL_OPENCV": ([1210, 1190, 955, 725, -0.1, 0.03, 0.001, -0.002, 0.004, 0.01, -0.003, 0.0007],
                    [[1561.1380498902133, 1179.0153677066749], [1272.072064373051, 870.4420127897043]]),
    "FOV": ([700, 690, 960, 720, 0.9], [[1310.7204682800939, 982.5467002537614], [1153.9667075758634, 809.0558089682596]]),
    "FOV_small_omega": ([700, 690, 960, 720, 0.005], [[1326.7836192291518, 994.5714540356969], [1145.394525525547, 805.1200685690184]]),
    "SIMPLE_RADIAL_FISHEYE": ([600, 960, 720, 0.04], [[1241.8345051001986, 934.0368565784704], [1115.1061574562805, 792.2458736406962]]),
    "RADIAL_FISHEYE": ([600, 960, 720, 0.04, -0.006], [[1241.6431563730537, 933.8915383887979], [1115.100100802311, 792.2430525518076]]),
    "THIN_PRISM_FISHEYE": ([600, 610, 960, 720, 0.05, -0.01, 0.001, -0.002, 0.002, -0.0005, 0.0008, -0.0006],
                           [[1241.9134879551507, 937.936016798011], [1115.040729221683, 793.466254161271]]),
}
MODEL_IDS = {"SIMPLE_PINHOLE": 0, "PINHOLE": 1, "SIMPLE_RADIAL": 2, "EQUIRECTANGULAR": 17}


@pytest.mark.parametrize("name", sorted(REFERENCE))
def test_projection_matches_pycolmap_reference(name: str) -> None:
    params, pixels = REFERENCE[name]
    uv, valid = project("FOV" if name.startswith("FOV") else name, params, np.array(REFERENCE_POINTS))
    assert valid.tolist() == [True, True, False]
    assert np.max(np.abs(uv[:2] - np.array(pixels))) < 1e-9
    with pytest.raises(ValueError):
        project("EQUIRECTANGULAR", [1, 1], np.array(REFERENCE_POINTS))


def test_triangulation_angles_on_known_geometry() -> None:
    centres = np.array([[-1.0, 0, 0], [1.0, 0, 0], [0, 0, 0]])
    xyz = np.array([[0, 0, 1.0], [0, 0, math.sqrt(3)], [0, 0, 0.2], [5, 5, 5.0]])
    # Point 0: rays from (−1,0,0) and (1,0,0) meet at 90°. Point 1: 60°. Point 3: seen only from centre 2, no pair,
    # angle 0.
    point = np.array([0, 0, 1, 1, 2, 2, 2, 3])
    image = np.array([0, 1, 0, 1, 0, 1, 2, 2])
    angles = triangulation_angles(centres, point, image, xyz)
    assert angles[0] == pytest.approx(90.0) and angles[1] == pytest.approx(60.0)
    # Point 2 has three images: the outer pair folds to 22.62°, each outer–middle pair gives atan(1 / 0.2) = 78.69°;
    # the point's angle is the maximum.
    assert angles[2] == pytest.approx(math.degrees(math.atan(1 / 0.2)))
    assert angles[3] == 0.0
    # A point at a projection centre has a zero ray; COLMAP returns 0 for that pair.
    assert triangulation_angles(np.zeros((2, 3)), np.array([0, 0]), np.array([0, 1]), np.zeros((1, 3)))[0] == 0.0


# ---- Synthetic COLMAP binary models ----

def _write_model(folder: Path, cameras: list[tuple[int, str, int, int, list[float]]],
                 images: list[tuple[int, list[float], list[float], int, str, list[tuple[float, float, int]]]],
                 points: list[tuple[int, list[float], float, list[tuple[int, int]]]]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "cameras.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", len(cameras)))
        for camera_id, model, width, height, params in cameras:
            stream.write(struct.pack("<iiQQ", camera_id, MODEL_IDS[model], width, height))
            stream.write(struct.pack(f"<{len(params)}d", *params))
    with (folder / "images.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", len(images)))
        for image_id, qvec, tvec, camera_id, name, points2d in images:
            stream.write(struct.pack("<i7di", image_id, *qvec, *tvec, camera_id) + name.encode() + b"\0")
            stream.write(struct.pack("<Q", len(points2d)))
            for x, y, point_id in points2d:
                stream.write(struct.pack("<ddq", x, y, point_id))
    with (folder / "points3D.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", len(points)))
        for point_id, xyz, error, track in points:
            stream.write(struct.pack("<Q3d3Bd", point_id, *xyz, 128, 128, 128, error))
            stream.write(struct.pack("<Q", len(track)))
            for image_id, index in track:
                stream.write(struct.pack("<ii", image_id, index))
    return folder


IDENTITY = [1.0, 0.0, 0.0, 0.0]


def _model_a(folder: Path) -> Path:
    # PINHOLE f = 100, c = (50, 50). Projection centres (0,0,0), (1,0,0), (0,1,0), identity rotations, t = −C.
    # Point 1 (0,0,10) projects to (50,50), (40,50), (50,40); observations offset by 5, 0 and 1 px → stored mean 2.
    # Point 2 (1,1,5) projects to (70,70), (50,70); observations offset by 0 and 2 px → mean 1.
    # Point 3 (0,0,−5) is behind both cameras that observe it.
    images = [
        (1, IDENTITY, [0, 0, 0], 1, "img01.jpg", [(53, 54, 1), (70, 70, 2), (10, 10, 3), (1, 1, -1)]),
        (2, IDENTITY, [-1, 0, 0], 1, "img02.jpg", [(40, 50, 1), (50, 72, 2), (10, 10, 3)]),
        (3, IDENTITY, [0, -1, 0], 1, "img03.jpg", [(50, 41, 1), (5, 5, -1)]),
    ]
    points = [(1, [0, 0, 10], 2.0, [(1, 0), (2, 0), (3, 0)]), (2, [1, 1, 5], 1.0, [(1, 1), (2, 1)]),
              (3, [0, 0, -5], 0.0, [(1, 2), (2, 2)])]
    return _write_model(folder, [(1, "PINHOLE", 100, 100, [100, 100, 50, 50])], images, points)


def _model_b(folder: Path) -> Path:
    # A different model of two other images with a SIMPLE_PINHOLE camera; one point, exact observations.
    images = [(4, IDENTITY, [0, 0, 0], 2, "img04.jpg", [(50, 50, 7)]), (5, IDENTITY, [-2, 0, 0], 2, "img05.jpg", [(30, 50, 7)])]
    return _write_model(folder, [(2, "SIMPLE_PINHOLE", 100, 100, [100, 50, 50])], images, [(7, [0, 0, 10], 0.0, [(4, 0), (5, 0)])])


MAPPER_LOG = """COMMAND: colmap mapper
I20261024 10:00:00.000000 1 incremental_pipeline.cc:353] Loading database
I20261024 10:00:00.100000 1 incremental_pipeline.cc:465] Finding good initial image pair
I20261024 10:00:00.200000 1 incremental_pipeline.cc:472] => No good initial image pair found.
I20261024 10:00:00.200100 1 incremental_pipeline.cc:800] Discarding reconstruction due to no initial pair
I20261024 10:00:00.200200 1 incremental_pipeline.cc:429] => Relaxing the initialization constraints.
I20261024 10:00:00.300000 1 incremental_pipeline.cc:465] Finding good initial image pair
I20261024 10:00:00.300100 1 incremental_pipeline.cc:472] => No good initial image pair found.
I20261024 10:00:00.300200 1 incremental_pipeline.cc:800] Discarding reconstruction due to no initial pair
I20261024 10:00:00.300300 1 incremental_pipeline.cc:442] => Relaxing the initialization constraints.
I20261024 10:00:00.400000 1 incremental_pipeline.cc:465] Finding good initial image pair
I20261024 10:00:00.500000 1 incremental_pipeline.cc:492] Registering initial image pair #1 and #2
I20261024 10:00:00.600000 1 incremental_pipeline.cc:510] Global bundle adjustment
I20261024 10:00:00.700000 1 incremental_pipeline.cc:620] Registering image #9 (num_reg_frames=2)
I20261024 10:00:00.700100 1 incremental_pipeline.cc:623] => Image sees 3 / 40 points
I20261024 10:00:00.800000 1 incremental_pipeline.cc:646] => Could not register, trying another image.
I20261024 10:00:00.900000 1 incremental_pipeline.cc:620] Registering image #3 (num_reg_frames=2)
I20261024 10:00:00.900100 1 incremental_pipeline.cc:623] => Image sees 30 / 50 points
I20261024 10:00:01.000000 1 incremental_pipeline.cc:88] Retriangulation and Global bundle adjustment
W20261024 10:00:01.100000 1 incremental_pipeline.cc:160] Final alignment w.r.t. prior positions failed
I20261024 10:00:01.500000 1 incremental_pipeline.cc:826] Keeping successful reconstruction
I20261024 10:00:01.600000 1 incremental_pipeline.cc:465] Finding good initial image pair
I20261024 10:00:01.700000 1 incremental_pipeline.cc:472] => No good initial image pair found.
I20261024 10:00:01.700100 1 incremental_pipeline.cc:800] Discarding reconstruction due to no initial pair
I20261024 10:00:01.800000 1 timer.cc:90] Elapsed time: 0.030 [minutes]
"""


def _run(tmp_path: Path) -> Path:
    root = tmp_path / "run"
    _model_a(root / "colmap/sparse/0")
    _model_b(root / "colmap/sparse/1")
    (root / "logs").mkdir(parents=True)
    (root / "logs/sparse_mapper.attempt-01.log").write_text(MAPPER_LOG, encoding="utf-8")
    (root / "logs/commands.json").write_text(json.dumps({"commands": [{
        "name": "sparse_mapper", "attempt": 1, "argv": ["colmap", "mapper", "--Mapper.filter_min_tri_angle", "2"],
        "log": "logs/sparse_mapper.attempt-01.log"}]}), encoding="utf-8")
    (root / "state").mkdir()
    (root / "state/stages.json").write_text(json.dumps({"stages": {"sparse_reconstruction": {"status": "completed", "attempt": 1}}}))
    (root / "diagnostics").mkdir()
    (root / "diagnostics/sparse.json").write_text(json.dumps({"input_image_count": 6, "model_count": 2, "selected_model": "0",
        "models": [{"model_id": "0", "registered_image_count": 3, "sparse_point_count": 3, "total_observations": 7,
                    "mean_track_length": 7 / 3, "mean_reprojection_error": 999.0}]}))
    (root / "input/audit").mkdir(parents=True)
    (root / "input/audit/audit.json").write_text(json.dumps({"counts": {}, "images": []}))
    (root / "run.json").write_text(json.dumps({"schema_version": 1, "artifacts": {
        "sparse": "colmap/sparse", "sparse_diagnostics": "diagnostics/sparse.json", "audit": "input/audit/audit.json",
        "database": "colmap/database.db", "commands": "logs/commands.json"}}))
    return root


def test_model_counts_errors_and_tracks(tmp_path: Path) -> None:
    root = _run(tmp_path)
    report = public(model_report(root, "colmap/sparse", "0", ["colmap", "mapper", "--Mapper.filter_min_tri_angle", "2"]))
    c = report["counts"]
    assert (c["registered_images"], c["points3D"], c["observations"], c["points2D_in_registered_images"]) == (3, 3, 7, 9)
    assert c["references_to_missing_points"] == 0 and c["points_whose_track_length_differs_from_image_references"] == 0
    assert report["track_length"]["histogram"] == [[2, 2], [3, 1]]
    e = report["observation_error"]
    assert e["not_projectable"] == 2 and e["distribution"]["count"] == 5          # point 3 is behind both cameras
    assert e["distribution"]["max"] == pytest.approx(5.0) and e["distribution"]["mean"] == pytest.approx(8 / 5)
    assert e["stored_vs_computed"]["points_compared"] == 2 and e["stored_vs_computed"]["points_not_compared"] == 1
    assert e["stored_vs_computed"]["max_abs_difference_px"] == pytest.approx(0.0, abs=1e-12)
    stored = report["stored_point_error"]
    assert stored["distribution"]["mean"] == pytest.approx(1.0) and stored["weighted_mean_px"] == pytest.approx(8 / 7)
    rows = {row[0]: row for row in report["per_image"]}
    assert rows["img01.jpg"][3:10] == [4, 3, 0.75, pytest.approx(2.5), pytest.approx(2.5), pytest.approx(5.0), 1]
    assert rows["img03.jpg"][6] == pytest.approx(1.0)
    tri = report["triangulation_angle"]
    assert tri["filter_min_tri_angle"] == {"value": 2.0, "origin": "recorded mapper argv"}
    # Largest pair angle per point, from the rays point − centre: point 1 between centres (1,0,0) and (0,1,0),
    # point 2 between (0,0,0) and (1,0,0), point 3 between (0,0,0) and (1,0,0).
    ray_angle = lambda a, b: math.degrees(math.acos(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))))
    expected = sorted([ray_angle([-1, 0, 10], [0, -1, 10]), ray_angle([1, 1, 5], [0, 1, 5]), ray_angle([0, 0, -5], [-1, 0, -5])])
    assert [tri["distribution"][k] for k in ("min", "median", "max")] == pytest.approx(expected)
    assert {h["computed"] for h in report["hypotheses"]} == {False}                       # fewer than 8 images


def test_text_model_equals_binary(tmp_path: Path) -> None:
    root = _run(tmp_path)
    text = root / "colmap/text/0"
    text.mkdir(parents=True)
    (text / "cameras.txt").write_text("# c\n1 PINHOLE 100 100 100 100 50 50\n")
    (text / "images.txt").write_text(
        "1 1 0 0 0 0 0 0 1 img01.jpg\n53 54 1 70 70 2 10 10 3 1 1 -1\n"
        "2 1 0 0 0 -1 0 0 1 img02.jpg\n40 50 1 50 72 2 10 10 3\n3 1 0 0 0 0 -1 0 1 img03.jpg\n50 41 1 5 5 -1\n")
    (text / "points3D.txt").write_text("1 0 0 10 1 1 1 2.0 1 0 2 0 3 0\n2 1 1 5 1 1 1 1.0 1 1 2 1\n3 0 0 -5 1 1 1 0 1 2 2 2\n")
    binary = public(model_report(root, "colmap/sparse", "0", None))
    parsed = public(model_report(root, "colmap/text", "0", None))
    for key in ("counts", "track_length", "observation_error", "triangulation_angle", "per_image"):
        a, b = binary[key], parsed[key]
        if key == "observation_error":
            a, b = {k: v for k, v in a.items() if k != "method"}, {k: v for k, v in b.items() if k != "method"}
        if key == "track_length":
            a, b = a["histogram"], b["histogram"]
        assert a == b


def test_unsupported_camera_model_is_not_computed(tmp_path: Path) -> None:
    folder = _write_model(tmp_path / "run/colmap/sparse/0", [(1, "EQUIRECTANGULAR", 200, 100, [200, 100])],
                          [(1, IDENTITY, [0, 0, 0], 1, "a.jpg", [(1, 1, 1)]), (2, IDENTITY, [1, 0, 0], 1, "b.jpg", [(2, 2, 1)])],
                          [(1, [0, 0, 5], 0.5, [(1, 0), (2, 0)])])
    report = public(model_report(folder.parents[2], "colmap/sparse", "0", None))
    e = report["observation_error"]
    assert e["computed"] is False and e["unsupported_camera_models"] == ["EQUIRECTANGULAR"]
    assert e["distribution"] is None and e["stored_vs_computed"] is None and e["not_projectable"] is None
    assert report["stored_point_error"]["distribution"]["mean"] == 0.5                  # stored values still shown
    assert report["triangulation_angle"]["distribution"]["count"] == 1                   # pose geometry only


def test_mapper_log_structure_and_version_guard() -> None:
    names = {1: "img01.jpg", 2: "img02.jpg", 3: "img03.jpg"}
    log = parse_mapper_log(MAPPER_LOG, names, None, "4.2.0")
    assert log["kept_count"] == 1 and len(log["reconstructions"]) == 4 and log["elapsed_minutes"] == 0.03
    first, second, kept, last = log["reconstructions"]
    assert first["outcome"] == second["outcome"] == last["outcome"] == "discarded: no initial pair"
    assert first["constraints"] == {"init_min_num_inliers": 100, "init_min_tri_angle": 16.0}
    assert second["constraints"] == {"init_min_num_inliers": 50, "init_min_tri_angle": 16.0}
    assert kept["constraints"] == {"init_min_num_inliers": 50, "init_min_tri_angle": 8.0}
    assert kept["initial_pair"] == {"image_ids": [1, 2], "images": ["img01.jpg", "img02.jpg"]}
    assert kept["registered_image_ids"] == [1, 2, 3] and kept["failed_registrations"] == 1
    assert kept["registrations"][0]["image"] is None and kept["registrations"][0]["success"] is False   # id 9 unnamed
    assert kept["registrations"][1]["visible_points"] == 30 and kept["registrations"][1]["observations"] == 50
    assert (kept["global_ba"], kept["retriangulation_global_ba"], kept["outcome"]) == (1, 1, "kept")
    assert kept["duration_seconds"] == pytest.approx(1.1)
    assert [w["level"] for w in log["warnings"]] == ["W"]
    other = parse_mapper_log(MAPPER_LOG, names, ["colmap", "mapper", "--Mapper.init_min_num_inliers", "60"], None)
    assert other["relaxation_constraints_known"] is False and other["reconstructions"][0]["constraints"] is None
    assert [r["constraint"] for r in other["relaxations"]] == [None, None]
    assert other["initial_constraints"]["init_min_num_inliers"] == {"value": 60, "origin": "recorded mapper argv"}


def test_inspector_section_with_several_models(tmp_path: Path) -> None:
    root = _run(tmp_path)
    shutil.copytree(root / "colmap/sparse/0", root / "colmap/sparse/2")                 # a byte copy of model 0
    detail = stage_detail(root, "sparse", {"state": "completed"})
    r = detail["reconstruction"]
    assert [s["model_id"] for s in r["models"]] == ["0", "1", "2"] and r["default_model"] == "0"
    assert r["identical_models"] == [["0", "2"]]
    assert r["overlap"] == [{"models": ["0", "2"], "shared_images": 3, "examples": ["img01.jpg", "img02.jpg", "img03.jpg"]}]
    assert r["registered_in_any_model"] == 5 and r["input_image_count"] == 6
    matches = {row["model_id"]: row["reconstructions"] for row in r["log_matches"]}
    assert matches == {"0": [3], "1": [], "2": [3]}               # reconstruction #3 is the kept one in MAPPER_LOG
    messages = [w["message"] for w in detail["warnings"]]
    assert any("byte-identical" in m for m in messages)
    assert any("records 1 kept reconstruction(s), but 3 model folder(s)" in m for m in messages)
    assert any(m.startswith("Model 1: no kept reconstruction") for m in messages)
    assert any("Mean reprojection error, per observation" in m and "stored 999.0" in m for m in messages)
    per_image = {row[0]: row for row in r["detail"]["per_image"]}
    assert per_image["img01.jpg"][-2] == "initial pair" and per_image["img03.jpg"][-2:] == [3, "30 / 50"]


def test_missing_and_partial_sparse_output(tmp_path: Path) -> None:
    root = _run(tmp_path)
    shutil.rmtree(root / "colmap/sparse")
    r = stage_detail(root, "sparse", {"state": "completed"})["reconstruction"]
    assert r["available"] is False and "not present" in r["note"] and "stored diagnostics" in r["note"]
    assert r["log"]["kept_count"] == 1                                                   # the log is still structured
    (root / "colmap/sparse/0").mkdir(parents=True)
    (root / "colmap/sparse/0/cameras.bin").write_bytes(b"")
    r = stage_detail(root, "sparse", {"state": "completed"})["reconstruction"]
    assert r["available"] is False and r["failures"][0]["model_id"] == "0"


def test_read_only_and_paths_stay_in_the_run(tmp_path: Path) -> None:
    root = _run(tmp_path)
    outside = _model_b(tmp_path / "outside/9")
    (root / "colmap/sparse/9").symlink_to(outside, target_is_directory=True)
    before = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    detail = stage_detail(root, "sparse", {"state": "completed"})
    image_detail(root, "colmap/sparse", "0", "img01.jpg", None)
    assert [s["model_id"] for s in detail["reconstruction"]["models"]] == ["0", "1"]      # symlink out of the run skipped
    assert {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()} == before
    with pytest.raises(SparseUnavailable):
        model_report(root, "../outside", "9", None)
    with pytest.raises(SparseUnavailable):
        model_report(root, "colmap/sparse", "9", None)


def test_image_detail_and_api(tmp_path: Path) -> None:
    root = _run(tmp_path)
    detail = image_detail(root, "colmap/sparse", "0", "img01.jpg", None)
    assert detail["observations"] == 3 and detail["not_projectable"] == 1
    assert detail["pose"]["centre"] == [0.0, 0.0, 0.0]
    cells = [cell for row in detail["grid"]["cells"] for cell in row]
    assert sum(cell["observations"] for cell in cells) == 3
    # (53,54) and (70,70) of a 100×100 image fall in cells (2,2) and (2,2) of the 4×4 grid; (10,10) in (0,0).
    assert detail["grid"]["cells"][2][2]["observations"] == 2 and detail["grid"]["cells"][2][2]["mean_error_px"] == pytest.approx(2.5)
    service = ReconFrameService()
    service.open_run(root)
    server = LocalApiServer(service=service).start()
    try:
        with urllib.request.urlopen(f"{server.url}/api/inspector/sparse/model?model=1", timeout=10) as response:
            model = json.loads(response.read())
        assert model["counts"]["registered_images"] == 2 and model["log_match"]["reconstructions"] == []
        with urllib.request.urlopen(f"{server.url}/api/inspector/sparse/image?model=0&image=img03.jpg", timeout=10) as response:
            image = json.loads(response.read())
        assert image["registration"][0]["visible_points"] == 30
        for query in ("model?model=7", "image?model=0&image=nope.jpg", "model?model=..%2F..%2Fetc"):
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(f"{server.url}/api/inspector/sparse/{query}", timeout=10)
            assert error.value.code == 400
    finally:
        server.close()
    script = (WEB_ROOT / "inspector.js").read_text(encoding="utf-8")
    assert "/api/inspector/sparse/model?" in script and "/api/inspector/sparse/image?" in script
    assert "method: 'POST'" not in script and "method:'POST'" not in script
