from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import reconframe.metric as metric_module
from reconframe.errors import WorkspaceError
from reconframe.metric import (
    SETTINGS, TRANSFORM_MARKER, apply_similarity, enu_rotation, estimate_gps_calibration, geodetic_to_ecef,
    geodetic_to_enu, run_metric_calibration, umeyama, validate_controls, write_metric_cloud,
)
from reconframe.ply import validate_ply
from reconframe.presets import PRESETS
from test_fusion import _write_ply

# Deliberately synthetic datum in the Gulf of Guinea; it is not derived from a validation site.
LAT0, LON0, H0 = 0.0, 0.0, 100.0


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


# a known COLMAP -> ENU similarity: scale 8.3 (arbitrary units), tilted rotation, offset
TRUE_S, TRUE_R, TRUE_T = 8.3, _rotation(np.array([0.3, -0.5, 0.8]), 2.1), np.array([4.0, -7.0, 21.0])


def enu_to_geodetic(enu: np.ndarray) -> np.ndarray:
    """Inverse of geodetic_to_enu by Newton iterations (test helper only)."""
    o = geodetic_to_ecef(np.array([LAT0]), np.array([LON0]), np.array([H0]))[0]
    ecef = enu @ enu_rotation(LAT0, LON0) + o
    lon = np.degrees(np.arctan2(ecef[:, 1], ecef[:, 0]))
    p = np.hypot(ecef[:, 0], ecef[:, 1])
    lat = np.degrees(np.arctan2(ecef[:, 2], p))
    h = np.zeros(len(enu))
    for _ in range(10):
        n = 6378137.0 / np.sqrt(1 - 0.00669437999014 * np.sin(np.radians(lat)) ** 2)
        h = p / np.cos(np.radians(lat)) - n
        lat = np.degrees(np.arctan2(ecef[:, 2], p * (1 - 0.00669437999014 * n / (n + h))))
    return np.column_stack([lat, lon, h])


def _flight(nx: int = 8, ny: int = 6, spacing: float = 9.0, noise: float = 0.05, seed: int = 1):
    """Lawn-mower camera layout in ENU metres, its COLMAP-frame centres and noisy photo GPS."""
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(nx) * spacing, np.arange(ny) * spacing)
    enu = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 30.0)]) - [nx * spacing / 2, ny * spacing / 2, 0]
    colmap = ((enu - TRUE_T) @ TRUE_R) / TRUE_S
    gps = enu_to_geodetic(enu + rng.normal(0, noise, enu.shape))
    names = [f"IMG_{i:03d}.JPG" for i in range(len(enu))]
    return names, colmap, gps, enu


def test_enu_is_exact_metric_and_handles_large_coordinates() -> None:
    names, colmap, gps, enu = _flight(noise=0.0)
    back = geodetic_to_enu(gps[:, 0], gps[:, 1], gps[:, 2], (LAT0, LON0, H0))
    assert np.abs(back - enu).max() < 1e-4                    # sub-millimetre round trip at ~6.4e6 m ECEF magnitude
    d_ecef = np.linalg.norm(geodetic_to_ecef(gps[:1, 0], gps[:1, 1], gps[:1, 2]) - geodetic_to_ecef(gps[-1:, 0], gps[-1:, 1], gps[-1:, 2]))
    assert abs(np.linalg.norm(back[0] - back[-1]) - d_ecef) < 1e-6   # ENU is a rigid frame: no projection scale factor


def test_known_similarity_is_recovered_with_independent_holdout() -> None:
    names, colmap, gps, enu = _flight()
    result = estimate_gps_calibration(names, colmap, gps)
    assert result["status"] == "metric_estimated", result["reasons"]
    s = result["transform"]["scale"]
    assert abs(s / TRUE_S - 1) < 0.002
    lo, hi = result["checks"]["scale_bootstrap95"]
    assert lo <= TRUE_S <= hi or abs(s / TRUE_S - 1) < 0.001
    assert result["checks"]["leave_one_camera_out_error_m"]["median"] < 0.15
    # independent object points (not used in the fit) keep their true metric distances
    rng = np.random.default_rng(7)
    obj_enu = rng.uniform(-20, 20, (50, 3))
    obj_colmap = ((obj_enu - TRUE_T) @ TRUE_R) / TRUE_S
    moved = apply_similarity(obj_colmap, s, np.asarray(result["transform"]["rotation"]), np.asarray(result["transform"]["translation"]))
    true_d = np.linalg.norm(obj_enu[:25] - obj_enu[25:], axis=1)
    got_d = np.linalg.norm(moved[:25] - moved[25:], axis=1)
    assert np.abs(got_d / true_d - 1).max() < 0.003


def test_status_is_unscaled_without_enough_or_observable_gps() -> None:
    names, colmap, gps, _ = _flight()
    few = estimate_gps_calibration(names[:3], colmap[:3], gps[:3])
    assert few["status"] == "unscaled" and "transform" not in few
    line_names, line_colmap, line_gps, _ = _flight(nx=12, ny=1)
    assert estimate_gps_calibration(line_names, line_colmap, line_gps)["status"] == "unscaled"
    tiny_names, tiny_colmap, tiny_gps, _ = _flight(spacing=0.5)
    tiny = estimate_gps_calibration(tiny_names, tiny_colmap, tiny_gps)
    assert tiny["status"] == "unscaled" and any("extent" in r for r in tiny["reasons"])


def test_bad_gps_is_rejected_or_isolated() -> None:
    names, colmap, gps, enu = _flight()
    noisy = gps.copy()
    bad = np.arange(0, len(gps), 8)                        # 6 of 48 cameras with 15-40 m GPS blunders
    noisy[bad] = enu_to_geodetic(enu[bad] + np.random.default_rng(3).uniform(15, 40, (len(bad), 3)))
    result = estimate_gps_calibration(names, colmap, noisy)
    assert result["status"] == "metric_estimated"
    assert set(result["checks"]["outlier_images"]) == {names[i] for i in bad}
    assert abs(result["transform"]["scale"] / TRUE_S - 1) < 0.003
    very_noisy = estimate_gps_calibration(names, colmap, enu_to_geodetic(enu + np.random.default_rng(4).normal(0, 6.0, enu.shape)))
    assert very_noisy["status"] == "unscaled"              # metre-level GPS noise: scale not trustworthy at 1 %


def test_control_distances_validate_or_conflict_independently() -> None:
    names, colmap, gps, _ = _flight()
    calibration = estimate_gps_calibration(names, colmap, gps)
    a = np.array([0.1, 0.2, 0.3]); b = np.array([1.3, -0.4, 0.9])
    true_len = TRUE_S * float(np.linalg.norm(a - b))
    ok = validate_controls(calibration, {"frame": "reconstruction", "distances": [{"id": "d1", "source": "tape measure (test)", "a": a.tolist(), "b": b.tolist(), "length_m": true_len}]})
    assert ok["status"] == "metric_validated"
    assert ok["controls"][0]["source"] == "tape measure (test)" and "cannot verify" in ok["scope"]
    wrong = validate_controls(calibration, {"frame": "reconstruction", "distances": [{"id": "d1", "source": "tape measure (test)", "a": a.tolist(), "b": b.tolist(), "length_m": true_len * 1.09}]})
    assert wrong["status"] == "metric_conflict"            # the historical 9 % scale error would be caught
    with pytest.raises(WorkspaceError):
        validate_controls(calibration, {"frame": "metric", "distances": []})


def test_metric_cloud_is_one_similarity_and_cannot_be_applied_twice(tmp_path: Path) -> None:
    source = tmp_path / "cloud.ply"
    points = [(0.1 * i, -0.05 * i, 0.02 * i * i) for i in range(30)]
    _write_ply(source, points, rgb=True, normals=True)
    s, r, t = 8.443, TRUE_R, np.array([660953.12, 5623273.96, 73.13])   # even UTM-sized offsets stay exact (float64)
    transform = {"scale": s, "rotation": r.tolist(), "translation": t.tolist()}
    target = tmp_path / "metric.ply"
    info = write_metric_cloud(source, target, transform, validate_ply(source)["sha256"])
    data = target.read_bytes()
    body = data[data.index(b"end_header\n") + 11:]
    rec = np.frombuffer(body, dtype=[("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                                     ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    expected = apply_similarity(np.asarray(points, np.float32).astype(float), s, r, t)   # source PLY stores float32
    assert np.abs(np.column_stack([rec["x"], rec["y"], rec["z"]]) - expected).max() < 1e-6
    assert info["point_count"] == len(points)
    d_src = np.linalg.norm(np.diff(np.asarray(points), axis=0), axis=1)
    d_out = np.linalg.norm(np.diff(expected, axis=0), axis=1)
    assert np.allclose(d_out / d_src, s)                  # proportions preserved, single scale
    with pytest.raises(WorkspaceError):
        write_metric_cloud(target, tmp_path / "twice.ply", transform, "x")
    assert TRANSFORM_MARKER.encode() in data[:400]


def _stage_run(root: Path, *, with_gps: bool, preset: str = "Balanced") -> Path:
    from reconframe.config import reconstruction_config_dict, ReconstructionConfig
    for d in ("outputs", "diagnostics", "state", "input/audit", "config", "colmap"):
        (root / d).mkdir(parents=True, exist_ok=True)
    names, colmap, gps, _ = _flight()
    cloud_pts = [tuple(p) for p in (((np.random.default_rng(5).uniform(-15, 15, (40, 3)) - TRUE_T) @ TRUE_R) / TRUE_S)]
    _write_ply(root / "outputs/cloud.ply", cloud_pts, rgb=True, normals=True)
    (root / "diagnostics/dense.json").write_text(json.dumps({"schema_version": 1, **validate_ply(root / "outputs/cloud.ply")}))
    poses = [{"image_name": n, "camera_center": c.tolist()} for n, c in zip(names, colmap)]
    (root / "diagnostics/camera_poses.json").write_text(json.dumps({"schema_version": 1, "selected_model": "0", "models": {"0": poses}}))
    (root / "diagnostics/sparse.json").write_text(json.dumps({"selected_model": "0", "models": [{"model_id": "0"}]}))
    images = [{"relative_path": n, "exif": ({"gps_latitude": g[0], "gps_longitude": g[1], "gps_altitude_m": g[2]} if with_gps else {})}
              for n, g in zip(names, gps)]
    (root / "input/audit/audit.json").write_text(json.dumps({"images": images}))
    (root / "input/manifest.json").write_text(json.dumps({"images": [{"relative_path": n} for n in names]}))
    configuration = PRESETS[preset].configuration or reconstruction_config_dict(ReconstructionConfig())
    (root / "config/requested.json").write_text(json.dumps(configuration))
    (root / "config/resolved.json").write_text(json.dumps(configuration))
    stages = {"stereo_fusion": {"status": "completed"}}
    (root / "state/stages.json").write_text(json.dumps({"schema_version": 1, "stages": stages}))
    (root / "run.json").write_text(json.dumps({"artifacts": {
        "requested_config": "config/requested.json", "resolved_config": "config/resolved.json", "input_manifest": "input/manifest.json",
        "stage_state": "state/stages.json", "database": "colmap/database.db", "audit": "input/audit/audit.json",
        "point_cloud": "outputs/cloud.ply", "dense_diagnostics": "diagnostics/dense.json"}}))
    return root


@pytest.mark.parametrize("preset", ["Fast", "Balanced", "High"])
def test_stage_is_identical_for_every_preset(tmp_path: Path, preset: str) -> None:
    run = _stage_run(tmp_path / preset, with_gps=True, preset=preset)
    record = run_metric_calibration(run_directory=run)
    assert record["status"] == "metric_estimated"
    assert record["identity"]["settings"] == SETTINGS
    assert abs(record["transform"]["scale"] / TRUE_S - 1) < 0.002
    canonical = validate_ply(run / "outputs/cloud.ply")
    assert canonical["sha256"] == record["source_cloud"]["sha256"]          # canonical cloud untouched
    assert (run / record["metric_cloud"]["path"]).is_file()
    again = run_metric_calibration(run_directory=run)                       # resume: no recomputation, no double transform
    assert again["metric_cloud"]["sha256"] == record["metric_cloud"]["sha256"]


def test_stage_without_gps_stays_unscaled_and_writes_no_metric_cloud(tmp_path: Path) -> None:
    run = _stage_run(tmp_path / "nogps", with_gps=False)
    record = run_metric_calibration(run_directory=run)
    assert record["status"] == "unscaled" and record["metric_cloud"] is None
    assert not (run / "outputs/cloud_metric_enu.ply").exists()
    from reconframe.result import metric_summary
    summary = metric_summary(run, {}, validate_ply(run / "outputs/cloud.ply")["sha256"])
    assert summary["status"] == "unscaled" and summary["metric_cloud_path"] is None


# ---------------------------------------------------------------- metric acceptance regressions

def _flip_last_byte(path: Path) -> None:
    data = bytearray(path.read_bytes()); data[-1] ^= 0x01; path.write_bytes(bytes(data))


def test_standalone_rerun_refuses_modified_canonical_cloud(tmp_path: Path) -> None:
    run = _stage_run(tmp_path / "r", with_gps=True)
    run_metric_calibration(run_directory=run)
    _flip_last_byte(run / "outputs/cloud.ply")
    with pytest.raises(WorkspaceError, match="Canonical cloud differs"):
        run_metric_calibration(run_directory=run)


def test_deleted_metric_cloud_is_regenerated_identically(tmp_path: Path) -> None:
    run = _stage_run(tmp_path / "r", with_gps=True)
    record = run_metric_calibration(run_directory=run)
    metric = run / record["metric_cloud"]["path"]
    metric.unlink()
    again = run_metric_calibration(run_directory=run)
    assert metric.is_file() and validate_ply(metric)["sha256"] == record["metric_cloud"]["sha256"] == again["metric_cloud"]["sha256"]
    stages = json.loads((run / "state/stages.json").read_text())["stages"]["metric_calibration"]
    assert stages["status"] == "completed" and "recovered_metric_cloud_at" in stages["details"]
    assert not list(run.glob("outputs/*.tmp"))


def test_modified_metric_cloud_is_never_overwritten(tmp_path: Path) -> None:
    run = _stage_run(tmp_path / "r", with_gps=True)
    record = run_metric_calibration(run_directory=run)
    metric = run / record["metric_cloud"]["path"]
    _flip_last_byte(metric)
    tampered = metric.read_bytes()
    with pytest.raises(WorkspaceError, match="left untouched"):
        run_metric_calibration(run_directory=run)
    assert metric.read_bytes() == tampered
    # also when the inputs change and a recomputation would otherwise replace it
    (run / "metric").mkdir(exist_ok=True)
    (run / "metric/control_distances.json").write_text(json.dumps({"schema_version": 1, "frame": "reconstruction", "distances": []}))
    with pytest.raises(WorkspaceError, match="left untouched"):
        run_metric_calibration(run_directory=run)
    assert metric.read_bytes() == tampered


@pytest.mark.parametrize("boundary", ["before rename", "after rename", "after stage completion"])
def test_interrupted_metric_promotion_recovers_without_regenerating(tmp_path, monkeypatch, boundary) -> None:
    run = _stage_run(tmp_path / "run", with_gps=True)
    canonical = run / "outputs/cloud.ply"
    frozen = {path: path.read_bytes() for path in (canonical, run / "config/requested.json", run / "input/audit/audit.json")}
    output = run / "outputs/cloud_metric_enu.ply"
    promotion = run / "state/metric-promotion.json"
    diagnostics = run / "diagnostics/metric_calibration.json"
    staged = output.with_name(f".{output.name}.attempt-01")
    write_json = metric_module.write_json

    def interrupt_publish(*_args):
        assert json.loads(promotion.read_text())["status"] == "ready"
        assert staged.is_file() and not output.exists()
        raise RuntimeError("injected interruption")

    def interrupt_write(path, value):
        if ((path == diagnostics and boundary == "after rename")
                or (path == promotion and value["status"] == "complete" and boundary == "after stage completion")):
            assert output.is_file() and not staged.exists()
            raise RuntimeError("injected interruption")
        write_json(path, value)

    with monkeypatch.context() as patch:
        if boundary == "before rename":
            patch.setattr(metric_module, "_publish_metric_cloud", interrupt_publish)
        else:
            patch.setattr(metric_module, "write_json", interrupt_write)
        with pytest.raises(RuntimeError, match="injected interruption"):
            run_metric_calibration(run_directory=run)
    journal = json.loads(promotion.read_text())
    assert journal["status"] == "ready" and journal["attempt"] == 1
    assert journal["diagnostics"]["identity"]["source_cloud_sha256"] == validate_ply(canonical)["sha256"]
    monkeypatch.setattr(metric_module, "write_metric_cloud", lambda *_args: pytest.fail("resume must reuse the validated output"))
    record = run_metric_calibration(run_directory=run, resume=True)
    assert record == journal["diagnostics"]
    assert record["metric_cloud"]["sha256"] == validate_ply(output)["sha256"]
    assert not staged.exists() and json.loads(promotion.read_text())["status"] == "complete"
    state = json.loads((run / "state/stages.json").read_text())["stages"]["metric_calibration"]
    assert state["status"] == "completed" and state["attempt"] == 1
    assert run_metric_calibration(run_directory=run, resume=True) == record
    assert all(path.read_bytes() == original for path, original in frozen.items())


@pytest.mark.parametrize("problem", ["modified", "incomplete", "identity changed", "unrecorded"])
def test_metric_resume_refuses_ambiguous_published_cloud(tmp_path, monkeypatch, problem) -> None:
    run = _stage_run(tmp_path / "run", with_gps=True)
    canonical = run / "outputs/cloud.ply"
    before = canonical.read_bytes()
    output = run / "outputs/cloud_metric_enu.ply"
    promotion = run / "state/metric-promotion.json"
    write_json = metric_module.write_json

    def interrupt(path, value):
        if path.name == "metric_calibration.json":
            raise RuntimeError("injected interruption")
        write_json(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(metric_module, "write_json", interrupt)
        with pytest.raises(RuntimeError, match="injected interruption"):
            run_metric_calibration(run_directory=run)
    if problem == "modified":
        _flip_last_byte(output)
    elif problem == "incomplete":
        output.write_bytes(output.read_bytes()[:-16])
    elif problem == "identity changed":
        audit = run / "input/audit/audit.json"
        audit.write_bytes(audit.read_bytes() + b"\n")
    else:
        promotion.unlink()
    preserved = output.read_bytes()
    with pytest.raises(WorkspaceError, match="left untouched|dependencies"):
        run_metric_calibration(run_directory=run, resume=True)
    assert output.read_bytes() == preserved and canonical.read_bytes() == before
    assert not (run / "diagnostics/metric_calibration.json").exists()


def test_missing_altitude_is_excluded_not_replaced_by_zero() -> None:
    from reconframe.metric import gps_for_model
    names, colmap, gps, _ = _flight()
    images = [{"relative_path": n, "exif": {"gps_latitude": g[0], "gps_longitude": g[1], "gps_altitude_m": (None if i % 4 == 0 else g[2])}}
              for i, (n, g) in enumerate(zip(names, gps))]
    poses = [{"image_name": n, "camera_center": c.tolist()} for n, c in zip(names, colmap)]
    used, centres, used_gps, info = gps_for_model({"images": images}, poses)
    assert info["registered_images_without_gps_altitude"] == 12 and len(used) == 36
    assert not np.any(used_gps[:, 2] == 0.0)
    assert any("no altitude" in w for w in info["warnings"])
    result = estimate_gps_calibration(used, centres, used_gps)
    assert result["status"] == "metric_estimated" and abs(result["transform"]["scale"] / TRUE_S - 1) < 0.003
    no_alt = [{"relative_path": n, "exif": {"gps_latitude": g[0], "gps_longitude": g[1]}} for n, g in zip(names, gps)]
    used, centres, used_gps, info = gps_for_model({"images": no_alt}, poses)
    result = estimate_gps_calibration(used, centres, used_gps)
    assert result["status"] == "unscaled" and "complete GPS" in result["reasons"][0]


def test_partial_gps_coverage_is_reported(tmp_path: Path) -> None:
    run = _stage_run(tmp_path / "r", with_gps=True)
    audit_path = run / "input/audit/audit.json"
    audit = json.loads(audit_path.read_text())
    for image in audit["images"][::3]:
        image["exif"] = {}
    audit_path.write_text(json.dumps(audit))
    record = run_metric_calibration(run_directory=run)
    assert record["status"] == "metric_estimated"
    assert record["checks"]["registered_images_without_gps_position"] == 16
    assert any("complete GPS" in w for w in record["warnings"])


def test_controls_require_declared_source_and_record_scope(tmp_path: Path) -> None:
    run = _stage_run(tmp_path / "r", with_gps=True)
    (run / "metric").mkdir(exist_ok=True)
    a, b = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]
    (run / "metric/control_distances.json").write_text(json.dumps(
        {"schema_version": 1, "frame": "reconstruction", "distances": [{"id": "x", "a": a, "b": b, "length_m": TRUE_S}]}))
    with pytest.raises(WorkspaceError, match="declared 'source'"):
        run_metric_calibration(run_directory=run)
    (run / "metric/control_distances.json").write_text(json.dumps(
        {"schema_version": 1, "frame": "reconstruction", "distances": [{"id": "x", "source": "steel tape, owner survey", "a": a, "b": b, "length_m": TRUE_S}]}))
    record = run_metric_calibration(run_directory=run)
    assert record["status"] == "metric_validated"
    assert record["control_validation"]["controls"][0]["source"] == "steel tape, owner survey"
    assert "cannot verify" in record["control_validation"]["scope"]
    assert record["guarantees"]["local_geometry"].startswith("not validated")


def test_photos_only_run_needs_no_external_data(tmp_path: Path) -> None:
    run = _stage_run(tmp_path / "r", with_gps=True)
    assert not (run / "metric").exists()          # no controls, LiDAR, GCP or reference cloud supplied
    record = run_metric_calibration(run_directory=run)
    assert record["status"] == "metric_estimated" and record["control_validation"] is None
