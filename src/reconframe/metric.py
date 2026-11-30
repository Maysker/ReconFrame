"""Metric calibration of a completed reconstruction from photo GPS positions.

COLMAP reconstructions have an arbitrary scale, orientation and origin. This stage estimates ONE global similarity
transform from the selected sparse model's camera centres to the photo GPS positions (converted to a local
East-North-Up frame in metres) and, when the estimate is well constrained, writes a separate metric copy of the
fused cloud. The canonical ``outputs/cloud.ply`` is never modified, and the metric copy is always derived from it, so
the transform cannot be applied twice.

Statuses (``diagnostics/metric_calibration.json``):
  unscaled          no usable metric constraint; coordinates remain in COLMAP units
  metric_estimated  GPS similarity passed internal checks; NOT independently validated
  metric_validated  additionally, independent control distances (not used by the fit) agree within tolerance
  metric_conflict   control distances contradict the GPS estimate; do not use as metric

What is and is not guaranteed is recorded in the diagnostics: scale and orientation come from consumer GPS, absolute
position and height are only as good as the photo GPS (EXIF altitude datum is unknown), and surface quality is not
assessed here. Never derive scale by shape-fitting to another cloud with different extents, and never "validate"
scale with correspondences produced by the same fit.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from .errors import WorkspaceError
from .execution import check_cancelled
from .fusion import _ply_keys
from .ply import validate_ply
from .sparse import _load_run
from .util.hashing import sha256_file
from .util.json_io import write_json

METRIC_SCHEMA_VERSION = 1
METRIC_METHOD = "photo-gps-camera-centre-similarity"
METRIC_METHOD_VERSION = 2
TRANSFORM_MARKER = "reconframe_metric_transform"
STATUSES = ("unscaled", "metric_estimated", "metric_validated", "metric_conflict")
METRIC_STATUSES = ("metric_estimated", "metric_validated")

# Settings are identical for every preset: the metric stage depends only on camera poses and photo metadata.
SETTINGS: dict[str, Any] = {
    "min_cameras": 5,
    "min_horizontal_extent_m": 10.0,
    "min_planarity_ratio": 0.05,          # 2nd/1st singular value of horizontal camera spread (collinear flights fail)
    "outlier_k": 3.5,                     # robust rejection at k * 1.4826 * MAD of residual norms ...
    "outlier_floor_m": 0.5,               # ... but never tighter than this
    "max_outlier_fraction": 0.3,
    "bootstrap_resamples": 1000,
    "seed": 0,
    "max_scale_ci_half_width_rel": 0.01,  # 95 % bootstrap half-width of the scale, relative
    "max_split_scale_difference_rel": 0.02,  # two spatially disjoint camera halves must agree
    "control_tolerance_rel": 0.01,
    "control_tolerance_abs_m": 0.02,
}

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def _now() -> str:
    return datetime.now(UTC).isoformat()


# ---------------------------------------------------------------- geodesy

def geodetic_to_ecef(lat_deg: np.ndarray, lon_deg: np.ndarray, h: np.ndarray) -> np.ndarray:
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
    return np.column_stack([(n + h) * np.cos(lat) * np.cos(lon), (n + h) * np.cos(lat) * np.sin(lon),
                            (n * (1.0 - WGS84_E2) + h) * np.sin(lat)])


def enu_rotation(lat0_deg: float, lon0_deg: float) -> np.ndarray:
    lat, lon = math.radians(lat0_deg), math.radians(lon0_deg)
    return np.array([[-math.sin(lon), math.cos(lon), 0.0],
                     [-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)],
                     [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)]])


def geodetic_to_enu(lat: np.ndarray, lon: np.ndarray, h: np.ndarray, origin: tuple[float, float, float]) -> np.ndarray:
    """Exact WGS84 geodetic -> local East-North-Up metres (no map-projection scale factor)."""
    o = geodetic_to_ecef(np.array([origin[0]]), np.array([origin[1]]), np.array([origin[2]]))[0]
    return (geodetic_to_ecef(lat, lon, h) - o) @ enu_rotation(origin[0], origin[1]).T


# ---------------------------------------------------------------- similarity estimation

def umeyama(source: np.ndarray, target: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares similarity target ~= s R source + t (proper rotation)."""
    if len(source) < 3:
        raise ValueError("At least three correspondences are required")
    w = np.ones(len(source)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    ms, mt = w @ source, w @ target
    xs, xt = source - ms, target - mt
    cov = (xt * w[:, None]).T @ xs
    u, sv, vt = np.linalg.svd(cov)
    d = np.ones(3)
    if np.linalg.det(u @ vt) < 0:
        d[-1] = -1.0
    rotation = u @ np.diag(d) @ vt
    variance = float(w @ np.sum(xs * xs, axis=1))
    if variance <= 0:
        raise ValueError("Degenerate source configuration")
    scale = float(np.sum(sv * d) / variance)
    return scale, rotation, mt - scale * rotation @ ms


def apply_similarity(points: np.ndarray, scale: float, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    return scale * points @ rotation.T + translation


def robust_similarity(source: np.ndarray, target: np.ndarray, settings: dict[str, Any] = SETTINGS) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Similarity with iterative rejection of correspondences whose residual exceeds a robust gate."""
    inlier = np.ones(len(source), bool)
    for _ in range(10):
        s, r, t = umeyama(source[inlier], target[inlier])
        res = np.linalg.norm(apply_similarity(source, s, r, t) - target, axis=1)
        med = np.median(res[inlier])
        gate = max(settings["outlier_k"] * 1.4826 * float(np.median(np.abs(res[inlier] - med))) + med, settings["outlier_floor_m"])
        new = res <= gate
        if new.sum() < 3 or np.array_equal(new, inlier):
            break
        inlier = new
    s, r, t = umeyama(source[inlier], target[inlier])
    return s, r, t, inlier


def estimate_gps_calibration(names: list[str], centres: np.ndarray, gps: np.ndarray,
                             settings: dict[str, Any] = SETTINGS) -> dict[str, Any]:
    """centres: COLMAP camera centres (N, 3); gps: (N, 3) latitude, longitude, altitude for the same images."""
    reasons: list[str] = []
    checks: dict[str, Any] = {"cameras_with_gps": int(len(names))}
    if len(names) < settings["min_cameras"]:
        return {"status": "unscaled", "reasons": [f"{len(names)} registered images with complete GPS (latitude, longitude, altitude) < {settings['min_cameras']}"], "checks": checks}
    origin = (float(np.mean(gps[:, 0])), float(np.mean(gps[:, 1])), float(np.median(gps[:, 2])))
    enu = geodetic_to_enu(gps[:, 0], gps[:, 1], gps[:, 2], origin)
    horizontal = enu[:, :2] - enu[:, :2].mean(0)
    sv = np.linalg.svd(horizontal, compute_uv=False)
    extent = float(np.ptp(horizontal @ np.linalg.svd(horizontal, full_matrices=False)[2].T, axis=0).max())
    planarity = float(sv[1] / sv[0]) if sv[0] > 0 else 0.0
    centre_spread = float(np.linalg.norm(centres - centres.mean(0), axis=1).max())
    checks.update(horizontal_extent_m=round(extent, 3), horizontal_planarity_ratio=round(planarity, 4),
                  gps_altitude_range_m=round(float(np.ptp(gps[:, 2])), 3))
    if extent < settings["min_horizontal_extent_m"]:
        reasons.append(f"horizontal GPS extent {extent:.1f} m < {settings['min_horizontal_extent_m']} m (scale not observable)")
    if planarity < settings["min_planarity_ratio"]:
        reasons.append(f"camera positions are nearly collinear (ratio {planarity:.3f}); rotation is not observable")
    if centre_spread <= 0:
        reasons.append("camera centres are coincident")
    if reasons:
        return {"status": "unscaled", "reasons": reasons, "checks": checks}
    s, r, t, inlier = robust_similarity(centres, enu, settings)
    res = apply_similarity(centres, s, r, t) - enu
    outlier_fraction = float(1.0 - inlier.mean())
    rng = np.random.default_rng(settings["seed"])
    idx = np.flatnonzero(inlier)
    boot = []
    for _ in range(settings["bootstrap_resamples"]):
        k = rng.choice(idx, len(idx))
        if len(np.unique(k)) >= 3:
            try:
                boot.append(umeyama(centres[k], enu[k])[0])
            except ValueError:
                continue
    ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    ci_half_rel = 0.5 * (ci[1] - ci[0]) / s
    # split-half check: two spatially disjoint halves along the main horizontal axis, fitted independently
    axis = np.linalg.svd(horizontal[inlier], full_matrices=False)[2][0]
    coord = horizontal[inlier] @ axis
    lo_half, hi_half = idx[coord <= np.median(coord)], idx[coord > np.median(coord)]
    split = []
    for half in (lo_half, hi_half):
        try:
            split.append(umeyama(centres[half], enu[half])[0] if len(half) >= 3 else float("nan"))
        except ValueError:
            split.append(float("nan"))
    split_diff = abs(split[0] - split[1]) / s if all(np.isfinite(split)) else float("inf")
    # leave-one-camera-out prediction error (each camera predicted by a fit that excludes it)
    loo = []
    for i in idx:
        k = idx[idx != i]
        s_, r_, t_ = umeyama(centres[k], enu[k])
        loo.append(np.linalg.norm(apply_similarity(centres[i:i + 1], s_, r_, t_)[0] - enu[i]))
    checks.update(
        inlier_cameras=int(inlier.sum()), outlier_fraction=round(outlier_fraction, 3),
        outlier_images=[names[i] for i in np.flatnonzero(~inlier)],
        residual_rms_m={"east": round(float(np.sqrt(np.mean(res[inlier, 0] ** 2))), 4), "north": round(float(np.sqrt(np.mean(res[inlier, 1] ** 2))), 4),
                        "up": round(float(np.sqrt(np.mean(res[inlier, 2] ** 2))), 4)},
        leave_one_camera_out_error_m={"median": round(float(np.median(loo)), 4), "p95": round(float(np.percentile(loo, 95)), 4)},
        scale_bootstrap95=[round(v, 6) for v in ci], scale_ci_half_width_rel=round(float(ci_half_rel), 5),
        split_half_scales=[round(float(v), 6) for v in split], split_half_difference_rel=round(float(split_diff), 5),
    )
    if outlier_fraction > settings["max_outlier_fraction"]:
        reasons.append(f"outlier fraction {outlier_fraction:.2f} > {settings['max_outlier_fraction']}")
    if ci_half_rel > settings["max_scale_ci_half_width_rel"]:
        reasons.append(f"scale 95% half-width {100 * ci_half_rel:.2f}% > {100 * settings['max_scale_ci_half_width_rel']:.1f}%")
    if split_diff > settings["max_split_scale_difference_rel"]:
        reasons.append(f"spatially disjoint camera halves disagree on scale by {100 * split_diff:.2f}%")
    result = {
        "status": "unscaled" if reasons else "metric_estimated", "reasons": reasons, "checks": checks,
        "transform": {"scale": s, "rotation": r.tolist(), "translation": t.tolist(),
                      "convention": "x_enu = scale * rotation @ x_colmap + translation",
                      "target_frame": {"type": "local_east_north_up", "units": "metre", "ellipsoid": "WGS84",
                                       "origin_latitude_deg": origin[0], "origin_longitude_deg": origin[1], "origin_height_m": origin[2],
                                       "height_reference": "photo EXIF GPS altitude, datum unknown (relative/ellipsoidal/orthometric); absolute heights are not guaranteed"}},
    }
    return result


CONTROL_SCOPE = ("numerical agreement of the GPS-derived global scale with the declared external reference lengths; "
                 "ReconFrame cannot verify the provenance, accuracy or independence of those references, and one global "
                 "scale check does not validate local geometric accuracy")


def validate_controls(calibration: dict[str, Any], controls: dict[str, Any], settings: dict[str, Any] = SETTINGS) -> dict[str, Any]:
    """Compare the GPS scale with externally measured distances between points picked in the UNSCALED reconstruction.

    Every distance must declare its ``source`` (who/what measured the length, e.g. "tape measure 2026-05-02",
    "cadastral plan", "survey GCP pair"). Lengths derived from this reconstruction, from its metric copy or from the GPS
    used by the fit are not independent and must not be supplied. The declaration is recorded, not verified."""
    if controls.get("frame") != "reconstruction":
        raise WorkspaceError("Control distances must use frame 'reconstruction' (points picked in outputs/cloud.ply)")
    s = calibration["transform"]["scale"]
    rows = []
    for index, item in enumerate(controls.get("distances", [])):
        source = item.get("source")
        if not isinstance(source, str) or not source.strip():
            raise WorkspaceError(f"Control distance #{index} ({item.get('id')!r}) has no declared 'source'; "
                                 "every control length must state its independent origin")
        a, b, length = np.asarray(item["a"], float), np.asarray(item["b"], float), float(item["length_m"])
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and length > 0):
            raise WorkspaceError(f"Control distance #{index} ({item.get('id')!r}) has invalid points or length")
        sigma = float(item.get("sigma_m", 0.0))
        predicted = s * float(np.linalg.norm(a - b))
        tolerance = max(settings["control_tolerance_abs_m"], settings["control_tolerance_rel"] * length, 3.0 * sigma)
        rows.append({"id": item.get("id"), "source": source.strip(), "measured_m": length, "sigma_m": sigma, "predicted_m": round(predicted, 4),
                     "error_m": round(predicted - length, 4), "error_rel": round((predicted - length) / length, 5),
                     "tolerance_m": round(tolerance, 4), "passed": bool(abs(predicted - length) <= tolerance)})
    if not rows:
        return {"status": calibration["status"], "controls": [], "scope": CONTROL_SCOPE}
    ok = all(r["passed"] for r in rows)
    return {"status": "metric_validated" if ok else "metric_conflict", "controls": rows, "scope": CONTROL_SCOPE}


# ---------------------------------------------------------------- inputs

def gps_for_model(audit: dict[str, Any] | None, poses: list[dict[str, Any]]) -> tuple[list[str], np.ndarray, np.ndarray, dict[str, Any]]:
    """Registered images with a COMPLETE photo GPS record (latitude, longitude and altitude).

    A missing altitude is never replaced by a number: such images are left out of the fit (an invented height would
    tilt the similarity). Excluded images are counted so that partial coverage is visible in the diagnostics."""
    exif = {}
    if audit is not None:
        exif = {image["relative_path"]: image.get("exif") or {} for image in audit.get("images", [])}
    names, centres, gps = [], [], []
    no_position, no_altitude = [], []
    for pose in poses:
        e = exif.get(pose["image_name"], {})
        if e.get("gps_latitude") is None or e.get("gps_longitude") is None:
            no_position.append(pose["image_name"])
            continue
        if e.get("gps_altitude_m") is None:
            no_altitude.append(pose["image_name"])
            continue
        names.append(pose["image_name"])
        centres.append(pose["camera_center"])
        gps.append([e["gps_latitude"], e["gps_longitude"], e["gps_altitude_m"]])
    usable = len(names)
    info = {"registered_images": len(poses), "registered_images_without_gps_position": len(no_position),
            "registered_images_without_gps_altitude": len(no_altitude),
            "registered_images_with_complete_gps": usable,
            "complete_gps_fraction": round(usable / len(poses), 4) if poses else 0.0,
            "excluded_for_missing_altitude": sorted(no_altitude)[:50]}
    warnings = []
    if no_altitude:
        warnings.append(f"{len(no_altitude)} registered images have GPS position but no altitude; they are excluded from the fit")
    if poses and usable < len(poses) and usable >= 1:
        warnings.append(f"only {usable} of {len(poses)} registered images have complete GPS; the similarity is estimated from that subset")
    info["warnings"] = warnings
    return names, np.asarray(centres, float).reshape(-1, 3), np.asarray(gps, float).reshape(-1, 3), info


def write_metric_cloud(source: Path, target: Path, transform: dict[str, Any], source_sha256: str,
                       expected_sha256: str | None = None) -> dict[str, Any]:
    """Stream the canonical cloud through the similarity; double coordinates, rotated normals, colours preserved.

    The output is written to a temporary sibling, validated (and, when ``expected_sha256`` is given, compared with
    the recorded checksum) and only then atomically renamed onto ``target``. Output is deterministic for the same
    source and transform, which is what makes recovery of a deleted metric cloud verifiable."""
    with source.open("rb") as stream:
        header = stream.read(4096).decode("ascii", "replace")
    if TRANSFORM_MARKER in header:
        raise WorkspaceError("Refusing to transform a cloud that already carries a ReconFrame metric transform")
    s, r, t = transform["scale"], np.asarray(transform["rotation"]), np.asarray(transform["translation"])
    info = validate_ply(source)
    rgb = info["rgb_available"]
    fields = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")] + [(n, "<f4") for n in ("nx", "ny", "nz") if info["normals_available"]] + \
             ([("red", "u1"), ("green", "u1"), ("blue", "u1")] if rgb else [])
    dtype = np.dtype(fields)
    lines = ["ply", "format binary_little_endian 1.0",
             f"comment {TRANSFORM_MARKER} v{METRIC_METHOD_VERSION} source_sha256 {source_sha256}",
             "comment frame local_east_north_up metres; see diagnostics/metric_calibration.json",
             f"element vertex {info['point_count']}"]
    lines += [f"property {'double' if f[1] == '<f8' else 'float' if f[1] == '<f4' else 'uchar'} {f[0]}" for f in fields] + ["end_header"]
    target.parent.mkdir(parents=True, exist_ok=True)
    normals_needed = info["normals_available"]
    tmp = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    handle = tmp.open("xb")
    try:
        with handle:
            handle.write(("\n".join(lines) + "\n").encode("ascii"))
            for chunk in _iter_full_vertices(source):
                check_cancelled()
                out = np.empty(len(chunk), dtype)
                xyz = np.column_stack([chunk["x"], chunk["y"], chunk["z"]]).astype(np.float64)
                moved = apply_similarity(xyz, s, r, t)
                out["x"], out["y"], out["z"] = moved.T
                if normals_needed:
                    n = np.column_stack([chunk["nx"], chunk["ny"], chunk["nz"]]).astype(np.float64) @ r.T
                    out["nx"], out["ny"], out["nz"] = n.T
                if rgb:
                    out["red"], out["green"], out["blue"] = chunk["red"], chunk["green"], chunk["blue"]
                handle.write(out.tobytes())
        written = validate_ply(tmp)
        if written["point_count"] != info["point_count"]:
            raise WorkspaceError("Metric cloud point count differs from the canonical cloud")
        if expected_sha256 is not None and written["sha256"] != expected_sha256:
            raise WorkspaceError("Regenerated metric cloud does not reproduce the recorded checksum")
        check_cancelled()
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return written


def _iter_full_vertices(path: Path, chunk_size: int = 500_000):
    """Vertex records of a binary little-endian PLY with scalar properties only."""
    from .ply import PLY_TYPES
    with path.open("rb") as handle:
        props = []
        in_vertex = False
        while True:
            line = handle.readline().decode("ascii").strip()
            parts = line.split()
            if parts[:1] == ["element"]:
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    count = int(parts[2])
            elif parts[:1] == ["property"] and in_vertex:
                if parts[1] == "list":
                    raise WorkspaceError("List properties in vertex records are not supported for metric export")
                props.append((parts[2], "<" + PLY_TYPES[parts[1]][2]))
            elif line == "end_header":
                break
        dtype = np.dtype(props)
        remaining = count
        while remaining:
            n = min(chunk_size, remaining)
            data = np.frombuffer(handle.read(n * dtype.itemsize), dtype=dtype, count=n)
            remaining -= n
            yield data


# ---------------------------------------------------------------- stage

def _verify_metric_output(path: Path, checksum: str | None) -> None:
    if not checksum or path.is_symlink() or not path.is_file() or sha256_file(path) != checksum:
        raise WorkspaceError(f"Metric cloud {path} could not be verified against its recorded checksum. It is left untouched.")


def _publish_metric_cloud(staged: Path, target: Path, checksum: str, previous_checksum: str | None) -> None:
    if staged.exists() or staged.is_symlink():
        _verify_metric_output(staged, checksum)
        if previous_checksum is not None or target.exists() or target.is_symlink():
            _verify_metric_output(target, previous_checksum)
        check_cancelled()
        staged.replace(target)
    else:
        # The atomic rename may already have published the verified bytes.
        _verify_metric_output(target, checksum)


def run_metric_calibration(*, run_directory: Path, resume: bool = True) -> dict[str, Any]:
    root, run_path, run, artifacts, _config, _manifest, stages = _load_run(run_directory)
    artifacts.setdefault("point_cloud", "outputs/cloud.ply")
    artifacts.setdefault("dense_diagnostics", "diagnostics/dense.json")
    artifacts.setdefault("metric_diagnostics", "diagnostics/metric_calibration.json")
    artifacts.setdefault("metric_point_cloud", "outputs/cloud_metric_enu.ply")
    artifacts.setdefault("metric_controls", "metric/control_distances.json")
    run["artifacts"] = artifacts
    cloud = root / artifacts["point_cloud"]
    dense_path = root / artifacts["dense_diagnostics"]
    if not stages.completed("stereo_fusion", (cloud, dense_path)):
        raise WorkspaceError("Metric calibration requires a completed stereo fusion stage")
    dense = json.loads(dense_path.read_text(encoding="utf-8"))
    poses_path, sparse_path = root / artifacts["camera_poses"], root / artifacts["sparse_diagnostics"]
    selected = json.loads(sparse_path.read_text(encoding="utf-8")).get("selected_model")
    if selected is None:
        raise WorkspaceError("Metric calibration requires a selected sparse model")
    poses = json.loads(poses_path.read_text(encoding="utf-8"))["models"][str(selected)]
    audit_path = root / artifacts["audit"] if artifacts.get("audit") else None
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path and audit_path.is_file() else None
    controls_path = root / artifacts["metric_controls"]
    identity = {
        "method": METRIC_METHOD, "method_version": METRIC_METHOD_VERSION, "settings": SETTINGS,
        "selected_sparse_model": str(selected), "camera_poses_sha256": sha256_file(poses_path),
        "audit_sha256": sha256_file(audit_path) if audit_path and audit_path.is_file() else None,
        "source_cloud_sha256": dense.get("sha256"),
        "controls_sha256": sha256_file(controls_path) if controls_path.is_file() else None,
    }
    diagnostics_path = root / artifacts["metric_diagnostics"]
    metric_cloud = root / artifacts["metric_point_cloud"]
    promotion_path = root / "state/metric-promotion.json"
    if metric_cloud.resolve() == cloud.resolve():
        raise WorkspaceError("Metric output and canonical cloud must be separate files")
    # The canonical cloud must still be the validated fusion output (same contract as the fusion resume check);
    # this also covers stand-alone `calibrate-metric` calls, where no fusion revalidation precedes this stage.
    canonical = validate_ply(cloud)
    changed = [key for key in _ply_keys() if dense.get(key) != canonical.get(key)]   # the fusion resume contract
    if changed:
        raise WorkspaceError("Canonical cloud differs from the fusion diagnostics (" + ", ".join(changed) + "); "
                             "refusing to calibrate a replaced or modified source")
    stored = json.loads(diagnostics_path.read_text(encoding="utf-8")) if diagnostics_path.is_file() else None

    def finish(record: dict[str, Any]) -> dict[str, Any]:
        write_json(diagnostics_path, record)
        outputs = [artifacts["metric_diagnostics"]]
        if record["metric_cloud"]:
            outputs.append(artifacts["metric_point_cloud"])
        write_json(run_path, run)
        stages.complete("metric_calibration", outputs, {"status": record["status"], "reasons": record["reasons"]})
        return record

    promotion = json.loads(promotion_path.read_text(encoding="utf-8")) if promotion_path.is_file() else {}
    if promotion.get("status") == "ready":
        stage = stages.get("metric_calibration") or {}
        attempt = stage.get("attempt")
        record = promotion.get("diagnostics") or {}
        output = record.get("metric_cloud") or {}
        if (not resume or not isinstance(attempt, int) or attempt < 1 or promotion.get("schema_version") != 1
                or promotion.get("attempt") != attempt or record.get("identity") != identity
                or record.get("status") not in METRIC_STATUSES or output.get("path") != artifacts["metric_point_cloud"]
                or not output.get("sha256") or "previous_checksum" not in promotion):
            raise WorkspaceError("Pending metric promotion does not match this resume request or its dependencies")
        staged = metric_cloud.with_name(f".{metric_cloud.name}.attempt-{attempt:02d}")
        _publish_metric_cloud(staged, metric_cloud, output["sha256"], promotion["previous_checksum"])
        finish(record)
        write_json(promotion_path, {**promotion, "status": "complete", "recovered_at": _now()})
        return record

    if stages.completed("metric_calibration", (diagnostics_path,)) and stored is not None and stored.get("identity") == identity:
        if stored["status"] not in METRIC_STATUSES:
            return stored
        recorded = (stored.get("metric_cloud") or {}).get("sha256")
        if metric_cloud.exists() or metric_cloud.is_symlink():
            _verify_metric_output(metric_cloud, recorded)
            return stored
        # deleted metric copy: regenerate deterministically from the verified canonical cloud and stored transform
        if not recorded:
            raise WorkspaceError("Cannot regenerate the metric cloud without its recorded checksum")
        write_metric_cloud(cloud, metric_cloud, stored["transform"], dense["sha256"], expected_sha256=recorded)
        stage = stages.get("metric_calibration") or {}
        details = dict(stage.get("details") or {})
        details["recovered_metric_cloud_at"] = _now()
        stages.complete("metric_calibration", stage.get("outputs", []), details)
        return stored
    # Recomputation may replace or remove an existing metric cloud only if it is exactly the previously recorded output.
    previous_sha = None
    if metric_cloud.exists() or metric_cloud.is_symlink():
        previous_sha = ((stored or {}).get("metric_cloud") or {}).get("sha256")
        _verify_metric_output(metric_cloud, previous_sha)
    attempt = stages.begin("metric_calibration")
    try:
        names, centres, gps, gps_info = gps_for_model(audit, poses)
        if audit is None:
            calibration = {"status": "unscaled", "reasons": ["run has no preserved audit with photo GPS"], "checks": {}}
        else:
            calibration = estimate_gps_calibration(names, centres, gps)
        calibration["checks"] = {**gps_info, **calibration.get("checks", {})}
        validation = None
        if calibration["status"] == "metric_estimated" and controls_path.is_file():
            validation = validate_controls(calibration, json.loads(controls_path.read_text(encoding="utf-8")))
            calibration["status"] = validation["status"]
        record = {
            "schema_version": METRIC_SCHEMA_VERSION, "created_at": _now(), "identity": identity,
            "status": calibration["status"], "reasons": calibration.get("reasons", []), "checks": calibration["checks"],
            "warnings": calibration["checks"].get("warnings", []),
            "transform": calibration.get("transform"), "control_validation": validation,
            "source_cloud": {"path": artifacts["point_cloud"], "sha256": dense.get("sha256"), "units": "COLMAP arbitrary units (unchanged)"},
            "guarantees": {
                "relative_geometry": "from COLMAP; not altered by this stage (one global similarity only)",
                "metric_scale": {"unscaled": "none", "metric_estimated": "estimated from photo GPS, internally checked, not independently validated",
                                 "metric_validated": "global GPS scale agrees with user-declared external control distances "
                                                     "(provenance declared by the user, not verified by ReconFrame)",
                                 "metric_conflict": "declared control distances contradict the GPS estimate"}[calibration["status"]],
                "local_geometry": "not validated: controls check the global scale only; local reconstruction deformation can remain",
                "absolute_position": "photo GPS accuracy only (typically metres); not survey grade",
                "absolute_height": "not guaranteed (EXIF altitude datum unknown)",
                "surface_quality": "not assessed by this stage",
            },
            "metric_cloud": None,
        }
        if calibration["status"] in METRIC_STATUSES:
            staged = metric_cloud.with_name(f".{metric_cloud.name}.attempt-{attempt:02d}")
            if staged.exists() or staged.is_symlink():
                raise WorkspaceError(f"Refusing to overwrite an existing metric attempt: {staged}")
            written = write_metric_cloud(cloud, staged, calibration["transform"], dense["sha256"])
            record["metric_cloud"] = {"path": artifacts["metric_point_cloud"], "sha256": written["sha256"],
                                      "point_count": written["point_count"], "bounds": written["bounds"]}
            promotion = {"schema_version": 1, "status": "ready", "attempt": attempt,
                         "previous_checksum": previous_sha, "diagnostics": record}
            write_json(promotion_path, promotion)
            _publish_metric_cloud(staged, metric_cloud, written["sha256"], previous_sha)
            finish(record)
            write_json(promotion_path, {**promotion, "status": "complete", "completed_at": _now()})
            return record
        if previous_sha is not None:
            _verify_metric_output(metric_cloud, previous_sha)
            check_cancelled()
            metric_cloud.unlink()          # a stale metric copy must never outlive a non-metric status
        return finish(record)
    except BaseException as error:
        stages.fail("metric_calibration", error)
        raise
