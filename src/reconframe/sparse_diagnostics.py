"""Read-only sparse reconstruction diagnostics computed from a run's COLMAP model files (COLMAP 4.2.0).

Sources, never written:

- `cameras.bin`, `images.bin`, `points3D.bin` (or the `.txt` equivalents) of every model under the run's sparse folder,
  opened read-only and memory-mapped;
- the mapper log of the attempt that was promoted to the canonical folder;
- the COLMAP database, read-only and immutable, for image names and the initial camera parameters.

Stored values are reported as stored. Computed values follow COLMAP 4.2.0 definitions:

- **Reprojection error of an observation** (`Reconstruction::UpdatePoint3DErrors`, `scene/projection.cc`): the
  Euclidean distance in pixels between the stored 2D point and the projection of its 3D point through the refined
  camera (`sensor/models.h`, `ImgFromCam` with the cheirality check) and the image pose. `points3D.error` is the mean
  of these distances over the point's track, so the computed per-point mean must reproduce it.
- **Triangulation angle of a point** (`geometry/triangulation.cc`, `sfm/observation_manager.cc`): for two images of the
  track, the angle between the rays from both projection centres to the point, folded to min(α, π − α); a point's
  angle is the maximum over all image pairs of its track, which is the quantity COLMAP's
  `FilterPoints3DWithSmallTriangulationAngle` compares with `filter_min_tri_angle`.

Low reprojection error shows that the model agrees with its own observations. It does not show that the object
geometry is accurate.
"""
from __future__ import annotations

import hashlib
import mmap
import re
import struct
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .matching_diagnostics import TUKEY_MINIMUM_IMAGES, connect_read_only
from .sparse_model import CAMERA_MODELS

PARAMETER_NAMES = {
    "SIMPLE_PINHOLE": "f, cx, cy", "PINHOLE": "fx, fy, cx, cy", "SIMPLE_RADIAL": "f, cx, cy, k",
    "RADIAL": "f, cx, cy, k1, k2", "OPENCV": "fx, fy, cx, cy, k1, k2, p1, p2",
    "OPENCV_FISHEYE": "fx, fy, cx, cy, k1, k2, k3, k4", "FULL_OPENCV": "fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6",
    "FOV": "fx, fy, cx, cy, omega", "SIMPLE_RADIAL_FISHEYE": "f, cx, cy, k", "RADIAL_FISHEYE": "f, cx, cy, k1, k2",
    "THIN_PRISM_FISHEYE": "fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1",
}
PROJECTED_MODELS = frozenset(PARAMETER_NAMES)    # camera models whose COLMAP 4.2.0 projection is implemented below
DEFAULT_FILTER_MIN_TRI_ANGLE = 1.5               # IncrementalMapper::Options::filter_min_tri_angle, degrees
DEFAULT_INIT_MIN_NUM_INLIERS = 100               # IncrementalMapper::Options::init_min_num_inliers
DEFAULT_INIT_MIN_TRI_ANGLE = 16.0                # IncrementalMapper::Options::init_min_tri_angle, degrees
HISTOGRAM_BINS = 24
GRID = (4, 4)                                    # columns, rows of the per-image coverage grid
INVALID_POINT3D_ID = -1                          # kInvalidPoint3DId (uint64 max) read as int64
_EPS = np.finfo(float).eps

_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
_cache_lock = threading.Lock()


class SparseUnavailable(Exception):
    pass


# ---- Reading -------------------------------------------------------------------------------------------------------

def _inside(root: Path, relative: str) -> Path:
    if not relative or Path(relative).is_absolute():
        raise SparseUnavailable(f"Sparse path {relative!r} is not inside the run")
    try:
        path = (root / relative).resolve(strict=True)
        resolved_root = root.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise SparseUnavailable(f"Sparse path {relative} is not present in this run") from error
    if path != resolved_root and resolved_root not in path.parents:
        raise SparseUnavailable(f"Sparse path {relative!r} resolves outside the run")
    return path


def model_directories(root: Path, sparse: str) -> list[tuple[str, Path]]:
    """Model folders under the canonical sparse folder, numerically ordered as COLMAP writes them."""
    base = _inside(root, sparse)
    if not base.is_dir():
        raise SparseUnavailable(f"{sparse} is not a folder")
    found = []
    for path in base.iterdir():
        resolved = path.resolve()
        if path.is_dir() and (resolved == base or base in resolved.parents):
            found.append((path.name, resolved))
    return sorted(found, key=lambda item: (not item[0].isdigit(), int(item[0]) if item[0].isdigit() else 0, item[0]))


def _files(path: Path) -> tuple[str, list[Path]]:
    binary = [path / name for name in ("cameras.bin", "images.bin", "points3D.bin")]
    text = [path / name for name in ("cameras.txt", "images.txt", "points3D.txt")]
    if all(item.is_file() for item in binary):
        return "binary", binary
    if all(item.is_file() for item in text):
        return "text", text
    raise SparseUnavailable(f"Model folder {path.name} has no complete set of cameras, images and points3D files")


def _map(path: Path) -> mmap.mmap | bytes:
    with path.open("rb") as stream:
        if path.stat().st_size == 0:
            return b""
        return mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)


_POINT2D = np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<i8")])
_POINT3D_HEAD = np.dtype([("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3), ("error", "<f8")])   # 43 bytes, packed


def _read_binary(files: list[Path]) -> dict[str, Any]:
    cameras = {}
    with files[0].open("rb") as stream:
        data = stream.read()
    offset = 8
    for _ in range(struct.unpack_from("<Q", data, 0)[0]):
        camera_id, model_id, width, height = struct.unpack_from("<iiQQ", data, offset)
        offset += 24
        name, count = CAMERA_MODELS.get(model_id, (f"model id {model_id}", None))
        if count is None:
            raise SparseUnavailable(f"Unknown COLMAP camera model id {model_id}")
        cameras[camera_id] = {"camera_id": camera_id, "model": name, "width": width, "height": height,
                              "params": list(struct.unpack_from(f"<{count}d", data, offset))}
        offset += 8 * count

    images, xy, ids, owner = [], [], [], []
    buffer = _map(files[1])
    try:
        offset = 8
        for index in range(struct.unpack_from("<Q", buffer, 0)[0]):
            values = struct.unpack_from("<i7di", buffer, offset)
            offset += 64
            end = buffer.find(b"\0", offset)
            if end < 0:
                raise SparseUnavailable("Unterminated image name in images.bin")
            name = bytes(buffer[offset:end]).decode("utf-8")
            offset = end + 1
            count = struct.unpack_from("<Q", buffer, offset)[0]
            offset += 8
            points = np.frombuffer(buffer, dtype=_POINT2D, count=count, offset=offset)
            offset += 24 * count
            observed = points["id"] != INVALID_POINT3D_ID
            images.append({"image_id": values[0], "qvec": list(values[1:5]), "tvec": list(values[5:8]),
                           "camera_id": values[8], "name": name, "points2D": int(count)})
            xy.append(np.column_stack((points["x"][observed], points["y"][observed])))
            ids.append(points["id"][observed].copy())
            owner.append(np.full(int(observed.sum()), index, dtype=np.int64))
            del points
    finally:
        if isinstance(buffer, mmap.mmap):
            buffer.close()

    buffer = _map(files[2])
    try:
        count = struct.unpack_from("<Q", buffer, 0)[0]
        offsets = np.empty(count, dtype=np.int64)
        lengths = np.empty(count, dtype=np.int64)
        offset = 8
        unpack = struct.Struct("<Q").unpack_from
        for index in range(count):
            offsets[index] = offset
            length = unpack(buffer, offset + 43)[0]
            lengths[index] = length
            offset += 51 + 8 * length
        raw = np.frombuffer(buffer, dtype=np.uint8)
        head = np.empty(count, dtype=_POINT3D_HEAD)
        for first in range(0, count, 50_000):
            chunk = offsets[first:first + 50_000]
            head[first:first + len(chunk)] = raw[chunk[:, None] + np.arange(43)].view(_POINT3D_HEAD).reshape(-1)
        del raw
    finally:
        if isinstance(buffer, mmap.mmap):
            buffer.close()
    return {"cameras": cameras, "images": images,
            "obs_xy": np.concatenate(xy) if xy else np.empty((0, 2)),
            "obs_point_id": np.concatenate(ids) if ids else np.empty(0, dtype=np.int64),
            "obs_image": np.concatenate(owner) if owner else np.empty(0, dtype=np.int64),
            "point_id": head["id"].astype(np.int64), "point_xyz": head["xyz"].astype(float),
            "point_error": head["error"].astype(float), "point_track_length": lengths}


def _lines(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]


def _read_text(files: list[Path]) -> dict[str, Any]:
    cameras = {}
    for line in _lines(files[0]):
        fields = line.split()
        cameras[int(fields[0])] = {"camera_id": int(fields[0]), "model": fields[1], "width": int(fields[2]),
                                   "height": int(fields[3]), "params": [float(v) for v in fields[4:]]}
    rows = _lines(files[1])
    images, xy, ids, owner = [], [], [], []
    for index in range(0, len(rows) - 1, 2):
        fields = rows[index].split(maxsplit=9)
        values = np.array(rows[index + 1].split(), dtype=float).reshape(-1, 3) if rows[index + 1].split() else np.empty((0, 3))
        observed = values[:, 2] != INVALID_POINT3D_ID
        images.append({"image_id": int(fields[0]), "qvec": [float(v) for v in fields[1:5]],
                       "tvec": [float(v) for v in fields[5:8]], "camera_id": int(fields[8]), "name": fields[9],
                       "points2D": len(values)})
        xy.append(values[observed, :2])
        ids.append(values[observed, 2].astype(np.int64))
        owner.append(np.full(int(observed.sum()), len(images) - 1, dtype=np.int64))
    point_id, xyz, error, lengths = [], [], [], []
    for line in _lines(files[2]):
        fields = line.split()
        point_id.append(int(fields[0]))
        xyz.append([float(v) for v in fields[1:4]])
        error.append(float(fields[7]))
        lengths.append((len(fields) - 8) // 2)
    return {"cameras": cameras, "images": images,
            "obs_xy": np.concatenate(xy) if xy else np.empty((0, 2)),
            "obs_point_id": np.concatenate(ids) if ids else np.empty(0, dtype=np.int64),
            "obs_image": np.concatenate(owner) if owner else np.empty(0, dtype=np.int64),
            "point_id": np.array(point_id, dtype=np.int64), "point_xyz": np.array(xyz, dtype=float).reshape(-1, 3),
            "point_error": np.array(error, dtype=float), "point_track_length": np.array(lengths, dtype=np.int64)}


# ---- COLMAP 4.2.0 geometry -----------------------------------------------------------------------------------------

def rotation(qvec: list[float]) -> np.ndarray:
    w, x, y, z = np.asarray(qvec, dtype=float) / np.linalg.norm(qvec)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _fisheye(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # BaseCameraModel::FisheyeFromNormal
    r = np.sqrt(u * u + v * v)
    big = r > _EPS
    scale = np.ones_like(r)
    scale[big] = np.arctan(r[big]) / r[big]
    return u * scale, v * scale


def project(model: str, params: list[float], points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates of camera-frame points and a mask of points COLMAP can project (depth >= machine epsilon)."""
    if model not in PROJECTED_MODELS:
        raise ValueError(f"No projection implemented for camera model {model}")
    p = np.asarray(params, dtype=float)
    w = points[:, 2]
    valid = w >= _EPS
    safe = np.where(valid, w, 1.0)
    u, v = points[:, 0] / safe, points[:, 1] / safe
    if model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"}:
        fx = fy = p[0]
        cx, cy, extra = p[1], p[2], p[3:]
    else:
        fx, fy, cx, cy, extra = p[0], p[1], p[2], p[3], p[4:]
    if model in {"OPENCV_FISHEYE", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE", "THIN_PRISM_FISHEYE"}:
        u, v = _fisheye(u, v)
    u2, v2, uv = u * u, v * v, u * v
    r2 = u2 + v2
    if model in {"SIMPLE_PINHOLE", "PINHOLE"}:
        x, y = u, v
    elif model in {"SIMPLE_RADIAL", "SIMPLE_RADIAL_FISHEYE"}:
        radial = extra[0] * r2
        x, y = u + u * radial, v + v * radial
    elif model in {"RADIAL", "RADIAL_FISHEYE"}:
        radial = extra[0] * r2 + extra[1] * r2 * r2
        x, y = u + u * radial, v + v * radial
    elif model == "OPENCV":
        k1, k2, p1, p2 = extra
        radial = k1 * r2 + k2 * r2 * r2
        x = u + u * radial + 2 * p1 * uv + p2 * (r2 + 2 * u2)
        y = v + v * radial + 2 * p2 * uv + p1 * (r2 + 2 * v2)
    elif model == "OPENCV_FISHEYE":
        k1, k2, k3, k4 = extra
        radial = k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3 + k4 * r2 ** 4
        x, y = u + u * radial, v + v * radial
    elif model == "FULL_OPENCV":
        k1, k2, p1, p2, k3, k4, k5, k6 = extra
        radial = (1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3) / (1 + k4 * r2 + k5 * r2 ** 2 + k6 * r2 ** 3)
        x = u * radial + 2 * p1 * uv + p2 * (r2 + 2 * u2)
        y = v * radial + 2 * p2 * uv + p1 * (r2 + 2 * v2)
    elif model == "THIN_PRISM_FISHEYE":
        k1, k2, p1, p2, k3, k4, sx1, sy1 = extra
        radial = k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3 + k4 * r2 ** 4
        x = u + u * radial + 2 * p1 * uv + p2 * (r2 + 2 * u2) + sx1 * r2
        y = v + v * radial + 2 * p2 * uv + p1 * (r2 + 2 * v2) + sy1 * r2
    else:  # FOV
        omega = extra[0]
        omega2 = omega * omega
        if omega2 < 1e-4:
            factor = omega2 * r2 / 3 - omega2 / 12 + 1
        else:
            tan_half = np.tan(omega / 2)
            radius = np.sqrt(r2)
            small = r2 < 1e-4
            factor = np.empty_like(r2)
            factor[small] = -2 * tan_half * (4 * r2[small] * tan_half * tan_half - 3) / (3 * omega)
            factor[~small] = np.arctan(radius[~small] * 2 * tan_half) / (radius[~small] * omega)
        x, y = u * factor, v * factor
    return np.column_stack((fx * x + cx, fy * y + cy)), valid


def triangulation_angles(centres: np.ndarray, point_of_obs: np.ndarray, image_of_obs: np.ndarray,
                         xyz: np.ndarray) -> np.ndarray:
    """Per point: max over image pairs of its track of min(α, π − α), in degrees (COLMAP 4.2.0 definition)."""
    result = np.zeros(len(xyz))
    if not len(point_of_obs):
        return result
    order = np.lexsort((image_of_obs, point_of_obs))
    points, images = point_of_obs[order], image_of_obs[order]
    starts = np.flatnonzero(np.r_[True, points[1:] != points[:-1]])
    lengths = np.diff(np.r_[starts, len(points)])
    rays = xyz[points] - centres[images]
    norms = np.linalg.norm(rays, axis=1)
    for length in np.unique(lengths):
        if length < 2:
            continue
        group = starts[lengths == length]
        step = max(1, 1_000_000 // int(length * length))
        for chunk in range(0, len(group), step):
            first = group[chunk:chunk + step]
            index = first[:, None] + np.arange(length)
            vectors, sizes = rays[index], norms[index]
            gram = np.einsum("nid,njd->nij", vectors, vectors)
            denominator = sizes[:, :, None] * sizes[:, None, :]
            with np.errstate(invalid="ignore", divide="ignore"):
                cosine = np.clip(gram / denominator, -1.0, 1.0)
            angle = np.arccos(cosine)
            angle = np.where(denominator == 0, 0.0, np.minimum(angle, np.pi - angle))
            result[points[first]] = np.degrees(angle.max(axis=(1, 2)))
    return result


# ---- Summaries -----------------------------------------------------------------------------------------------------

def _distribution(values: np.ndarray) -> dict[str, Any] | None:
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    q = np.percentile(values, [0, 5, 25, 50, 75, 95, 100])
    return {"count": int(len(values)), "mean": float(values.mean()), "min": float(q[0]), "p5": float(q[1]),
            "q1": float(q[2]), "median": float(q[3]), "q3": float(q[4]), "p95": float(q[5]), "max": float(q[6])}


def _histogram(values: np.ndarray, unit: str) -> dict[str, Any] | None:
    """Equal-width bins from 0 to the 99th percentile, plus one bin for the values above it."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    upper = float(np.percentile(values, 99))
    if upper <= 0:
        upper = float(values.max()) or 1.0
    edges = np.linspace(0.0, upper, HISTOGRAM_BINS + 1)
    counts, _ = np.histogram(np.clip(values, 0, upper), bins=edges)
    above = int((values > upper).sum())
    counts[-1] -= above
    return {"unit": unit, "edges": [float(e) for e in edges], "counts": [int(c) for c in counts], "above": above,
            "above_label": f"> {upper:.4g} {unit} (99th percentile)"}


def _track_histogram(lengths: np.ndarray) -> list[list[int]]:
    values, counts = np.unique(lengths, return_counts=True)
    return [[int(v), int(c)] for v, c in zip(values, counts)]


def _tukey(values: dict[str, float], label: str, side: str, source: str) -> dict[str, Any]:
    method = ("Tukey upper fence Q3 + 1.5·IQR" if side == "high" else "Tukey lower fence Q1 − 1.5·IQR") + " within this model"
    if len(values) < TUKEY_MINIMUM_IMAGES:
        return {"label": label, "computed": False, "reason": f"fewer than {TUKEY_MINIMUM_IMAGES} values",
                "method": method, "source": source, "images": []}
    q1, q3 = np.percentile(list(values.values()), [25, 75])
    if q3 == q1:
        return {"label": label, "computed": False, "reason": "interquartile range is zero; the comparison is not meaningful",
                "method": method, "source": source, "images": []}
    fence = q3 + 1.5 * (q3 - q1) if side == "high" else q1 - 1.5 * (q3 - q1)
    flagged = [name for name, value in values.items() if (value > fence if side == "high" else value < fence)]
    return {"label": label, "computed": True, "fence": float(fence), "method": method, "source": source,
            "images": sorted(flagged, key=lambda name: -values[name] if side == "high" else values[name])}


def _argv_value(argv: list[str] | None, option: str, default: float, cast: type) -> dict[str, Any]:
    argv = argv or []
    for index, item in enumerate(argv):
        if item == option and index + 1 < len(argv):
            return {"value": cast(argv[index + 1]), "origin": "recorded mapper argv"}
        if item.startswith(option + "="):
            return {"value": cast(item.split("=", 1)[1]), "origin": "recorded mapper argv"}
    origin = "COLMAP 4.2.0 default" + ("" if argv else "; no mapper argv recorded")
    return {"value": cast(default), "origin": origin if not argv else f"{origin} (the recorded argv does not set it)"}


# ---- Model analysis ------------------------------------------------------------------------------------------------

def _key(files: list[Path]) -> tuple[Any, ...]:
    return tuple((str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in files)


def _sha256(files: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in files:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def _analyse(model_id: str, relative: str, model_format: str, files: list[Path], data: dict[str, Any],
             mapper_argv: list[str] | None) -> dict[str, Any]:
    images, cameras = data["images"], data["cameras"]
    point_ids, xyz = data["point_id"], data["point_xyz"]
    obs_ids, obs_image, obs_xy = data["obs_point_id"], data["obs_image"], data["obs_xy"]
    source_images, source_points, source_cameras = (f"{relative}/{path.name}" for path in (files[1], files[2], files[0]))

    # Observation -> point index. points3D.bin is written sorted by id; sort anyway for text models.
    order = np.argsort(point_ids, kind="stable")
    sorted_ids = point_ids[order]
    position = np.searchsorted(sorted_ids, obs_ids)
    position = np.minimum(position, max(len(sorted_ids) - 1, 0))
    known = (sorted_ids[position] == obs_ids) if len(sorted_ids) else np.zeros(len(obs_ids), dtype=bool)
    obs_point = np.where(known, order[position] if len(order) else 0, -1)
    unknown_references = int((~known).sum())
    obs_point, obs_image, obs_xy = obs_point[known], obs_image[known], obs_xy[known]

    centres = np.zeros((len(images), 3))
    errors = np.full(len(obs_point), np.nan)
    projectable = np.zeros(len(obs_point), dtype=bool)
    unsupported_cameras: set[str] = set()
    starts = np.flatnonzero(np.r_[True, obs_image[1:] != obs_image[:-1]]) if len(obs_image) else np.empty(0, dtype=int)
    bounds = dict(zip(obs_image[starts].tolist(), zip(starts.tolist(), np.r_[starts[1:], len(obs_image)].tolist())))
    for index, image in enumerate(images):
        r, t = rotation(image["qvec"]), np.asarray(image["tvec"], dtype=float)
        centres[index] = -r.T @ t
        if index not in bounds:
            continue
        first, last = bounds[index]
        camera = cameras.get(image["camera_id"])
        if camera is None or camera["model"] not in PROJECTED_MODELS:
            unsupported_cameras.add(camera["model"] if camera else f"missing camera {image['camera_id']}")
            continue
        uv, valid = project(camera["model"], camera["params"], xyz[obs_point[first:last]] @ r.T + t)
        errors[first:last] = np.where(valid, np.linalg.norm(uv - obs_xy[first:last], axis=1), np.nan)
        projectable[first:last] = valid

    observed_per_point = np.bincount(obs_point, minlength=len(point_ids))
    track_mismatch = int((observed_per_point != data["point_track_length"]).sum())
    stored_error = data["point_error"]
    comparison = None
    if not unsupported_cameras and len(obs_point):
        sums = np.bincount(obs_point, weights=np.where(projectable, errors, 0.0), minlength=len(point_ids))
        unprojectable = np.bincount(obs_point, weights=(~projectable).astype(float), minlength=len(point_ids)) > 0
        comparable = (observed_per_point > 0) & ~unprojectable
        difference = np.abs(sums[comparable] / observed_per_point[comparable] - stored_error[comparable])
        comparison = {"points_compared": int(comparable.sum()),
                      "points_not_compared": int(len(point_ids) - comparable.sum()),
                      "max_abs_difference_px": float(difference.max()) if len(difference) else None,
                      "p99_abs_difference_px": float(np.percentile(difference, 99)) if len(difference) else None}

    angles = triangulation_angles(centres, obs_point, obs_image, xyz)
    filter_angle = _argv_value(mapper_argv, "--Mapper.filter_min_tri_angle", DEFAULT_FILTER_MIN_TRI_ANGLE, float)
    valid_errors = errors[projectable]
    lengths = data["point_track_length"]

    per_image, error_by_image, observations_by_image = [], {}, {}
    for index, image in enumerate(images):
        first, last = bounds.get(index, (0, 0))
        e = errors[first:last][projectable[first:last]]
        points = obs_point[first:last]
        observations = int(last - first)
        observations_by_image[image["name"]] = observations
        if len(e):
            error_by_image[image["name"]] = float(e.mean())
        per_image.append([
            image["name"], image["image_id"], image["camera_id"], image["points2D"], observations,
            round(observations / image["points2D"], 4) if image["points2D"] else None,
            float(e.mean()) if len(e) else None, float(np.median(e)) if len(e) else None,
            float(e.max()) if len(e) else None, int((last - first) - len(e)),
            float(np.median(lengths[points])) if len(points) else None,
            float(np.median(angles[points])) if len(points) else None,
        ])

    camera_rows = []
    for camera_id, camera in sorted(cameras.items()):
        camera_rows.append({"camera_id": camera_id, "model": camera["model"], "width": camera["width"],
                            "height": camera["height"], "params": camera["params"],
                            "parameter_names": PARAMETER_NAMES.get(camera["model"]),
                            "images": sum(1 for image in images if image["camera_id"] == camera_id)})

    error_method = (
        "e = ‖π(camera; R·X + t) − x‖₂ in pixels of the original image: x is the stored 2D point of the observation "
        f"({source_images}), X its 3D point ({source_points}), R, t the image pose ({source_images} qvec, tvec), π the "
        f"refined camera ({source_cameras}) with the COLMAP 4.2.0 projection of its model. Observations behind the "
        "camera (depth below machine epsilon) cannot be projected and are counted, not included.")
    return {
        "model_id": model_id, "path": relative, "format": model_format,
        "files": [{"path": f"{relative}/{path.name}", "size_bytes": path.stat().st_size} for path in files],
        "sha256": _sha256(files),
        "counts": {"registered_images": len(images), "cameras": len(cameras), "points3D": int(len(point_ids)),
                   "observations": int(lengths.sum()), "points2D_in_registered_images": sum(i["points2D"] for i in images),
                   "observation_references_in_images": int(len(obs_ids)),
                   "references_to_missing_points": unknown_references,
                   "points_whose_track_length_differs_from_image_references": track_mismatch},
        "registered_images": sorted(image["name"] for image in images),
        "image_ids": {image["name"]: image["image_id"] for image in images},
        "track_length": {"distribution": _distribution(lengths), "histogram": _track_histogram(lengths),
                         "source": f"{source_points}: track length per point"},
        "stored_point_error": {"distribution": _distribution(stored_error),
                               "weighted_mean_px": float((stored_error * lengths).sum() / lengths.sum()) if lengths.sum() else None,
                               "histogram": _histogram(stored_error, "px"),
                               "source": f"{source_points}: error (COLMAP mean reprojection error over the track, px)"},
        "observation_error": {"computed": not unsupported_cameras, "method": error_method,
                              "unsupported_camera_models": sorted(unsupported_cameras),
                              "distribution": _distribution(valid_errors), "histogram": _histogram(valid_errors, "px"),
                              "rms_px": float(np.sqrt((valid_errors ** 2).mean())) if len(valid_errors) else None,
                              "not_projectable": None if unsupported_cameras else int((~projectable).sum()),
                              "stored_vs_computed": comparison},
        "triangulation_angle": {
            "distribution": _distribution(angles[observed_per_point >= 2]), "histogram": _histogram(angles[observed_per_point >= 2], "°"),
            "below_filter": int((angles[observed_per_point >= 2] < filter_angle["value"]).sum()),
            "filter_min_tri_angle": filter_angle,
            "method": ("Per point: maximum over all image pairs of its track of min(α, π − α), α the angle between the "
                       "rays from both projection centres (−Rᵀ·t) to the point; COLMAP 4.2.0 "
                       "CalculateTriangulationAngle and FilterPoints3DWithSmallTriangulationAngle. Computed from the "
                       "final poses, not from the poses at the time each point was triangulated."),
        },
        "cameras": camera_rows,
        "per_image": per_image,
        "per_image_columns": ["Image", "Image id", "Camera", "2D points", "Observations (with a 3D point)",
                              "Observed share", "Mean error (px)", "Median error (px)", "Max error (px)",
                              "Not projectable", "Median track length", "Median triangulation angle (°)"],
        "hypotheses": [
            _tukey(error_by_image, "Mean reprojection error of an image high relative to the other images", "high",
                   f"computed from {source_images}, {source_points}, {source_cameras}"),
            _tukey({k: float(v) for k, v in observations_by_image.items()},
                   "Observations of an image low relative to the other images", "low", f"{source_images}: point3D_id ≠ −1"),
        ],
        "_arrays": {"errors": errors, "projectable": projectable, "obs_image": obs_image, "obs_point": obs_point,
                    "obs_xy": obs_xy, "angles": angles, "lengths": lengths, "bounds": bounds, "images": images,
                    "cameras": cameras, "centres": centres},
    }


def model_report(root: Path, sparse: str, model_id: str, mapper_argv: list[str] | None) -> dict[str, Any]:
    directories = dict(model_directories(root, sparse))
    if model_id not in directories:
        raise SparseUnavailable(f"No sparse model {model_id!r} under {sparse}")
    model_format, files = _files(directories[model_id])
    key = (_key(files), tuple(mapper_argv or ()))
    with _cache_lock:
        cached = _cache.get(key)
    if cached is not None:
        return cached
    data = _read_binary(files) if model_format == "binary" else _read_text(files)
    report = _analyse(model_id, f"{sparse}/{model_id}", model_format, files, data, mapper_argv)
    with _cache_lock:
        if len(_cache) >= 4:
            _cache.clear()
        _cache[key] = report
    return report


def public(report: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in report.items() if not key.startswith("_")}


def image_detail(root: Path, sparse: str, model_id: str, name: str, mapper_argv: list[str] | None,
                 log: dict[str, Any] | None = None) -> dict[str, Any]:
    """One registered image: pose, camera, error and track summaries and a coverage grid; no per-observation arrays."""
    report = model_report(root, sparse, model_id, mapper_argv)
    arrays = report["_arrays"]
    index = next((i for i, image in enumerate(arrays["images"]) if image["name"] == name), None)
    if index is None:
        raise SparseUnavailable(f"Image {name!r} is not registered in model {model_id}")
    image = arrays["images"][index]
    camera = arrays["cameras"].get(image["camera_id"], {})
    first, last = arrays["bounds"].get(index, (0, 0))
    errors, valid = arrays["errors"][first:last], arrays["projectable"][first:last]
    xy, points = arrays["obs_xy"][first:last], arrays["obs_point"][first:last]
    columns, rows = GRID
    width, height = camera.get("width") or 1, camera.get("height") or 1
    cell_x = np.clip((xy[:, 0] / width * columns).astype(int), 0, columns - 1)
    cell_y = np.clip((xy[:, 1] / height * rows).astype(int), 0, rows - 1)
    grid = []
    for row in range(rows):
        line = []
        for column in range(columns):
            inside = (cell_x == column) & (cell_y == row)
            e = errors[inside & valid]
            line.append({"observations": int(inside.sum()), "mean_error_px": float(e.mean()) if len(e) else None})
        grid.append(line)
    registration = None
    for attempt in (log or {}).get("reconstructions", []):
        for event in attempt["registrations"]:
            if event["image_id"] == image["image_id"]:
                registration = registration or []
                registration.append({"reconstruction": attempt["index"], **event})
    return {
        "model_id": model_id, "image": name, "image_id": image["image_id"], "camera": camera,
        "parameter_names": PARAMETER_NAMES.get(camera.get("model")),
        "pose": {"qvec": image["qvec"], "tvec": image["tvec"], "centre": arrays["centres"][index].tolist(),
                 "convention": "COLMAP world-to-camera: x_cam = R(qvec)·X + tvec; centre = −Rᵀ·tvec (model units)"},
        "points2D": image["points2D"], "observations": int(last - first), "not_projectable": int((~valid).sum()),
        "error": {"distribution": _distribution(errors[valid]), "histogram": _histogram(errors[valid], "px"),
                  "method": report["observation_error"]["method"], "computed": report["observation_error"]["computed"]},
        "track_length": _track_histogram(arrays["lengths"][points]) if len(points) else [],
        "triangulation_angle": _distribution(arrays["angles"][points]),
        "grid": {"columns": columns, "rows": rows, "cells": grid,
                 "note": f"Observations and mean reprojection error per cell of a {columns}×{rows} grid over the "
                         f"{width}×{height} image, from the stored 2D point positions."},
        "registration": registration,
        "source": f"{report['path']}/images.bin, points3D.bin, cameras.bin",
    }


# ---- Mapper log ----------------------------------------------------------------------------------------------------

_LOG_LINE = re.compile(r"^(?P<level>[IWEF])(?P<date>\d{8}) (?P<time>[\d:.]+)\s+\d+\s+(?P<file>[\w.]+):(?P<line>\d+)\] (?P<text>.*)$")
_INITIAL = re.compile(r"Registering initial image pair #(\d+) and #(\d+)")
_REGISTER = re.compile(r"Registering image #(\d+) \(num_reg_frames=(\d+)\)")
_SEES = re.compile(r"=> Image sees (\d+) / (\d+) points")
_SEES_CORRESPONDENCES = re.compile(r"=> Image sees (\d+) / (\d+) correspondences")
_ELAPSED = re.compile(r"Elapsed time: ([\d.]+) \[minutes\]")
# COLMAP 4.2.0, controllers/incremental_pipeline.cc: the relaxation at line 429 halves Mapper.init_min_num_inliers,
# the one at line 442 halves Mapper.init_min_tri_angle.
RELAXATION_LINES_4_2_0 = {429: "init_min_num_inliers", 442: "init_min_tri_angle"}
DISCARD_REASONS = {"Discarding reconstruction due to no initial pair": "no initial pair",
                   "Discarding reconstruction due to bad initial pair": "bad initial pair",
                   "Discarding reconstruction due to insufficient size": "insufficient size"}
LOG_NOT_RECORDED = [
    "Which image pairs were tried as initial pairs, and the inlier counts, triangulation angles and forward motion that "
    "made them fail (FindInitialImagePair does not log them)",
    "Bundle-adjustment iterations, cost, convergence and run time (the Ceres summary is not printed at this verbosity)",
    "Local bundle adjustment after each registration (not logged)",
    "How many points were triangulated, merged, completed or filtered after each step (VLOG(1) only)",
    "Why a registration attempt failed (only 'Could not register' is logged)",
    "Images removed from a model after registration by FilterFrames (not logged)",
    "The candidate order of FindNextImages",
]


def _time(match: re.Match[str]) -> datetime | None:
    try:
        return datetime.strptime(f"{match['date']} {match['time']}", "%Y%m%d %H:%M:%S.%f")
    except ValueError:
        return None


def parse_mapper_log(text: str, id_names: dict[int, str], mapper_argv: list[str] | None,
                     colmap_version: str | None) -> dict[str, Any]:
    """Structure the INFO lines of one COLMAP 4.2.0 mapper log. Only facts printed in the log are reported."""
    exact_lines = colmap_version == "4.2.0"
    inliers = _argv_value(mapper_argv, "--Mapper.init_min_num_inliers", DEFAULT_INIT_MIN_NUM_INLIERS, int)
    angle = _argv_value(mapper_argv, "--Mapper.init_min_tri_angle", DEFAULT_INIT_MIN_TRI_ANGLE, float)
    constraints = {"init_min_num_inliers": inliers["value"], "init_min_tri_angle": angle["value"]}
    attempts: list[dict[str, Any]] = []
    relaxations: list[dict[str, Any]] = []
    other: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    pending: dict[str, Any] | None = None
    first_time = last_time = None
    elapsed = None
    kept = 0
    name = lambda image_id: id_names.get(image_id)

    def begin(line_number: int, stamp: datetime | None) -> dict[str, Any]:
        attempt = {"index": len(attempts) + 1, "line": line_number, "started_at": stamp, "finished_at": None,
                   "constraints": dict(constraints) if exact_lines else None, "initial_pair": None,
                   "initial_pair_search": False, "registrations": [], "global_ba": 0,
                   "retriangulation_global_ba": 0, "outcome": None, "kept_index": None}
        attempts.append(attempt)
        return attempt

    for number, raw in enumerate(text.splitlines(), start=1):
        match = _LOG_LINE.match(raw.strip())
        if not match:
            continue
        stamp = _time(match)
        first_time = first_time or stamp
        last_time = stamp or last_time
        message = match["text"].strip()
        if match["level"] in "WEF" and not message.startswith("Discarding reconstruction"):
            other.append({"line": number, "level": match["level"], "text": message[:300]})
        if message == "Finding good initial image pair":
            current = begin(number, stamp)
            current["initial_pair_search"] = True
            continue
        if message.startswith("=> Relaxing the initialization constraints"):
            constraint = RELAXATION_LINES_4_2_0.get(int(match["line"])) if exact_lines else None
            if constraint:
                constraints[constraint] = constraints[constraint] // 2 if constraint == "init_min_num_inliers" \
                    else constraints[constraint] / 2
            relaxations.append({"line": number, "constraint": constraint,
                                "after": dict(constraints) if constraint else None})
            continue
        initial = _INITIAL.search(message)
        if initial:
            if current is None or current["outcome"] is not None:
                current = begin(number, stamp)
            ids = [int(initial[1]), int(initial[2])]
            current["initial_pair"] = {"image_ids": ids, "images": [name(i) for i in ids]}
            continue
        if current is None:
            if (elapsed_match := _ELAPSED.search(message)):
                elapsed = float(elapsed_match[1])
            continue
        if message == "Global bundle adjustment":
            current["global_ba"] += 1
        elif message == "Retriangulation and Global bundle adjustment":
            current["retriangulation_global_ba"] += 1
        elif (register := _REGISTER.search(message)):
            pending = {"image_id": int(register[1]), "image": name(int(register[1])),
                       "registered_frames_before": int(register[2]), "visible_points": None, "observations": None,
                       "structure_less": False, "visible_correspondences": None, "correspondences": None,
                       "success": True, "line": number, "at": stamp}
            current["registrations"].append(pending)
        elif (sees := _SEES.search(message)) and pending is not None:
            pending["visible_points"], pending["observations"] = int(sees[1]), int(sees[2])
        elif message == "Registering image with structure-less fallback" and pending is not None:
            pending["structure_less"] = True
        elif (sees := _SEES_CORRESPONDENCES.search(message)) and pending is not None:
            pending["visible_correspondences"], pending["correspondences"] = int(sees[1]), int(sees[2])
        elif message.startswith("=> Could not register") and pending is not None:
            pending["success"] = False
        elif message in DISCARD_REASONS:
            current["outcome"], current["finished_at"] = f"discarded: {DISCARD_REASONS[message]}", stamp
        elif message in {"Keeping successful reconstruction", "Keeping reconstruction due to interrupt"}:
            current["outcome"] = "kept" if message.startswith("Keeping successful") else "kept after interrupt"
            current["finished_at"], current["kept_index"] = stamp, kept
            kept += 1
        elif (elapsed_match := _ELAPSED.search(message)):
            elapsed = float(elapsed_match[1])

    for attempt in attempts:
        registered = [event["image_id"] for event in attempt["registrations"] if event["success"]]
        attempt["registered_image_ids"] = (attempt["initial_pair"]["image_ids"] if attempt["initial_pair"] else []) + registered
        attempt["failed_registrations"] = sum(not event["success"] for event in attempt["registrations"])
        attempt["duration_seconds"] = (attempt["finished_at"] - attempt["started_at"]).total_seconds() \
            if attempt["finished_at"] and attempt["started_at"] else None
        for key in ("started_at", "finished_at"):
            attempt[key] = attempt[key].isoformat() if attempt[key] else None
        for event in attempt["registrations"]:
            event["at"] = event["at"].isoformat() if event["at"] else None
    return {
        "reconstructions": attempts, "relaxations": relaxations, "warnings": other,
        "kept_count": kept, "elapsed_minutes": elapsed,
        "relaxation_constraints_known": exact_lines,
        "initial_constraints": {"init_min_num_inliers": inliers, "init_min_tri_angle": angle},
        "duration_seconds": (last_time - first_time).total_seconds() if first_time and last_time else None,
        "not_recorded": LOG_NOT_RECORDED,
    }


def match_log_to_models(log: dict[str, Any], models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Match kept log reconstructions to model folders by their registered image ids, never by position alone."""
    rows = []
    for model in models:
        ids = set(model["image_ids"].values())
        candidates = []
        for attempt in log["reconstructions"]:
            if attempt["kept_index"] is None:
                continue
            logged = set(attempt["registered_image_ids"])
            if ids and ids <= logged:
                candidates.append((attempt, sorted(logged - ids)))
        rows.append({
            "model_id": model["model_id"],
            "reconstructions": [attempt["index"] for attempt, _ in candidates],
            "registered_in_log_but_not_in_model": [missing for _, extra in candidates for missing in extra][:50],
            "kept_position": [attempt["kept_index"] for attempt, _ in candidates],
            "model_folder_matches_kept_position": [attempt["kept_index"] == int(model["model_id"])
                                                   for attempt, _ in candidates] if model["model_id"].isdigit() else None,
        })
    return rows


def database_names_and_cameras(root: Path, database: str | None) -> tuple[dict[int, str], dict[int, dict[str, Any]], str | None]:
    """Image names and initial camera parameters from the COLMAP database (read-only, immutable); empty if absent."""
    if not database:
        return {}, {}, None
    try:
        path = _inside(root, database)
    except SparseUnavailable:
        return {}, {}, None
    try:
        with connect_read_only(path) as connection:
            names = {int(i): str(n) for i, n in connection.execute("SELECT image_id, name FROM images")}
            cameras = {}
            for camera_id, model, width, height, params, prior in connection.execute(
                    "SELECT camera_id, model, width, height, params, prior_focal_length FROM cameras"):
                label, count = CAMERA_MODELS.get(int(model), (f"model id {model}", 0))
                values = list(struct.unpack(f"<{len(params) // 8}d", params)) if params else []
                cameras[int(camera_id)] = {"model": label, "width": width, "height": height, "params": values,
                                           "prior_focal_length": bool(prior)}
        return names, cameras, database
    except Exception:  # noqa: BLE001 - a missing or foreign database only removes the names, never breaks the view
        return {}, {}, None
