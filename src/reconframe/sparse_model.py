from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any, BinaryIO

from .errors import SparseModelError


CAMERA_MODELS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5), 4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12), 7: ("FOV", 5), 8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12),
    11: ("RAD_TAN_THIN_PRISM_FISHEYE", 16), 12: ("SIMPLE_DIVISION", 4),
    13: ("DIVISION", 5), 14: ("SIMPLE_FISHEYE", 3), 15: ("FISHEYE", 4),
    16: ("EUCM", 6), 17: ("EQUIRECTANGULAR", 2),
}
CAMERA_MODELS_BY_NAME = {name: count for name, count in CAMERA_MODELS.values()}


def _read(handle: BinaryIO, fmt: str) -> tuple[Any, ...]:
    size = struct.calcsize("<" + fmt)
    data = handle.read(size)
    if len(data) != size:
        raise SparseModelError("Unexpected end of COLMAP binary model")
    return struct.unpack("<" + fmt, data)


def _read_name(handle: BinaryIO) -> str:
    value = bytearray()
    while True:
        byte = handle.read(1)
        if not byte:
            raise SparseModelError("Unterminated image name in COLMAP binary model")
        if byte == b"\0":
            try:
                return value.decode("utf-8")
            except UnicodeDecodeError as error:
                raise SparseModelError("Image name is not valid UTF-8") from error
        value.extend(byte)


def _rotation(qvec: list[float]) -> list[list[float]]:
    norm = math.sqrt(sum(value * value for value in qvec))
    if not math.isfinite(norm) or norm == 0:
        raise SparseModelError("Sparse model contains an invalid camera quaternion")
    qw, qx, qy, qz = (value / norm for value in qvec)
    return [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ]


def pose_metadata(qvec: list[float], tvec: list[float]) -> tuple[list[float], list[list[float]]]:
    rotation = _rotation(qvec)
    center = [-sum(rotation[row][column] * tvec[row] for row in range(3)) for column in range(3)]
    world_to_camera = [rotation[row] + [tvec[row]] for row in range(3)] + [[0.0, 0.0, 0.0, 1.0]]
    return center, world_to_camera


def _data_lines(path: Path) -> list[str]:
    try:
        return [line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    except OSError as error:
        raise SparseModelError(f"Could not read sparse model file {path}: {error}") from error


def _read_text_model(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    cameras = []
    for line in _data_lines(path / "cameras.txt"):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 5:
            raise SparseModelError(f"Malformed camera record: {line!r}")
        cameras.append({"camera_id": int(fields[0]), "model": fields[1], "width": int(fields[2]), "height": int(fields[3]), "params": [float(v) for v in fields[4:]]})
    lines = _data_lines(path / "images.txt")
    images = []
    index = 0
    while index < len(lines):
        if not lines[index].strip():
            index += 1
            continue
        fields = lines[index].split(maxsplit=9)
        if len(fields) != 10 or index + 1 >= len(lines):
            raise SparseModelError(f"Malformed image record: {lines[index]!r}")
        observations = lines[index + 1].split()
        if len(observations) % 3:
            raise SparseModelError(f"Malformed image observations for {fields[9]!r}")
        images.append({"image_id": int(fields[0]), "qvec": [float(v) for v in fields[1:5]], "tvec": [float(v) for v in fields[5:8]], "camera_id": int(fields[8]), "name": fields[9], "points2D_count": len(observations) // 3})
        index += 2
    points = []
    for line in _data_lines(path / "points3D.txt"):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 8 or (len(fields) - 8) % 2:
            raise SparseModelError(f"Malformed 3D point record: {line!r}")
        tracks = [(int(fields[i]), int(fields[i + 1])) for i in range(8, len(fields), 2)]
        points.append({
            "point3D_id": int(fields[0]), "xyz": [float(value) for value in fields[1:4]],
            "rgb": [int(value) for value in fields[4:7]], "error": float(fields[7]), "track": tracks,
        })
    return cameras, images, points


def _read_binary_model(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    cameras = []
    with (path / "cameras.bin").open("rb") as handle:
        for _ in range(_read(handle, "Q")[0]):
            camera_id, model_id, width, height = _read(handle, "iiQQ")
            if model_id not in CAMERA_MODELS:
                raise SparseModelError(f"Unsupported COLMAP camera model ID: {model_id}")
            model, count = CAMERA_MODELS[model_id]
            cameras.append({"camera_id": camera_id, "model": model, "width": width, "height": height, "params": list(_read(handle, "d" * count))})
    images = []
    with (path / "images.bin").open("rb") as handle:
        for _ in range(_read(handle, "Q")[0]):
            values = _read(handle, "i7di")
            image_id, qvec, tvec, camera_id = values[0], list(values[1:5]), list(values[5:8]), values[8]
            name = _read_name(handle)
            count = _read(handle, "Q")[0]
            for _point in range(count):
                _read(handle, "ddq")
            images.append({"image_id": image_id, "qvec": qvec, "tvec": tvec, "camera_id": camera_id, "name": name, "points2D_count": count})
    points = []
    with (path / "points3D.bin").open("rb") as handle:
        for _ in range(_read(handle, "Q")[0]):
            values = _read(handle, "Q3d3Bd")
            count = _read(handle, "Q")[0]
            tracks = [tuple(_read(handle, "ii")) for _track in range(count)]
            points.append({
                "point3D_id": values[0], "xyz": list(values[1:4]), "rgb": list(values[4:7]),
                "error": values[-1], "track": tracks,
            })
    return cameras, images, points


def read_model_geometry(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Read canonical COLMAP geometry without changing the model on disk."""
    binary = [path / name for name in ("cameras.bin", "images.bin", "points3D.bin")]
    text = [path / name for name in ("cameras.txt", "images.txt", "points3D.txt")]
    try:
        if all(item.is_file() for item in binary):
            return _read_binary_model(path)
        if all(item.is_file() for item in text):
            return _read_text_model(path)
        raise SparseModelError(f"Sparse model {path.name!r} is incomplete or unreadable")
    except (OSError, ValueError, struct.error) as error:
        raise SparseModelError(f"Could not parse sparse model {path.name!r}: {error}") from error


def analyze_model(model_id: str, path: Path, input_names: set[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    binary = [path / name for name in ("cameras.bin", "images.bin", "points3D.bin")]
    text = [path / name for name in ("cameras.txt", "images.txt", "points3D.txt")]
    try:
        if all(item.is_file() for item in binary):
            cameras, images, points = _read_binary_model(path)
            model_format = "binary"
        elif all(item.is_file() for item in text):
            cameras, images, points = _read_text_model(path)
            model_format = "text"
        else:
            raise SparseModelError(f"Sparse model {model_id!r} is incomplete or unreadable")
    except (OSError, ValueError, struct.error) as error:
        raise SparseModelError(f"Could not parse sparse model {model_id!r}: {error}") from error
    if not images:
        raise SparseModelError(f"Sparse model {model_id!r} has zero registered images")
    camera_map = {int(camera["camera_id"]): camera for camera in cameras}
    if len(camera_map) != len(cameras):
        raise SparseModelError(f"Sparse model {model_id!r} repeats camera IDs")
    for camera in cameras:
        expected_params = CAMERA_MODELS_BY_NAME.get(camera["model"])
        if expected_params is None or len(camera["params"]) != expected_params:
            raise SparseModelError(f"Sparse model {model_id!r} contains an invalid camera model or parameter count")
        if camera["width"] <= 0 or camera["height"] <= 0 or not all(math.isfinite(value) for value in camera["params"]):
            raise SparseModelError(f"Sparse model {model_id!r} contains invalid camera intrinsics")
    image_map = {int(image["image_id"]): image for image in images}
    names = [image["name"] for image in images]
    if len(image_map) != len(images) or len(set(names)) != len(names):
        raise SparseModelError(f"Sparse model {model_id!r} repeats image IDs or names")
    unknown = sorted(set(names) - input_names)
    if unknown:
        raise SparseModelError(f"Sparse model {model_id!r} contains images outside the run: {unknown}")
    if not points:
        raise SparseModelError(f"Sparse model {model_id!r} contains zero sparse 3D points")
    if len({point["point3D_id"] for point in points}) != len(points):
        raise SparseModelError(f"Sparse model {model_id!r} repeats 3D point IDs")
    observations_per_image = {image_id: 0 for image_id in image_map}
    total_observations = 0
    weighted_error = 0.0
    for point in points:
        if (
            not math.isfinite(point["error"]) or point["error"] < 0 or not point["track"]
            or len(point.get("xyz", [])) != 3 or not all(math.isfinite(value) for value in point["xyz"])
            or len(point.get("rgb", [])) != 3 or any(value < 0 or value > 255 for value in point["rgb"])
        ):
            raise SparseModelError(f"Sparse model {model_id!r} contains a malformed 3D point")
        for image_id, point2d_index in point["track"]:
            image = image_map.get(image_id)
            if image is None or point2d_index < 0 or point2d_index >= image["points2D_count"]:
                raise SparseModelError(f"Sparse model {model_id!r} contains an invalid point track")
            observations_per_image[image_id] += 1
        total_observations += len(point["track"])
        weighted_error += point["error"] * len(point["track"])
    poses = []
    for image in sorted(images, key=lambda item: item["name"]):
        camera = camera_map.get(image["camera_id"])
        if camera is None:
            raise SparseModelError(f"Image {image['name']!r} references missing camera {image['camera_id']}")
        center, matrix = pose_metadata(image["qvec"], image["tvec"])
        poses.append({
            "image_id": image["image_id"], "image_name": image["name"], "camera_id": image["camera_id"],
            "qvec": image["qvec"], "tvec": image["tvec"], "camera_center": center,
            "world_to_camera_4x4": matrix, "observation_count": observations_per_image[image["image_id"]],
            "camera": camera,
        })
    registered = sorted(names)
    diagnostics = {
        "model_id": str(model_id), "format": model_format, "registered_image_count": len(images),
        "unregistered_image_count": len(input_names - set(names)), "registration_percent": 100.0 * len(images) / len(input_names),
        "registered_images": registered, "unregistered_images": sorted(input_names - set(names)),
        "camera_count": len(cameras), "cameras": sorted(cameras, key=lambda item: item["camera_id"]),
        "sparse_point_count": len(points), "total_observations": total_observations,
        "mean_track_length": total_observations / len(points) if points else 0.0,
        "mean_reprojection_error": weighted_error / total_observations if total_observations else 0.0,
        "reprojection_error_aggregation": "COLMAP per-point error weighted by track length",
        "per_image_observations": [{"image_name": pose["image_name"], "observation_count": pose["observation_count"]} for pose in poses],
    }
    return diagnostics, poses


def component_directories(root: Path) -> list[Path]:
    if not root.is_dir():
        raise SparseModelError(f"Sparse output directory is missing: {root}")
    result = [path for path in root.iterdir() if path.is_dir()]
    return sorted(result, key=lambda path: (not path.name.isdigit(), int(path.name) if path.name.isdigit() else path.name))


def analyze_sparse_root(root: Path, input_names: set[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    directories = component_directories(root)
    if not directories:
        raise SparseModelError(f"Mapper produced zero sparse models under {root}")
    models, pose_models = [], {}
    for directory in directories:
        diagnostics, poses = analyze_model(directory.name, directory, input_names)
        models.append(diagnostics)
        pose_models[directory.name] = poses
    sparse = {"schema_version": 1, "input_image_count": len(input_names), "model_count": len(models), "models": models}
    poses = {
        "schema_version": 1,
        "convention": "COLMAP world-to-camera: x_camera = R(qvec) * x_world + tvec; camera_center = -R^T * tvec.",
        "matrix_convention": "world_to_camera_4x4 is row-major and maps homogeneous world coordinates to camera coordinates.",
        "selected_model": None,
        "models": pose_models,
    }
    return sparse, poses
