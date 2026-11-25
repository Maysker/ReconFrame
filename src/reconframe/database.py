from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from .config import ReconstructionConfig
from .errors import DatabaseValidationError


CAMERA_MODEL_IDS = {
    "SIMPLE_PINHOLE": 0,
    "PINHOLE": 1,
    "SIMPLE_RADIAL": 2,
    "RADIAL": 3,
    "OPENCV": 4,
    "OPENCV_FISHEYE": 5,
    "FULL_OPENCV": 6,
    "FOV": 7,
    "SIMPLE_RADIAL_FISHEYE": 8,
    "RADIAL_FISHEYE": 9,
    "THIN_PRISM_FISHEYE": 10,
}

MAX_IMAGE_ID = 2**31 - 1


def image_ids_to_pair_id(image_id1: int, image_id2: int) -> int:
    if image_id1 == image_id2 or min(image_id1, image_id2) <= 0:
        raise ValueError("A COLMAP pair requires two distinct positive image IDs")
    low, high = sorted((image_id1, image_id2))
    return low * MAX_IMAGE_ID + high


def pair_id_to_image_ids(pair_id: int) -> tuple[int, int]:
    image_id2 = pair_id % MAX_IMAGE_ID
    image_id1 = (pair_id - image_id2) // MAX_IMAGE_ID
    return image_id1, image_id2


def _connect_read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.absolute().as_uri()}?mode=ro", uri=True)


def copy_database_snapshot(source: Path, destination: Path) -> None:
    """Create a consistent standalone SQLite snapshot without relying on WAL sidecars."""
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite database snapshot: {destination}")
    source_connection: sqlite3.Connection | None = None
    destination_connection: sqlite3.Connection | None = None
    try:
        source_connection = _connect_read_only(source)
        destination_connection = sqlite3.connect(destination)
        source_connection.backup(destination_connection)
        destination_connection.execute("PRAGMA journal_mode=DELETE")
        destination_connection.commit()
    except BaseException:
        if destination_connection is not None:
            destination_connection.close()
            destination_connection = None
        destination.unlink(missing_ok=True)
        raise
    finally:
        if destination_connection is not None:
            destination_connection.close()
        if source_connection is not None:
            source_connection.close()


def promote_database(source: Path, destination: Path) -> None:
    """Atomically replace a canonical database after refusing non-empty canonical WAL state."""
    wal = Path(str(destination) + "-wal")
    shm = Path(str(destination) + "-shm")
    if wal.exists() and wal.stat().st_size:
        raise DatabaseValidationError(f"Canonical database has uncheckpointed WAL data: {wal}")
    wal.unlink(missing_ok=True)
    shm.unlink(missing_ok=True)
    os.replace(source, destination)


def validate_feature_database(
    database_path: Path,
    input_manifest: dict[str, Any],
    config: ReconstructionConfig,
) -> dict[str, Any]:
    if not database_path.is_file():
        raise DatabaseValidationError(f"COLMAP database is missing: {database_path}")
    try:
        connection = _connect_read_only(database_path)
        cameras = connection.execute("SELECT camera_id, model, width, height FROM cameras").fetchall()
        images = connection.execute("SELECT image_id, name, camera_id FROM images ORDER BY name").fetchall()
        keypoints = dict(connection.execute("SELECT image_id, rows FROM keypoints").fetchall())
        descriptors = dict(connection.execute("SELECT image_id, rows FROM descriptors").fetchall())
    except sqlite3.Error as error:
        raise DatabaseValidationError(f"Could not read COLMAP database: {error}") from error
    finally:
        if "connection" in locals():
            connection.close()

    expected_images = {record["relative_path"]: record for record in input_manifest["images"]}
    actual_images = {name: (image_id, camera_id) for image_id, name, camera_id in images}
    if set(actual_images) != set(expected_images):
        missing = sorted(set(expected_images) - set(actual_images))
        extra = sorted(set(actual_images) - set(expected_images))
        raise DatabaseValidationError(f"Database image set differs from manifest; missing={missing}, extra={extra}")
    camera_records = {camera_id: (model, width, height) for camera_id, model, width, height in cameras}
    expected_model = CAMERA_MODEL_IDS[config.camera.model]
    group_to_camera: dict[str, set[int]] = {}
    failures: list[str] = []
    total_keypoints = 0
    for name, expected in sorted(expected_images.items()):
        image_id, camera_id = actual_images[name]
        camera = camera_records.get(camera_id)
        if camera is None:
            failures.append(f"{name}: missing camera record {camera_id}")
            continue
        model, width, height = camera
        if model != expected_model:
            failures.append(f"{name}: camera model id {model}, expected {expected_model} ({config.camera.model})")
        if (width, height) != (expected["width"], expected["height"]):
            failures.append(
                f"{name}: database dimensions {width}x{height}, expected {expected['width']}x{expected['height']}"
            )
        group_to_camera.setdefault(expected["camera_group"], set()).add(camera_id)
        point_count = int(keypoints.get(image_id, 0))
        descriptor_count = int(descriptors.get(image_id, 0))
        if point_count <= 0:
            failures.append(f"{name}: no keypoints")
        if descriptor_count <= 0:
            failures.append(f"{name}: no descriptors")
        if point_count != descriptor_count:
            failures.append(f"{name}: keypoint/descriptor count differs ({point_count}/{descriptor_count})")
        total_keypoints += point_count
    for group, camera_ids in group_to_camera.items():
        if len(camera_ids) != 1:
            failures.append(f"Camera group {group} maps to multiple COLMAP cameras: {sorted(camera_ids)}")
    assigned_ids = {next(iter(ids)) for ids in group_to_camera.values() if len(ids) == 1}
    if len(assigned_ids) != len(group_to_camera):
        failures.append("Distinct audit camera groups do not map to distinct COLMAP cameras")
    unused_cameras = sorted(set(camera_records) - assigned_ids)
    if unused_cameras:
        failures.append(f"Database contains unused camera records: {unused_cameras}")
    if failures:
        raise DatabaseValidationError("COLMAP database validation failed:\n- " + "\n- ".join(failures))
    return {
        "image_count": len(actual_images),
        "camera_count": len(camera_records),
        "total_keypoints": total_keypoints,
        "camera_group_mapping": {
            group: next(iter(camera_ids)) for group, camera_ids in sorted(group_to_camera.items())
        },
    }


def validate_matching_database(
    database_path: Path,
    input_manifest: dict[str, Any],
    config: ReconstructionConfig,
) -> dict[str, Any]:
    feature_summary = validate_feature_database(database_path, input_manifest, config)
    try:
        connection = _connect_read_only(database_path)
        images = connection.execute("SELECT image_id, name FROM images ORDER BY image_id").fetchall()
        raw_records = connection.execute(
            "SELECT pair_id, rows, cols, length(data) FROM matches ORDER BY pair_id"
        ).fetchall()
        verified_records = connection.execute(
            "SELECT pair_id, rows, cols, length(data) FROM two_view_geometries ORDER BY pair_id"
        ).fetchall()
        integrity_results = [row[0] for row in connection.execute("PRAGMA quick_check").fetchall()]
    except sqlite3.Error as error:
        raise DatabaseValidationError(f"Could not validate COLMAP matching tables: {error}") from error
    finally:
        if "connection" in locals():
            connection.close()

    image_names = {int(image_id): name for image_id, name in images}
    valid_ids = set(image_names)
    failures: list[str] = []
    if integrity_results != ["ok"]:
        failures.append("SQLite quick_check failed: " + "; ".join(integrity_results))

    def analyze_records(
        records: list[tuple[int, int, int, int | None]], label: str
    ) -> tuple[dict[int, tuple[int, int, int]], int]:
        nonempty: dict[int, tuple[int, int, int]] = {}
        total = 0
        for pair_id, rows, cols, byte_count in records:
            image_id1, image_id2 = pair_id_to_image_ids(int(pair_id))
            if image_id1 not in valid_ids or image_id2 not in valid_ids or image_id1 == image_id2:
                failures.append(
                    f"{label} pair {pair_id} refers to invalid image IDs ({image_id1}, {image_id2})"
                )
            if int(rows) < 0:
                failures.append(f"{label} pair {pair_id} has negative row count {rows}")
                continue
            if int(rows) == 0:
                continue
            if int(cols) != 2:
                failures.append(f"{label} pair {pair_id} has {cols} columns; expected 2")
            expected_bytes = int(rows) * 2 * 4
            if byte_count != expected_bytes:
                failures.append(
                    f"{label} pair {pair_id} stores {byte_count} bytes; expected {expected_bytes}"
                )
            nonempty[int(pair_id)] = (image_id1, image_id2, int(rows))
            total += int(rows)
        return nonempty, total

    raw_pairs, total_raw = analyze_records(raw_records, "Raw match")
    verified_pairs, total_verified = analyze_records(verified_records, "Verified geometry")
    if not raw_pairs:
        failures.append("No non-empty raw match records exist")
    if not verified_pairs:
        failures.append("No non-empty geometrically verified two-view records exist")
    missing_raw = sorted(set(verified_pairs) - set(raw_pairs))
    if missing_raw:
        failures.append(f"Verified pair IDs are missing corresponding raw matches: {missing_raw}")

    connectivity: dict[int, dict[str, Any]] = {
        image_id: {
            "image_id": image_id,
            "name": name,
            "raw_matched_neighbors": set(),
            "verified_neighbors": set(),
            "raw_correspondences": 0,
            "verified_inliers": 0,
        }
        for image_id, name in image_names.items()
    }
    for _pair_id, (image_id1, image_id2, count) in raw_pairs.items():
        connectivity[image_id1]["raw_matched_neighbors"].add(image_id2)
        connectivity[image_id2]["raw_matched_neighbors"].add(image_id1)
        connectivity[image_id1]["raw_correspondences"] += count
        connectivity[image_id2]["raw_correspondences"] += count
    for _pair_id, (image_id1, image_id2, count) in verified_pairs.items():
        connectivity[image_id1]["verified_neighbors"].add(image_id2)
        connectivity[image_id2]["verified_neighbors"].add(image_id1)
        connectivity[image_id1]["verified_inliers"] += count
        connectivity[image_id2]["verified_inliers"] += count
    if failures:
        raise DatabaseValidationError("COLMAP matching validation failed:\n- " + "\n- ".join(failures))

    per_image = []
    for image_id in sorted(connectivity):
        item = connectivity[image_id]
        raw_neighbors = sorted(item.pop("raw_matched_neighbors"))
        verified_neighbors = sorted(item.pop("verified_neighbors"))
        per_image.append(
            {
                **item,
                "raw_matched_image_count": len(raw_neighbors),
                "verified_image_count": len(verified_neighbors),
                "raw_matched_image_ids": raw_neighbors,
                "verified_image_ids": verified_neighbors,
            }
        )
    image_count = feature_summary["image_count"]
    return {
        "strategy": config.matching.strategy,
        "image_count": image_count,
        "maximum_possible_pair_count": image_count * (image_count - 1) // 2,
        "raw_matched_pair_count": len(raw_pairs),
        "geometrically_verified_pair_count": len(verified_pairs),
        "total_raw_correspondences": total_raw,
        "total_verified_inliers": total_verified,
        "sqlite_integrity": "ok",
        "per_image_connectivity": per_image,
    }
