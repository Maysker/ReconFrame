"""Read-only feature and matching diagnostics computed from a run's COLMAP database (COLMAP 4.2.0 schema).

Only integer columns are read (`rows`, `cols`, `config`, ids); descriptor and match blobs are never loaded. The
database is opened with SQLite `mode=ro&immutable=1`, so nothing is written next to it.

Storage semantics (COLMAP 4.2.0, src/colmap/controllers/feature_matching_utils.cc): for every pair it processes,
COLMAP writes one `matches` record and one `two_view_geometries` record. Raw matches with fewer than
`TwoViewGeometry.min_num_inliers` entries are stored empty (rows = 0), and a geometry with fewer inliers is stored as
the default UNDEFINED configuration with rows = 0. A pair without records was not processed, or its records were not
kept; its absence is not evidence that the photos share no features.
"""
from __future__ import annotations

import sqlite3
import statistics
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any

PAIR_ID_FACTOR = 2**31 - 1                       # COLMAP kMaxNumImages (src/colmap/util/types.h)
DEFAULT_MIN_NUM_INLIERS = 15                     # TwoViewGeometryOptions::min_num_inliers in COLMAP 4.2.0
CONFIG_LABELS = {0: "UNDEFINED", 1: "DEGENERATE", 2: "CALIBRATED", 3: "UNCALIBRATED", 4: "PLANAR", 5: "PANORAMIC",
                 6: "PLANAR_OR_PANORAMIC", 7: "WATERMARK", 8: "MULTIPLE", 9: "CALIBRATED_RIG"}
MATRIX_IMAGE_LIMIT = 400                         # connectivity matrix only for runs up to this many images
TUKEY_MINIMUM_IMAGES = 8                         # relative-outlier hypotheses need a minimum sample
PAGE_LIMIT = 500

_cache: dict[tuple[str, int, int, int | None], dict[str, Any]] = {}
_cache_lock = threading.Lock()


class DatabaseUnavailable(Exception):
    pass


def connect_read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True)


def _split(pair_id: int) -> tuple[int, int]:
    second = pair_id % PAIR_ID_FACTOR
    return (pair_id - second) // PAIR_ID_FACTOR, second


def config_label(value: int | None) -> str | None:
    return None if value is None else CONFIG_LABELS.get(int(value), f"unknown ({value})")


def min_num_inliers(argv: list[str] | None) -> dict[str, Any]:
    """The threshold below which COLMAP stores matches and geometries empty, with where the value comes from."""
    argv = argv or []
    for index, item in enumerate(argv):
        if item == "--TwoViewGeometry.min_num_inliers" and index + 1 < len(argv):
            return {"value": int(argv[index + 1]), "origin": "recorded matcher argv"}
        if item.startswith("--TwoViewGeometry.min_num_inliers="):
            return {"value": int(item.split("=", 1)[1]), "origin": "recorded matcher argv"}
    if not argv:
        return {"value": DEFAULT_MIN_NUM_INLIERS, "origin": "COLMAP 4.2.0 default; no matcher argv recorded"}
    return {"value": DEFAULT_MIN_NUM_INLIERS, "origin": "COLMAP 4.2.0 default (the recorded argv does not set it)"}


def _quartiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    q1, median, q3 = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else (values[0],) * 3
    return {"min": min(values), "q1": q1, "median": median, "q3": q3, "max": max(values), "count": len(values)}


def _tukey_low(values: dict[Any, float], label: str, method_source: str) -> dict[str, Any]:
    """Items below Q1 - 1.5 IQR of this run (Tukey). A relative hypothesis, never an absolute quality threshold."""
    method = "Tukey lower fence Q1 − 1.5·IQR within this run"
    if len(values) < TUKEY_MINIMUM_IMAGES:
        return {"label": label, "computed": False, "reason": f"fewer than {TUKEY_MINIMUM_IMAGES} values",
                "method": method, "source": method_source, "images": []}
    stats = _quartiles(list(values.values()))
    if stats["q3"] == stats["q1"]:
        # With no spread (e.g. degree 2 everywhere in a sequential chain) the fence flags anything below the common
        # value; that reflects the matching design, not a comparison between photos.
        return {"label": label, "computed": False, "reason": "interquartile range is zero; the comparison is not meaningful",
                "method": method, "source": method_source, "images": []}
    fence = stats["q1"] - 1.5 * (stats["q3"] - stats["q1"])
    return {"label": label, "computed": True, "fence": fence, "method": method, "source": method_source,
            "images": sorted((item for item, value in values.items() if value < fence), key=lambda item: values[item])}


def _bridges(nodes: list[int], edges: dict[int, set[int]]) -> tuple[list[tuple[int, int, int, int]], dict[int, int]]:
    """Bridges of an undirected graph (iterative Tarjan) with the sizes of both sides, and a component id per node."""
    index: dict[int, int] = {}
    low: dict[int, int] = {}
    subtree: dict[int, int] = {}
    component: dict[int, int] = {}
    component_size: dict[int, int] = {}
    found: list[tuple[int, int, int]] = []
    counter = 0
    for start in nodes:
        if start in index:
            continue
        comp_id = len(component_size)
        members = 0
        stack = [(start, -1, iter(sorted(edges.get(start, ()))))]
        index[start] = low[start] = counter
        counter += 1
        subtree[start] = 1
        component[start] = comp_id
        members += 1
        while stack:
            node, parent, neighbours = stack[-1]
            advanced = False
            for neighbour in neighbours:
                if neighbour == parent:
                    continue
                if neighbour in index:
                    low[node] = min(low[node], index[neighbour])
                    continue
                index[neighbour] = low[neighbour] = counter
                counter += 1
                subtree[neighbour] = 1
                component[neighbour] = comp_id
                members += 1
                stack.append((neighbour, node, iter(sorted(edges.get(neighbour, ())))))
                advanced = True
                break
            if not advanced:
                stack.pop()
                if parent != -1:
                    low[parent] = min(low[parent], low[node])
                    subtree[parent] += subtree[node]
                    if low[node] > index[parent]:
                        found.append((parent, node, subtree[node]))
        component_size[comp_id] = members
    return [(a, b, side, component_size[component[a]] - side) for a, b, side in found], component


def _report(root: Path, database: str, matcher_argv: list[str] | None) -> dict[str, Any]:
    """The full report including pair rows, cached by database path, size, mtime and WAL size."""
    path = (root / database).resolve()
    if not path.is_file() or root.resolve() not in path.parents:
        raise DatabaseUnavailable(f"COLMAP database not available: {database}")
    stat = path.stat()
    wal = path.with_name(path.name + "-wal")
    wal_size = wal.stat().st_size if wal.is_file() else None
    key = (str(path), stat.st_size, stat.st_mtime_ns, wal_size)
    with _cache_lock:
        cached = _cache.get(key)
    if cached is not None:
        return cached
    try:
        with connect_read_only(path) as connection:
            images = connection.execute("SELECT image_id, name, camera_id FROM images ORDER BY name").fetchall()
            keypoints = dict(connection.execute("SELECT image_id, rows FROM keypoints").fetchall())
            descriptors = dict(connection.execute("SELECT image_id, rows FROM descriptors").fetchall())
            matches = dict(connection.execute("SELECT pair_id, rows FROM matches").fetchall())
            geometries = {pair_id: (rows, config) for pair_id, rows, config in
                          connection.execute("SELECT pair_id, rows, config FROM two_view_geometries").fetchall()}
    except sqlite3.Error as error:
        raise DatabaseUnavailable(f"COLMAP database could not be read: {error}") from error
    report = _build(database, stat.st_size, wal_size, images, keypoints, descriptors, matches, geometries, matcher_argv)
    with _cache_lock:
        if len(_cache) > 16:
            _cache.clear()
        _cache[key] = report
    return report


def database_report(root: Path, database: str, matcher_argv: list[str] | None, stored: dict[str, Any] | None) -> dict[str, Any]:
    return _with_consistency(_report(root, database, matcher_argv), stored)


def _build(database: str, size: int, wal_size: int | None, images: list[tuple[int, str, int]], keypoints: dict[int, int],
           descriptors: dict[int, int], matches: dict[int, int], geometries: dict[int, tuple[int, int]],
           matcher_argv: list[str] | None) -> dict[str, Any]:
    names = {image_id: name for image_id, name, _camera in images}
    order = [image_id for image_id, _name, _camera in images]
    threshold = min_num_inliers(matcher_argv)
    hypotheses: list[dict[str, Any]] = []

    # Features (keypoints / descriptors tables).
    feature_rows = [[name, camera, keypoints.get(image_id), descriptors.get(image_id)] for image_id, name, camera in images]
    kp_values = {image_id: float(keypoints[image_id]) for image_id in order if keypoints.get(image_id) is not None}
    features = {
        "image_count": len(images),
        "images_without_keypoint_record": [names[i] for i in order if i not in keypoints],
        "images_with_zero_keypoints": [names[i] for i in order if keypoints.get(i) == 0],
        "images_without_descriptor_record": [names[i] for i in order if i not in descriptors],
        "keypoint_descriptor_count_mismatch": [names[i] for i in order if i in keypoints and i in descriptors
                                               and keypoints[i] != descriptors[i]],
        "total_keypoints": sum(keypoints.get(i, 0) for i in order),
        "keypoints_distribution": _quartiles(list(kp_values.values())),
        "per_image": feature_rows,
    }
    low_kp = _tukey_low(kp_values, "Keypoint count low relative to the other images", f"{database}: keypoints.rows")
    hypotheses.append(low_kp | {"images": [names[i] for i in low_kp["images"]]})

    # Matching (matches / two_view_geometries tables).
    image_ids = set(names)
    raw_nonempty: dict[int, int] = {}
    verified: dict[int, tuple[int, int]] = {}
    config_all: dict[str, int] = defaultdict(int)
    config_verified: dict[str, int] = defaultdict(int)
    invalid_pairs = 0
    processed_per_image: dict[int, int] = defaultdict(int)
    for pair_id, rows in matches.items():
        a, b = _split(int(pair_id))
        if a not in image_ids or b not in image_ids:
            invalid_pairs += 1
            continue
        processed_per_image[a] += 1
        processed_per_image[b] += 1
        if rows > 0:
            raw_nonempty[pair_id] = rows
    for pair_id, (rows, config) in geometries.items():
        a, b = _split(int(pair_id))
        if a not in image_ids or b not in image_ids:
            invalid_pairs += 1
            continue
        config_all[config_label(config)] += 1
        if rows > 0:
            verified[pair_id] = (rows, config)
            config_verified[config_label(config)] += 1
    possible = len(images) * (len(images) - 1) // 2
    matching = {
        "possible_pairs": possible,
        "pairs_with_match_record": len(matches),
        "pairs_with_geometry_record": len(geometries),
        "pairs_with_raw_matches": len(raw_nonempty),
        "pairs_with_raw_matches_below_threshold": sum(1 for rows in matches.values() if rows == 0),
        "pairs_geometrically_verified": len(verified),
        "pairs_with_geometry_below_threshold": sum(1 for rows, _config in geometries.values() if rows == 0),
        "pairs_without_records": possible - len(set(matches) | set(geometries)),
        "geometry_without_match_record": len(set(geometries) - set(matches)),
        "invalid_pair_records": invalid_pairs,
        "total_raw_correspondences": sum(raw_nonempty.values()),
        "total_verified_inliers": sum(rows for rows, _config in verified.values()),
        "configurations_all_records": dict(sorted(config_all.items())),
        "configurations_verified": dict(sorted(config_verified.items())),
        "min_num_inliers": threshold,
    }

    # Image graph over geometrically verified pairs.
    edges: dict[int, set[int]] = defaultdict(set)
    raw_neighbours: dict[int, set[int]] = defaultdict(set)
    inliers: dict[int, int] = defaultdict(int)
    raw_sum: dict[int, int] = defaultdict(int)
    for pair_id, rows in raw_nonempty.items():
        a, b = _split(int(pair_id))
        raw_neighbours[a].add(b); raw_neighbours[b].add(a)
        raw_sum[a] += rows; raw_sum[b] += rows
    for pair_id, (rows, _config) in verified.items():
        a, b = _split(int(pair_id))
        edges[a].add(b); edges[b].add(a)
        inliers[a] += rows; inliers[b] += rows
    bridges, component = _bridges(order, edges)
    components: dict[int, list[int]] = defaultdict(list)
    for image_id in order:
        components[component[image_id]].append(image_id)
    ranked = sorted(components.values(), key=lambda members: (-len(members), names[members[0]]))
    component_rank = {image_id: rank + 1 for rank, members in enumerate(ranked) for image_id in members}
    per_image = [[names[i], component_rank[i], processed_per_image.get(i, 0), len(raw_neighbours.get(i, ())),
                  len(edges.get(i, ())), raw_sum.get(i, 0), inliers.get(i, 0)] for i in order]
    graph = {
        "component_count": len(ranked),
        "components": [{"rank": rank + 1, "size": len(members), "images": [names[i] for i in members]}
                       for rank, members in enumerate(ranked)],
        "isolated_images": [names[i] for i in order if not edges.get(i)],
        "isolated_without_records": [names[i] for i in order if not edges.get(i) and not processed_per_image.get(i)],
        "bridges": sorted(({"images": [names[a], names[b]], "verified_inliers": verified[_pair(a, b)][0],
                            "configuration": config_label(verified[_pair(a, b)][1]),
                            "raw_matches": matches.get(_pair(a, b)), "sides": sorted((side_a, side_b))}
                           for a, b, side_b, side_a in bridges), key=lambda item: item["verified_inliers"]),
        "per_image": per_image,
    }
    degree = {i: float(len(edges.get(i, ()))) for i in order}
    inlier_values = {i: float(inliers.get(i, 0)) for i in order}
    for values, label, source in ((degree, "Verified-pair count low relative to the other images",
                                   f"{database}: two_view_geometries.rows > 0 per image"),
                                  (inlier_values, "Verified inliers low relative to the other images",
                                   f"{database}: sum of two_view_geometries.rows per image")):
        hypothesis = _tukey_low(values, label, source)
        hypotheses.append(hypothesis | {"images": [names[i] for i in hypothesis["images"]]})

    pair_inliers = {pair_id: float(rows) for pair_id, (rows, _config) in verified.items()}
    pair_hypothesis = _tukey_low(pair_inliers, "Verified inliers of a pair low relative to the other verified pairs",
                                 f"{database}: two_view_geometries.rows > 0")
    hypotheses.append(pair_hypothesis | {"images": [], "pairs": [
        {"images": [names[_split(int(pair_id))[0]], names[_split(int(pair_id))[1]]], "verified_inliers": verified[pair_id][0],
         "configuration": config_label(verified[pair_id][1])} for pair_id in pair_hypothesis["images"]]})

    matrix = None
    if len(order) <= MATRIX_IMAGE_LIMIT:
        position = {image_id: index for index, image_id in enumerate(order)}
        cells = []
        for pair_id, rows in matches.items():
            a, b = _split(int(pair_id))
            if a in position and b in position:
                geometry = geometries.get(pair_id, (None, None))
                cells.append([position[a], position[b], rows, geometry[0], geometry[1]])
        matrix = {"images": [names[i] for i in order], "cells": cells,
                  "cell": ["row index", "column index", "matches.rows", "two_view_geometries.rows", "config"]}

    return {"database": database, "size_bytes": size, "wal_size_bytes": wal_size, "features": features,
            "matching": matching, "graph": graph, "hypotheses": hypotheses, "matrix": matrix,
            "names": names, "pairs": _pair_rows(names, matches, geometries)}


def _pair(a: int, b: int) -> int:
    low, high = sorted((a, b))
    return low * PAIR_ID_FACTOR + high


def _pair_rows(names: dict[int, str], matches: dict[int, int], geometries: dict[int, tuple[int, int]]) -> list[list[Any]]:
    rows = []
    for pair_id in set(matches) | set(geometries):
        a, b = _split(int(pair_id))
        if a in names and b in names:
            geometry = geometries.get(pair_id)
            rows.append([a, b, matches.get(pair_id), geometry[0] if geometry else None, geometry[1] if geometry else None])
    return rows


def _with_consistency(report: dict[str, Any], stored: dict[str, Any] | None) -> dict[str, Any]:
    """Compare the database with the diagnostics ReconFrame stored when matching finished."""
    result = {key: value for key, value in report.items() if key not in {"names", "pairs"}}
    if not stored:
        result["consistency"] = None
        return result
    m = report["matching"]
    checks = [("Pairs with raw matches", "raw_matched_pair_count", m["pairs_with_raw_matches"]),
              ("Geometrically verified pairs", "geometrically_verified_pair_count", m["pairs_geometrically_verified"]),
              ("Raw correspondences", "total_raw_correspondences", m["total_raw_correspondences"]),
              ("Verified inliers", "total_verified_inliers", m["total_verified_inliers"]),
              ("Images", "image_count", report["features"]["image_count"])]
    rows = [{"label": label, "stored": stored.get(key), "database": value,
             "equal": stored.get(key) == value if key in stored else None} for label, key, value in checks]
    stored_degree = {item.get("name"): item.get("verified_image_count") for item in stored.get("per_image_connectivity", [])}
    database_degree = {row[0]: row[4] for row in report["graph"]["per_image"]}
    differing = sorted(name for name in database_degree if name in stored_degree and stored_degree[name] != database_degree[name])
    rows.append({"label": "Verified-pair count per image", "stored": len(stored_degree), "database": len(database_degree),
                 "equal": not differing and set(stored_degree) == set(database_degree) if stored_degree else None,
                 "differing_images": differing})
    result["consistency"] = rows
    return result


def pairs_page(root: Path, database: str, matcher_argv: list[str] | None, *, offset: int = 0, limit: int = 100,
               sort: str = "verified_asc", image: str | None = None) -> dict[str, Any]:
    report = _report(root, database, matcher_argv)
    names = report["names"]
    rows = report["pairs"]
    if image:
        rows = [row for row in rows if names[row[0]] == image or names[row[1]] == image]
    keys = {
        "verified_asc": lambda row: (row[3] if row[3] is not None else -1, names[row[0]], names[row[1]]),
        "verified_desc": lambda row: (-(row[3] or 0), names[row[0]], names[row[1]]),
        "raw_desc": lambda row: (-(row[2] or 0), names[row[0]], names[row[1]]),
        "name": lambda row: (names[row[0]], names[row[1]]),
    }
    if sort not in keys:
        raise ValueError(f"Unknown sort: {sort}")
    ordered = sorted(rows, key=keys[sort])
    limit = max(1, min(int(limit), PAGE_LIMIT))
    offset = max(0, int(offset))
    page = ordered[offset:offset + limit]
    return {"total": len(ordered), "offset": offset, "limit": limit, "sort": sort, "image": image,
            "source": f"{database}: matches.rows, two_view_geometries.rows, two_view_geometries.config",
            "columns": ["Image 1", "Image 2", "Raw matches (matches.rows)", "Verified inliers (two_view_geometries.rows)",
                        "Configuration", "Verified / raw"],
            "rows": [[names[a], names[b], raw, verified_rows, config_label(config),
                      round(verified_rows / raw, 4) if raw and verified_rows is not None else None]
                     for a, b, raw, verified_rows, config in page]}
