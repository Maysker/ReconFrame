"""Read-only Pipeline Inspector: what a run stored for each stage, with the source of every value.

Nothing here runs COLMAP or writes into a run. Values come from the run's own files (run.json, state, config,
diagnostics, logs/commands.json, COLMAP logs, and the COLMAP database opened read-only). A value that a run did not
store is reported as not recorded, never estimated.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .error_report import STAGE_COMMANDS, STAGE_LABELS, _allowed_log
from .errors import WorkspaceError
from .matching_diagnostics import DatabaseUnavailable, database_report
from .sparse_diagnostics import (SparseUnavailable, database_names_and_cameras, image_detail, match_log_to_models,
                                 model_directories, model_report, parse_mapper_log, public)

# Stage -> stage-state key, diagnostics artifact key, resolved-config sections.
STATE_KEYS = {
    "features": "feature_extraction", "matching": "matching", "sparse": "sparse_reconstruction",
    "dense_preparation": "dense_preparation", "patchmatch": "patchmatch_stereo", "fusion": "stereo_fusion",
    "metric": "metric_calibration",
}
DIAGNOSTICS = {
    "audit": "audit", "matching": "matching_diagnostics", "sparse": "sparse_diagnostics",
    "dense_preparation": "dense_workspace_diagnostics", "patchmatch": "patchmatch_diagnostics",
    "fusion": "dense_diagnostics", "metric": "metric_diagnostics",
}
CONFIG_SECTIONS = {
    "features": ("camera", "feature_extraction"), "matching": ("matching",), "sparse": ("mapper",),
    "dense_preparation": ("dense",), "patchmatch": ("patch_match",), "fusion": ("fusion",),
}

# Inputs and outputs per stage, as ReconFrame's stage code uses them: (artifact key or fixed path, purpose).
INPUTS: dict[str, list[tuple[str, str]]] = {
    "audit": [],
    "features": [("input_manifest", "Input manifest: images and camera groups"),
                 ("input/camera_groups", "Image list per camera group (passed to feature_extractor)")],
    "matching": [("database", "COLMAP database with keypoints and descriptors")],
    "sparse": [("database", "COLMAP database with verified matches")],
    "dense_preparation": [("sparse", "Selected sparse model"), ("camera_poses", "Camera poses of the selected model")],
    "patchmatch": [("dense", "Undistorted dense workspace")],
    "fusion": [("dense_stereo", "Depth and normal maps"), ("camera_poses", "Camera poses of the selected model")],
    "metric": [("point_cloud", "Point cloud in COLMAP units"), ("camera_poses", "Camera centres"),
               ("audit", "Photo GPS (EXIF) from the audit"), ("metric_controls", "Optional control distances")],
}
OUTPUTS: dict[str, list[tuple[str, str]]] = {
    "audit": [("audit", "Photo audit report"), ("input_manifest", "Input manifest")],
    "features": [("database", "COLMAP database (keypoints, descriptors)")],
    "matching": [("database", "COLMAP database (matches, two-view geometries)"),
                 ("matching_diagnostics", "Matching diagnostics")],
    "sparse": [("sparse", "Sparse models (COLMAP binary)"), ("sparse_diagnostics", "Sparse diagnostics"),
               ("camera_poses", "Camera poses")],
    "dense_preparation": [("dense", "Undistorted dense workspace"),
                          ("dense_workspace_diagnostics", "Dense workspace diagnostics")],
    "patchmatch": [("dense_stereo", "PatchMatch workspace with depth and normal maps"),
                   ("patchmatch_diagnostics", "PatchMatch diagnostics"),
                   ("diagnostics/patchmatch_preflight.json", "GPU and disk preflight")],
    "fusion": [("point_cloud", "Fused point cloud (PLY)"), ("dense_diagnostics", "Fusion diagnostics")],
    "metric": [("metric_point_cloud", "Metric copy of the cloud (local ENU, metres)"),
               ("metric_diagnostics", "Metric calibration diagnostics")],
}
# Attempt and promotion artifacts kept by the stage code (patterns relative to the run).
INTERMEDIATE: dict[str, list[tuple[str, str]]] = {
    "features": [("colmap/database.attempt-*.db*", "Feature extraction attempt database"),
                 ("colmap/database.before-matching-*.db", "Database copy taken before matching")],
    "matching": [("colmap/database.matching-attempt-*.db*", "Matching attempt database"),
                 ("colmap/database.matching-promotion-*.db*", "Matching promotion database")],
    "sparse": [("colmap/sparse-attempt-*", "Sparse reconstruction attempt"),
               ("state/sparse-promotion.json", "Promotion record of the sparse attempt")],
    "dense_preparation": [("colmap/dense-attempt-*", "Dense preparation attempt"),
                          ("state/dense-promotion.json", "Promotion record of the dense attempt")],
    "patchmatch": [("colmap/patchmatch-attempt-*", "PatchMatch attempt"),
                   ("state/patchmatch-promotion.json", "Promotion record of the PatchMatch attempt")],
    "fusion": [("fusion-attempt-*", "Fusion attempt"), ("state/fusion-promotion.json", "Promotion record of the fusion attempt")],
}
# What the current pipeline does not record for each stage.
NOT_COLLECTED: dict[str, list[str]] = {
    "audit": [],
    "features": ["Keypoint scale, orientation and response distributions", "Per-image extraction time",
                 "GPU memory peak"],
    "matching": ["Matching time per pair",
                 "Why raw matches were rejected (ratio test, cross-check, distance) — only the surviving counts are stored",
                 "Exact raw-match counts below TwoViewGeometry.min_num_inliers (stored as empty records)",
                 "Any counts for pairs that were never processed (for example outside the sequential overlap)"],
    "sparse": ["Bundle-adjustment iterations, cost and convergence (not printed in the mapper log at this verbosity)",
               "Initial-pair candidates and why they were rejected (not logged by COLMAP)",
               "Why a registration attempt failed, and images removed from a model after registration (not logged)",
               "Triangulation angle at the time a point was created (only the final poses are stored)",
               "Pose and intrinsic uncertainty (covariances are not computed by the pipeline)"],
    "dense_preparation": [],
    "patchmatch": ["Depth-map validity / completeness per image", "Depth range per image",
                   "Photometric and geometric cost statistics", "Per-image runtime (only in the COLMAP log)"],
    "fusion": ["Contribution of each image to the cloud", "Point density / spacing",
               "Visibility statistics (only the transient visibility file size)"],
    "metric": ["Independent ground truth, unless control distances were supplied"],
}
_GLOG_LINE = re.compile(r"^(?P<level>[WEF])\d{8} ")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
MAX_LOG_LINES = 40
MAX_DIRECTORY_ENTRIES = 20000


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _inside(root: Path, relative: str) -> Path | None:
    """Resolve a run-relative path; None if it is absolute, escapes the run or does not exist."""
    if not relative or Path(relative).is_absolute():
        return None
    try:
        path = (root / relative).resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    return path if path == root or root in path.parents else None


def _size(path: Path) -> tuple[int, int | None, bool]:
    """Bytes, file count (directories only) and whether a directory listing was truncated. Symlinks are not followed."""
    if not path.is_dir():
        return path.stat().st_size, None, False
    total = count = 0
    for directory, _subdirectories, files in os.walk(path, followlinks=False):
        for name in files:
            count += 1
            try:
                total += os.lstat(os.path.join(directory, name)).st_size
            except OSError:
                pass
            if count >= MAX_DIRECTORY_ENTRIES:
                return total, count, True
    return total, count, False


def _artifact(root: Path, relative: str, purpose: str) -> dict[str, Any]:
    entry: dict[str, Any] = {"path": relative, "purpose": purpose, "exists": False, "kind": None,
                             "size_bytes": None, "file_count": None, "truncated": False, "modified_at": None}
    path = _inside(root, relative)
    if path is None:
        return entry
    size, files, truncated = _size(path)
    entry.update(exists=True, kind="directory" if path.is_dir() else "file", size_bytes=size, file_count=files,
                 truncated=truncated, modified_at=datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat())
    return entry


def _artifact_list(root: Path, artifacts: dict[str, str], items: list[tuple[str, str]]) -> list[dict[str, Any]]:
    result = []
    for key, purpose in items:
        relative = artifacts.get(key, key if "/" in key else "")
        if relative:
            result.append(_artifact(root, relative, purpose))
        else:
            result.append({"path": None, "artifact_key": key, "purpose": purpose, "exists": False})
    return result


def _intermediates(root: Path, stage: str) -> list[dict[str, Any]]:
    result = []
    for pattern, purpose in INTERMEDIATE.get(stage, []):
        for path in sorted(root.glob(pattern)):
            relative = str(path.relative_to(root))
            if _inside(root, relative) is not None:
                result.append(_artifact(root, relative, purpose))
    return result


def _duration(started: str | None, finished: str | None) -> float | None:
    try:
        return max(0.0, (datetime.fromisoformat(finished) - datetime.fromisoformat(started)).total_seconds())
    except (TypeError, ValueError):
        return None


def stage_commands(root: Path, artifacts: dict[str, str], stage: str) -> dict[str, Any]:
    prefixes = STAGE_COMMANDS.get(stage)
    if not prefixes:
        return {"recorded": None, "items": [],
                "note": "No external command: this stage runs inside ReconFrame." if stage in {"audit", "metric"} else None}
    path = root / artifacts.get("commands", "logs/commands.json")
    data = _load_json(path) if path.is_file() else None
    if data is None:
        return {"recorded": False, "items": [], "note": "This run has no command record (logs/commands.json)."}
    items = []
    for record in data.get("commands", []):
        if str(record.get("name", "")).startswith(prefixes):
            items.append({
                "name": record.get("name"), "attempt": record.get("attempt"), "argv": record.get("argv"),
                "shell_escaped": record.get("shell_escaped"), "working_directory": record.get("working_directory"),
                "started_at": record.get("started_at"), "finished_at": record.get("finished_at"),
                "duration_seconds": _duration(record.get("started_at"), record.get("finished_at")),
                "exit_status": record.get("exit_status"), "log": record.get("log"),
                "source": f"{artifacts.get('commands', 'logs/commands.json')}",
            })
    return {"recorded": True, "items": items, "note": None}


def _log_summary(root: Path, relative: str) -> dict[str, Any]:
    path = _allowed_log(root, relative)
    if path is None:
        return {"path": relative, "available": False}
    counts = {"W": 0, "E": 0, "F": 0}
    lines: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for raw in stream:
            line = _ANSI.sub("", raw.rstrip("\n"))
            match = _GLOG_LINE.match(line)
            if match:
                counts[match["level"]] += 1
                if len(lines) < MAX_LOG_LINES:
                    lines.append({"level": match["level"], "text": line[:400]})
    return {"path": relative, "available": True, "size_bytes": path.stat().st_size, "counts": counts,
            "lines": lines, "lines_truncated": sum(counts.values()) > len(lines)}


def _logs(root: Path, commands: dict[str, Any]) -> list[dict[str, Any]]:
    seen: list[str] = []
    for item in commands["items"]:
        if item.get("log") and item["log"] not in seen:
            seen.append(item["log"])
    return [_log_summary(root, relative) for relative in seen]


class _Measurements:
    """Collects values with their source; a missing value becomes an explicit 'not recorded' entry."""

    def __init__(self) -> None:
        self.values: list[dict[str, Any]] = []
        self.tables: list[dict[str, Any]] = []
        self.warnings: list[dict[str, Any]] = []
        self.not_recorded: list[dict[str, Any]] = []

    def add(self, label: str, data: Any, key: str, source: str, unit: str | None = None,
            derived: str | None = None) -> None:
        value, present = data, True
        for part in key.split(".") if key else []:
            present = isinstance(value, dict) and part in value
            value = value.get(part) if present else None
            if not present:
                break
        if not present:
            self.not_recorded.append({"label": label, "source": source, "key": key})
            return
        # A key stored as null is a recorded "none" (for example no control distances), not a missing value.
        self.values.append({"label": label, "value": value, "unit": unit, "source": source, "key": key,
                            "derived": derived, "stored_null": value is None})

    def derive(self, label: str, value: Any, formula: str, source: str, unit: str | None = None) -> None:
        if value is not None:
            self.values.append({"label": label, "value": value, "unit": unit, "source": source, "key": None,
                                "derived": formula})

    def table(self, title: str, source: str, columns: list[str], rows: list[list[Any]], note: str | None = None) -> None:
        if rows:
            self.tables.append({"title": title, "source": source, "columns": columns, "rows": rows, "note": note})

    def warn(self, message: str, source: str) -> None:
        self.warnings.append({"message": message, "source": source})


def _audit_measurements(m: _Measurements, data: dict[str, Any], source: str) -> None:
    counts = data.get("counts") or {}
    for key, label in (("discovered_images", "Images discovered"), ("decoded_images", "Images decoded"),
                       ("decode_failures", "Decode failures"), ("proposed_camera_groups", "Camera groups"),
                       ("exact_duplicate_groups", "Exact duplicate groups"), ("physical_aliases", "Physical aliases")):
        m.add(label, data, f"counts.{key}", source)
    if counts.get("decode_failures"):
        m.warn(f"{counts['decode_failures']} image(s) could not be decoded", f"{source}#counts.decode_failures")
    flagged = [image for image in data.get("images", []) if image.get("metadata_warnings") or image.get("camera_group_warnings")]
    if flagged:
        m.warn(f"{len(flagged)} image(s) carry metadata or camera-group warnings (see Photos)", f"{source}#images[].*_warnings")


def _feature_measurements(m: _Measurements, state: dict[str, Any], state_source: str) -> None:
    for key, label in (("image_count", "Images"), ("camera_count", "Cameras"), ("total_keypoints", "Total keypoints")):
        m.add(label, state, f"stages.feature_extraction.details.{key}", state_source)


def _database_section(root: Path, artifacts: dict[str, str], stage: str, m: _Measurements) -> dict[str, Any]:
    """Feature or matching diagnostics from the COLMAP database, read-only; facts become warnings with their source."""
    database = artifacts.get("database")
    matching_commands = stage_commands(root, artifacts, "matching")["items"]
    argv = matching_commands[-1]["argv"] if matching_commands else None
    stored_path = artifacts.get("matching_diagnostics")
    stored = _load_json(root / stored_path) if stored_path and (root / stored_path).is_file() else None
    if not database or _inside(root, database) is None:
        return {"available": False, "note": f"The COLMAP database is not present in this run ({database or 'no path recorded'})."}
    try:
        report = database_report(root, database, argv, stored)
    except DatabaseUnavailable as error:
        return {"available": False, "note": str(error)}
    section = {"available": True, "source": database, "size_bytes": report["size_bytes"],
               "wal_size_bytes": report["wal_size_bytes"]}
    if report["wal_size_bytes"]:
        section["note"] = (f"{database}-wal holds {report['wal_size_bytes']} bytes that were never checkpointed; the "
                           "read-only immutable view does not include them.")
    if stage == "features":
        features = report["features"]
        section.update(features=features, hypotheses=[h for h in report["hypotheses"] if h["label"].startswith("Keypoint")])
        source = f"{database}: keypoints, descriptors"
        for key, message in (("images_without_keypoint_record", "have no keypoints record"),
                             ("images_with_zero_keypoints", "have zero keypoints (keypoints.rows = 0)"),
                             ("images_without_descriptor_record", "have no descriptors record"),
                             ("keypoint_descriptor_count_mismatch", "have different keypoint and descriptor counts")):
            if features[key]:
                m.warn(f"{len(features[key])} image(s) {message}: {', '.join(features[key][:5])}", source)
        return section
    graph = report["graph"]
    section.update(matching=report["matching"], graph=graph, matrix=report["matrix"], consistency=report["consistency"],
                   hypotheses=[h for h in report["hypotheses"] if not h["label"].startswith("Keypoint")])
    source = f"{database}: matches, two_view_geometries"
    processed_isolated = [name for name in graph["isolated_images"] if name not in graph["isolated_without_records"]]
    if processed_isolated:
        m.warn(f"No verified image pairs recorded for {len(processed_isolated)} image(s) that were matched: "
               f"{', '.join(processed_isolated[:5])}", source)
    if graph["isolated_without_records"]:
        m.warn(f"{len(graph['isolated_without_records'])} image(s) have no pair records at all (not matched, or records "
               f"not kept): {', '.join(graph['isolated_without_records'][:5])}", source)
    if graph["component_count"] > 1:
        m.warn(f"The verified image graph has {graph['component_count']} connected components "
               f"(sizes {', '.join(str(c['size']) for c in graph['components'][:6])})", source)
    for row in report["consistency"] or []:
        if row["equal"] is False:
            m.warn(f"Database and stored diagnostics differ: {row['label']} (stored {row['stored']}, database {row['database']})",
                   f"{database} vs {stored_path}")
    return section


def _matching_measurements(m: _Measurements, data: dict[str, Any], source: str) -> None:
    for key, label in (("strategy", "Strategy"), ("image_count", "Images"),
                       ("maximum_possible_pair_count", "Possible image pairs"),
                       ("raw_matched_pair_count", "Pairs with raw matches"),
                       ("geometrically_verified_pair_count", "Geometrically verified pairs"),
                       ("total_raw_correspondences", "Raw correspondences"),
                       ("total_verified_inliers", "Verified inlier correspondences"),
                       ("sqlite_integrity", "Database integrity check")):
        m.add(label, data, key, source)
    raw, inliers = data.get("total_raw_correspondences"), data.get("total_verified_inliers")
    if raw:
        m.derive("Verified / raw correspondences", round(inliers / raw, 4) if inliers is not None else None,
                 "total_verified_inliers / total_raw_correspondences", source)
    rows = [[item.get("name"), item.get("raw_correspondences"), item.get("raw_matched_image_count"),
             item.get("verified_image_count"), item.get("verified_inliers")] for item in data.get("per_image_connectivity", [])]
    m.table("Connectivity per image", f"{source}#per_image_connectivity",
            ["Image", "Raw correspondences", "Images with raw matches", "Images verified", "Verified inliers"], rows)
    isolated = [row[0] for row in rows if not row[3]]
    if isolated:
        m.warn(f"{len(isolated)} image(s) have no geometrically verified pair: {', '.join(map(str, isolated[:5]))}",
               f"{source}#per_image_connectivity[].verified_image_count")
    if data.get("sqlite_integrity") not in (None, "ok"):
        m.warn(f"Database integrity check reported: {data['sqlite_integrity']}", f"{source}#sqlite_integrity")


def _sparse_measurements(m: _Measurements, data: dict[str, Any], source: str) -> None:
    m.add("Input images", data, "input_image_count", source)
    m.add("Models", data, "model_count", source)
    m.add("Selected model", data, "selected_model", source)
    m.add("Selection", data, "selection_mode", source)
    models = data.get("models") or []
    if isinstance(models, dict):
        models = list(models.values())
    m.table("Models", f"{source}#models", ["Model", "Registered", "Unregistered", "Registered %", "3D points",
                                            "Observations", "Mean track length", "Mean reprojection error (px)"],
            [[model.get("model_id"), model.get("registered_image_count"), model.get("unregistered_image_count"),
              model.get("registration_percent"), model.get("sparse_point_count"), model.get("total_observations"),
              model.get("mean_track_length"), model.get("mean_reprojection_error")] for model in models],
            note=(models[0].get("reprojection_error_aggregation") if models else None))
    selected = next((model for model in models if str(model.get("model_id")) == str(data.get("selected_model"))), None)
    if selected is None:
        if data.get("selected_model") is None and models:
            m.warn("No model is selected yet (review required)", f"{source}#selected_model")
        return
    m.table("Cameras of the selected model", f"{source}#models[{selected.get('model_id')}].cameras",
            ["Camera", "Model", "Width", "Height", "Parameters"],
            [[camera.get("camera_id"), camera.get("model"), camera.get("width"), camera.get("height"),
              ", ".join(f"{value:.6g}" for value in camera.get("params", []))] for camera in selected.get("cameras", [])])
    m.table("Observations per registered image", f"{source}#models[{selected.get('model_id')}].per_image_observations",
            ["Image", "Observations"],
            [[item.get("image_name"), item.get("observation_count")] for item in selected.get("per_image_observations", [])])
    unregistered = selected.get("unregistered_images") or []
    if unregistered:
        m.warn(f"{len(unregistered)} input image(s) are not registered in the selected model: "
               f"{', '.join(unregistered[:5])}", f"{source}#models[{selected.get('model_id')}].unregistered_images")
    if len(models) > 1:
        m.warn(f"The stored diagnostics record {len(models)} separate models", f"{source}#model_count")


_MAX_SECTION_MODELS = 20


def sparse_context(root: Path, artifacts: dict[str, str]) -> dict[str, Any]:
    """Mapper argv, mapper log, COLMAP version and image names used to read the sparse output of a run."""
    commands = stage_commands(root, artifacts, "sparse")["items"]
    promotion = _load_json(root / "state/sparse-promotion.json") or {}
    command = next((item for item in reversed(commands) if item.get("attempt") == promotion.get("attempt")),
                   commands[-1] if commands else None)
    runtime = (_load_json(root / artifacts["resolved_runtime"]) if artifacts.get("resolved_runtime") else None) or {}
    environment = _load_json(root / artifacts.get("environment", "environment.json")) or {}
    colmap = runtime.get("colmap") or environment.get("colmap") or {}
    names, initial_cameras, names_source = database_names_and_cameras(root, artifacts.get("database"))
    if not names:
        poses_path = artifacts.get("camera_poses")
        poses = _load_json(root / poses_path) if poses_path and _inside(root, poses_path) else None
        for items in ((poses or {}).get("models") or {}).values():
            for pose in items:
                if pose.get("image_id") is not None and pose.get("image_name"):
                    names[int(pose["image_id"])] = pose["image_name"]
        names_source = f"{poses_path}#models[].image_id, image_name (registered images only)" if names else None
    return {"argv": command.get("argv") if command else None, "attempt": command.get("attempt") if command else None,
            "log": command.get("log") if command else None, "colmap_version": colmap.get("version"),
            "names": names, "names_source": names_source, "initial_cameras": initial_cameras,
            "initial_cameras_source": f"{artifacts.get('database')}: cameras.params" if initial_cameras else None}


def _mapper_log(root: Path, context: dict[str, Any]) -> dict[str, Any] | None:
    relative = context.get("log")
    path = _allowed_log(root, relative) if relative else None
    if path is None:
        return None
    log = parse_mapper_log(path.read_text(encoding="utf-8", errors="replace"), context["names"], context["argv"],
                           context["colmap_version"])
    return {**log, "source": relative, "attempt": context["attempt"], "names_source": context["names_source"]}


def _registration_by_image(log: dict[str, Any] | None, match: dict[str, Any], image_ids: dict[str, int]) -> dict[str, dict[str, Any]]:
    """Registration order and visibility counts of the log reconstruction matched to a model, keyed by image id."""
    result: dict[str, dict[str, Any]] = {}
    if not log or len(match["reconstructions"]) != 1:
        return result
    names = {image_id: name for name, image_id in image_ids.items()}
    attempt = next(item for item in log["reconstructions"] if item["index"] == match["reconstructions"][0])
    for image_id in (attempt.get("initial_pair") or {}).get("image_ids") or []:
        if image_id in names:
            result[names[image_id]] = {"order": "initial pair"}
    order = 2
    for event in attempt["registrations"]:
        if event["success"]:
            order += 1
            if event["image_id"] in names:
                result[names[event["image_id"]]] = {"order": order, "visible_points": event["visible_points"],
                                                    "observations": event["observations"]}
    return result


def sparse_model_payload(root: Path, model_id: str, context: dict[str, Any] | None = None,
                         log: dict[str, Any] | None = None) -> dict[str, Any]:
    run = _load_json(root / "run.json") or {}
    artifacts = run.get("artifacts", {})
    context = context or sparse_context(root, artifacts)
    log = log if log is not None else _mapper_log(root, context)
    report = public(model_report(root, artifacts.get("sparse", "colmap/sparse"), model_id, context["argv"]))
    match = match_log_to_models(log, [report])[0] if log else None
    registration = _registration_by_image(log, match, report["image_ids"]) if match else {}
    report["per_image_columns"] = report["per_image_columns"] + ["Registration order (log)", "Visible / observations at registration (log)"]
    report["per_image"] = [row + [registration.get(row[0], {}).get("order"),
                                  f"{registration[row[0]]['visible_points']} / {registration[row[0]]['observations']}"
                                  if registration.get(row[0], {}).get("visible_points") is not None else None]
                           for row in report["per_image"]]
    initial = context["initial_cameras"]
    for camera in report["cameras"]:
        camera["initial"] = initial.get(camera["camera_id"])
    report["initial_cameras_source"] = context["initial_cameras_source"]
    report["log_match"] = match
    return report


def sparse_image_payload(root: Path, model_id: str, image: str) -> dict[str, Any]:
    run = _load_json(root / "run.json") or {}
    artifacts = run.get("artifacts", {})
    context = sparse_context(root, artifacts)
    return image_detail(root, artifacts.get("sparse", "colmap/sparse"), model_id, image, context["argv"],
                        _mapper_log(root, context))


def _sparse_section(root: Path, artifacts: dict[str, str], stored: dict[str, Any] | None, m: _Measurements) -> dict[str, Any]:
    """Sparse models read from the COLMAP files, the structured mapper log and their consistency with sparse.json."""
    sparse = artifacts.get("sparse", "colmap/sparse")
    context = sparse_context(root, artifacts)
    log = _mapper_log(root, context)
    section: dict[str, Any] = {"log": log, "source": sparse}
    try:
        directories = model_directories(root, sparse)
    except SparseUnavailable as error:
        directories = []
        section["note"] = (f"{error}. Only stored diagnostics are available for this run" +
                           ("; its sparse model files were not kept." if stored else "."))
    if not directories:
        section.setdefault("note", f"No model folder under {sparse}.")
        section["available"] = False
        return section
    models, failures = [], []
    for model_id, _path in directories[:_MAX_SECTION_MODELS]:
        try:
            models.append(public(model_report(root, sparse, model_id, context["argv"])))
        except (SparseUnavailable, ValueError, OSError, UnicodeDecodeError) as error:
            failures.append({"model_id": model_id, "error": str(error)})
    section.update(available=bool(models), failures=failures, truncated=len(directories) > _MAX_SECTION_MODELS)
    if not models:
        section["note"] = "No model folder could be read."
        return section
    stored_models = {str(item.get("model_id")): item for item in (stored or {}).get("models") or []} \
        if isinstance((stored or {}).get("models"), list) else {}
    input_count = (stored or {}).get("input_image_count")
    summaries = []
    for model in models:
        c = model["counts"]
        summaries.append({
            "model_id": model["model_id"], "path": model["path"], "format": model["format"], "sha256": model["sha256"],
            "registered_images": c["registered_images"], "points3D": c["points3D"], "observations": c["observations"],
            "mean_track_length": model["track_length"]["distribution"]["mean"] if model["track_length"]["distribution"] else None,
            "colmap_mean_error_px": (model["stored_point_error"]["distribution"] or {}).get("mean"),
            "observation_mean_error_px": model["stored_point_error"]["weighted_mean_px"],
            "median_triangulation_angle": (model["triangulation_angle"]["distribution"] or {}).get("median"),
            "cameras": c["cameras"], "registered": model["registered_images"],
        })
    section["models"] = summaries
    selected = str((stored or {}).get("selected_model")) if (stored or {}).get("selected_model") is not None else None
    default = selected if selected in {s["model_id"] for s in summaries} else summaries[0]["model_id"]
    section["default_model"] = default
    section["selected_model"] = selected
    section["detail"] = sparse_model_payload(root, default, context, log)

    # Facts across models.
    by_hash: dict[str, list[str]] = {}
    for summary in summaries:
        by_hash.setdefault(summary["sha256"], []).append(summary["model_id"])
    identical = [ids for ids in by_hash.values() if len(ids) > 1]
    section["identical_models"] = identical
    overlap = []
    for index, first in enumerate(summaries):
        for second in summaries[index + 1:]:
            shared = sorted(set(first["registered"]) & set(second["registered"]))
            if shared:
                overlap.append({"models": [first["model_id"], second["model_id"]], "shared_images": len(shared),
                                "examples": shared[:5]})
    section["overlap"] = overlap
    registered_anywhere = set().union(*(set(s["registered"]) for s in summaries))
    section["registered_in_any_model"] = len(registered_anywhere)
    section["input_image_count"] = input_count
    consistency = []
    for summary, model in zip(summaries, models):
        stored_model = stored_models.get(summary["model_id"])
        if stored_model is None:
            continue
        for label, stored_key, value in (("Registered images", "registered_image_count", summary["registered_images"]),
                                         ("3D points", "sparse_point_count", summary["points3D"]),
                                         ("Observations", "total_observations", summary["observations"]),
                                         ("Mean track length", "mean_track_length", summary["mean_track_length"]),
                                         ("Mean reprojection error, per observation (px)", "mean_reprojection_error",
                                          summary["observation_mean_error_px"])):
            stored_value = stored_model.get(stored_key)
            equal = None if stored_value is None or value is None else (
                stored_value == value if isinstance(value, int) else abs(stored_value - value) <= 1e-9 * max(1.0, abs(value)))
            consistency.append({"model_id": summary["model_id"], "label": label, "stored": stored_value,
                                "files": value, "equal": equal})
    section["consistency"] = consistency
    section["log_matches"] = match_log_to_models(log, models) if log else None

    source = f"{sparse}/*/"
    for ids in identical:
        m.warn(f"Model folders {', '.join(ids)} contain byte-identical files (SHA-256); they are one reconstruction, "
               "not independent ones", f"{source}cameras/images/points3D")
    if log is not None and log["kept_count"] != len(directories):
        m.warn(f"The mapper log records {log['kept_count']} kept reconstruction(s), but {len(directories)} model "
               f"folder(s) exist under {sparse}", f"{log['source']} vs {sparse}")
    for row in section["log_matches"] or []:
        if not row["reconstructions"]:
            m.warn(f"Model {row['model_id']}: no kept reconstruction in the mapper log registers all of its images",
                   log["source"])
        elif row["registered_in_log_but_not_in_model"]:
            m.warn(f"Model {row['model_id']}: {len(row['registered_in_log_but_not_in_model'])} image id(s) registered in "
                   "the log are absent from the model; the log does not record why", log["source"])
    for item in consistency:
        if item["equal"] is False:
            m.warn(f"Model {item['model_id']}: stored diagnostics and model files differ for {item['label']} "
                   f"(stored {item['stored']}, files {item['files']})", f"{artifacts.get('sparse_diagnostics')} vs {sparse}")
    for model in models:
        c = model["counts"]
        if c["references_to_missing_points"] or c["points_whose_track_length_differs_from_image_references"]:
            m.warn(f"Model {model['model_id']}: {c['references_to_missing_points']} observation(s) reference missing "
                   f"points; {c['points_whose_track_length_differs_from_image_references']} point(s) have a track "
                   "length different from the image references", f"{model['path']}/images.bin, points3D.bin")
    for failure in failures:
        m.warn(f"Model {failure['model_id']} could not be read: {failure['error']}", sparse)
    return section


def _dense_preparation_measurements(m: _Measurements, data: dict[str, Any], source: str) -> None:
    for key, label, unit in (("selected_sparse_model", "Sparse model", None),
                             ("registered_image_count", "Registered images", None),
                             ("undistorted_image_count", "Undistorted images", None),
                             ("camera_count", "Cameras", None), ("workspace_size_bytes", "Workspace size", "bytes"),
                             ("patch_match_ready", "Ready for PatchMatch", None)):
        m.add(label, data, key, source, unit)
    m.table("Undistorted cameras", f"{source}#cameras", ["Camera", "Model", "Width", "Height", "Parameters"],
            [[camera.get("camera_id"), camera.get("model"), camera.get("width"), camera.get("height"),
              ", ".join(f"{value:.6g}" for value in camera.get("params", []))] for camera in data.get("cameras", [])])
    m.table("Image dimensions", f"{source}#image_dimensions", ["Image", "Original", "Undistorted"],
            [[item.get("image_name"), "×".join(map(str, item.get("original_dimensions") or [])),
              "×".join(map(str, item.get("undistorted_dimensions") or []))] for item in data.get("image_dimensions", [])])
    if data.get("registered_image_count") is not None and data.get("undistorted_image_count") is not None \
            and data["registered_image_count"] != data["undistorted_image_count"]:
        m.warn("Undistorted image count differs from registered image count", f"{source}#undistorted_image_count")
    if data.get("patch_match_ready") is False:
        m.warn("Workspace is not marked ready for PatchMatch", f"{source}#patch_match_ready")


def _patchmatch_measurements(m: _Measurements, data: dict[str, Any], source: str, preflight: dict[str, Any] | None,
                             preflight_source: str) -> None:
    for key, label, unit in (("consistency_mode", "Consistency mode", None),
                             ("expected_image_count", "Images expected", None),
                             ("depth_map_count", "Depth maps", None), ("normal_map_count", "Normal maps", None),
                             ("total_depth_map_size_bytes", "Depth maps size", "bytes"),
                             ("total_normal_map_size_bytes", "Normal maps size", "bytes"),
                             ("workspace_size_bytes", "Workspace size", "bytes"), ("runtime_seconds", "Runtime", "s"),
                             ("gpu.selected_device.name", "GPU", None),
                             ("gpu.selected_device.memory_total_mib", "GPU memory", "MiB"),
                             ("gpu.selected_device.driver_version", "Driver", None),
                             ("disk_preflight.status", "Disk preflight", None),
                             ("consistency_graph_validation", "Consistency graph validation", None)):
        m.add(label, data, key, source, unit)
    m.table("Maps per image", f"{source}#per_image_outputs",
            ["Image", "Depth (W×H)", "Depth bytes", "Normal (W×H)", "Normal bytes"],
            [[item.get("image_name"),
              f"{(item.get('depth') or {}).get('width')}×{(item.get('depth') or {}).get('height')}",
              (item.get("depth") or {}).get("size_bytes"),
              f"{(item.get('normal') or {}).get('width')}×{(item.get('normal') or {}).get('height')}",
              (item.get("normal") or {}).get("size_bytes")] for item in data.get("per_image_outputs", [])])
    for key, label in (("missing_depth_maps", "depth"), ("missing_normal_maps", "normal")):
        missing = data.get(key) or []
        if missing:
            m.warn(f"{len(missing)} {label} map(s) missing: {', '.join(map(str, missing[:5]))}", f"{source}#{key}")
    status = (data.get("disk_preflight") or {}).get("status")
    if status not in (None, "sufficient"):
        m.warn(f"Disk preflight status: {status}", f"{source}#disk_preflight.status")
    if preflight:
        m.add("Preflight captured at", preflight, "captured_at", preflight_source)


def _fusion_measurements(m: _Measurements, data: dict[str, Any], source: str) -> None:
    for key, label, unit in (("point_count", "Points", None), ("input_image_count", "Input images", None),
                             ("fusion_input_type", "Fusion input", None), ("format", "Format", None),
                             ("file_size_bytes", "File size", "bytes"),
                             ("expected_file_size_bytes", "Expected size from header", "bytes"),
                             ("payload_size_validated", "Payload size validated", None),
                             ("xyz_finite", "All coordinates finite", None),
                             ("normals_available", "Normals", None), ("rgb_available", "Colours", None),
                             ("runtime_seconds", "Runtime", "s"), ("sha256", "SHA-256", None),
                             ("disk_preflight.warning", "Disk preflight warning", None)):
        m.add(label, data, key, source, unit)
    bounds = data.get("bounds") or {}
    if bounds.get("min") and bounds.get("max"):
        extent = [round(high - low, 4) for low, high in zip(bounds["min"], bounds["max"])]
        m.derive("Bounding-box extent (x, y, z, COLMAP units)", ", ".join(map(str, extent)), "bounds.max − bounds.min", source)
    m.table("Vertex properties", f"{source}#vertex_properties", ["Name", "Type"],
            [[item.get("name"), item.get("type")] for item in data.get("vertex_properties", [])])
    for key, message in (("payload_size_validated", "PLY payload size was not validated against its header"),
                         ("xyz_finite", "The cloud contains non-finite coordinates")):
        if data.get(key) is False:
            m.warn(message, f"{source}#{key}")
    if (data.get("disk_preflight") or {}).get("warning"):
        m.warn("Disk preflight warned about free space", f"{source}#disk_preflight.warning")


def _metric_measurements(m: _Measurements, data: dict[str, Any], source: str) -> None:
    m.add("Status", data, "status", source)
    m.add("Method", data, "identity.method", source)
    m.add("Scale (metres per COLMAP unit)", data, "transform.scale", source)
    checks = "checks"
    for key, label, unit in (("cameras_with_gps", "Cameras with GPS", None), ("inlier_cameras", "Inlier cameras", None),
                             ("outlier_fraction", "Outlier fraction", None),
                             ("horizontal_extent_m", "Horizontal camera extent", "m"),
                             ("horizontal_planarity_ratio", "Planarity ratio", None),
                             ("residual_rms_m.east", "Residual RMS east", "m"),
                             ("residual_rms_m.north", "Residual RMS north", "m"),
                             ("residual_rms_m.up", "Residual RMS up", "m"),
                             ("leave_one_camera_out_error_m.median", "Leave-one-camera-out error, median", "m"),
                             ("leave_one_camera_out_error_m.p95", "Leave-one-camera-out error, p95", "m"),
                             ("scale_ci_half_width_rel", "Scale 95 % CI half-width (relative)", None),
                             ("split_half_difference_rel", "Split-half scale difference (relative)", None)):
        m.add(label, data, f"{checks}.{key}", source, unit)
    m.add("Control-distance validation", data, "control_validation", source)
    for reason in data.get("reasons") or []:
        m.warn(str(reason), f"{source}#reasons")
    for warning in dict.fromkeys(map(str, (data.get("warnings") or []) + ((data.get("checks") or {}).get("warnings") or []))):
        m.warn(warning, f"{source}#warnings")
    guarantees = data.get("guarantees") or {}
    m.table("Stated guarantees", f"{source}#guarantees", ["Aspect", "Statement"],
            [[key.replace("_", " "), value] for key, value in guarantees.items()])


def overview(root: Path, stage_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Run header and per-stage availability. `stage_rows` are the status rows the UI already shows."""
    run = _load_json(root / "run.json") or {}
    artifacts = run.get("artifacts", {})
    pipeline = _load_json(root / artifacts.get("pipeline_state", "state/pipeline.json")) or {}
    environment = _load_json(root / artifacts.get("environment", "environment.json")) or {}
    resolved_runtime = _load_json(root / artifacts["resolved_runtime"]) if artifacts.get("resolved_runtime") else None
    commands_path = root / artifacts.get("commands", "logs/commands.json")
    command_names = [str(item.get("name", "")) for item in (_load_json(commands_path) or {}).get("commands", [])] \
        if commands_path.is_file() else None
    stored = (_load_json(root / artifacts.get("stage_state", "state/stages.json")) or {}).get("stages", {})
    stages = []
    for row in stage_rows:
        name = row["name"]
        prefixes = STAGE_COMMANDS.get(name)
        diagnostics_key = DIAGNOSTICS.get(name)
        record = stored.get(STATE_KEYS.get(name, ""), {})
        stages.append({
            "name": name, "label": STAGE_LABELS.get(name, name), "state": row.get("state"), "message": row.get("message"),
            "started_at": row.get("started_at"), "finished_at": row.get("finished_at"),
            "elapsed_seconds": row.get("elapsed_seconds"), "attempt": row.get("attempt"),
            "diagnostics": bool(diagnostics_key and artifacts.get(diagnostics_key)
                                and (root / artifacts[diagnostics_key]).is_file()) or bool(record.get("details")),
            "commands": None if command_names is None or not prefixes else sum(n.startswith(prefixes) for n in command_names),
        })
    return {
        "run_directory": str(root), "schema_version": run.get("schema_version"), "created_at": run.get("created_at"),
        "source_root": run.get("source_root"), "preset": run.get("preset"),
        "pipeline": {key: pipeline.get(key) for key in ("status", "started_at", "finished_at", "elapsed_seconds",
                                                        "message", "error", "completed_stages")} if pipeline else None,
        "colmap": (resolved_runtime or {}).get("colmap") or environment.get("colmap"),
        "environment": {key: environment.get(key) for key in ("platform", "python", "reconframe", "captured_at",
                                                              "packages")} if environment else None,
        "commands_recorded": command_names is not None,
        "stages": stages,
    }


def stage_detail(root: Path, stage: str, row: dict[str, Any]) -> dict[str, Any]:
    if stage not in STAGE_LABELS:
        raise WorkspaceError(f"Unknown stage: {stage}")
    run = _load_json(root / "run.json") or {}
    artifacts = run.get("artifacts", {})
    state_name = artifacts.get("stage_state", "state/stages.json")
    record = ((_load_json(root / state_name) or {}).get("stages", {})).get(STATE_KEYS.get(stage, ""), {})
    attempt = int(record.get("attempt") or 0)
    history = [{key: item.get(key) for key in ("attempt", "status", "started_at", "finished_at", "error")}
               | {"duration_seconds": _duration(item.get("started_at"), item.get("finished_at"))}
               for item in record.get("attempts") or []]
    missing_history = max(0, attempt - 1 - len(history))

    resolved = _load_json(root / artifacts["resolved_config"]) if artifacts.get("resolved_config") else None
    settings = {section: resolved.get(section) for section in CONFIG_SECTIONS.get(stage, ()) if resolved and section in resolved}

    m = _Measurements()
    diagnostics_key = DIAGNOSTICS.get(stage)
    diagnostics_path = artifacts.get(diagnostics_key) if diagnostics_key else None
    data = _load_json(root / diagnostics_path) if diagnostics_path and (root / diagnostics_path).is_file() else None
    builders: dict[str, Callable[[], None]] = {
        "audit": lambda: _audit_measurements(m, data, diagnostics_path),
        "matching": lambda: _matching_measurements(m, data, diagnostics_path),
        "sparse": lambda: _sparse_measurements(m, data, diagnostics_path),
        "dense_preparation": lambda: _dense_preparation_measurements(m, data, diagnostics_path),
        "patchmatch": lambda: _patchmatch_measurements(
            m, data, diagnostics_path, _load_json(root / "diagnostics/patchmatch_preflight.json"),
            "diagnostics/patchmatch_preflight.json"),
        "fusion": lambda: _fusion_measurements(m, data, diagnostics_path),
        "metric": lambda: _metric_measurements(m, data, diagnostics_path),
    }
    if stage == "features":
        if record:
            _feature_measurements(m, _load_json(root / state_name) or {}, state_name)
    elif data is not None:
        builders[stage]()
    diagnostics_note = None
    if stage != "features" and data is None:
        diagnostics_note = (f"No diagnostics file for this stage ({diagnostics_path or diagnostics_key})"
                            if record or stage == "audit" else "This stage has not run.")

    commands = stage_commands(root, artifacts, stage)
    database_section = _database_section(root, artifacts, stage, m) if stage in {"features", "matching"} and record else None
    reconstruction = _sparse_section(root, artifacts, data, m) if stage == "sparse" and record else None
    error = record.get("error") or row.get("error")
    return {
        "stage": stage, "label": STAGE_LABELS[stage],
        "status": {"state": row.get("state"), "message": row.get("message"), "stored_status": record.get("status"),
                   "attempt": attempt or row.get("attempt"), "started_at": record.get("started_at") or row.get("started_at"),
                   "finished_at": record.get("finished_at") or row.get("finished_at"),
                   "duration_seconds": _duration(record.get("started_at"), record.get("finished_at"))
                   if record else row.get("elapsed_seconds"),
                   "error": error, "error_report": row.get("error_report"),
                   "source": f"{state_name}#stages.{STATE_KEYS[stage]}" if stage in STATE_KEYS else None},
        "attempts": {"history": history, "missing_history": missing_history},
        "settings": {"values": settings, "source": artifacts.get("resolved_config")},
        "commands": commands,
        "measurements": {"values": m.values, "tables": m.tables, "not_recorded": m.not_recorded,
                         "source": diagnostics_path, "note": diagnostics_note},
        "warnings": m.warnings,
        "not_collected": NOT_COLLECTED.get(stage, []),
        "inputs": _artifact_list(root, artifacts, INPUTS.get(stage, [])),
        "outputs": _artifact_list(root, artifacts, OUTPUTS.get(stage, [])) + (
            [_artifact(root, path, "Recorded stage output") for path in record.get("outputs", [])
             if path not in {artifacts.get(key) for key, _ in OUTPUTS.get(stage, [])}] if record else []),
        "intermediate": _intermediates(root, stage),
        "logs": _logs(root, commands),
        "database": database_section,
        "reconstruction": reconstruction,
    }
