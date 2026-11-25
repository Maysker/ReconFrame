from __future__ import annotations

import json
import importlib.metadata
import platform
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__
from .config import (
    ReconstructionConfig, RuntimeConfiguration, load_run_config, reconstruction_config_dict,
    resolved_config_dict, runtime_config_for, runtime_config_from_dict,
)
from .errors import ConfigurationError, WorkspaceError
from .inputs.camera_groups import LEGACY_ZOOM_WARNING
from .util.hashing import sha256_file
from .util.json_io import write_json


RUN_DIRECTORIES = ("input/camera_groups", "config", "state", "logs", "colmap")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def require_reconstruction_photos(image_count: int) -> None:
    if image_count < 2:
        raise WorkspaceError(f"Reconstruction requires at least two usable photographs. Found {image_count}.")


def verify_reconstruction_photo_count(root: Path, run: dict[str, Any]) -> None:
    manifest_path = root / run.get("artifacts", {}).get("input_manifest", "input/manifest.json")
    if not manifest_path.is_file():
        raise WorkspaceError("Cannot start reconstruction because the input manifest is missing.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require_reconstruction_photos(len(manifest["images"]))


def build_input_manifest(audit: dict[str, Any]) -> dict[str, Any]:
    failed = [image["relative_path"] for image in audit["images"] if not image.get("decode_success")]
    if failed:
        raise WorkspaceError("All audited images must decode before feature extraction: " + ", ".join(failed))
    image_groups: dict[str, str] = {}
    for group in audit.get("camera_groups", []):
        for name in group.get("images", []):
            if name in image_groups:
                raise WorkspaceError(f"Audit camera groups repeat image: {name}")
            image_groups[name] = group["group_id"]
    records = []
    for image in sorted(audit["images"], key=lambda item: item["relative_path"]):
        name = image["relative_path"]
        if name not in image_groups or image.get("proposed_camera_group") != image_groups[name]:
            raise WorkspaceError(f"Audit camera groups do not cover image consistently: {name}")
        records.append(
            {
                "relative_path": name,
                "sha256": image["sha256"],
                "file_size_bytes": image["file_size_bytes"],
                "width": image["width"],
                "height": image["height"],
                "camera_group": image_groups[name],
            }
        )
    if set(image_groups) != {record["relative_path"] for record in records}:
        raise WorkspaceError("Audit camera groups contain images outside the audit manifest")
    groups = [
        {
            "group_id": group["group_id"],
            "confidence": group.get("confidence"),
            "images": sorted(group["images"]),
        }
        for group in audit["camera_groups"]
    ]
    return {
        "schema_version": 1,
        "source_root": audit["source_root"],
        "audit_finished_at": audit.get("finished_at"),
        "images": records,
        "camera_groups": groups,
    }


def _preserve_audit(audit_path: Path, audit: dict[str, Any], destination: Path) -> None:
    """Copy the structured audit and only the thumbnail artifacts it references."""
    source_root = audit_path.resolve().parent
    destination.parent.mkdir(parents=True, exist_ok=True)
    if audit_path.resolve() == destination.resolve():
        return
    copied: set[Path] = set()
    for image in audit.get("images", []):
        thumbnail = image.get("thumbnail")
        if thumbnail is None:
            continue
        if not isinstance(thumbnail, str) or not thumbnail:
            raise WorkspaceError("Audit contains a malformed thumbnail reference")
        relative = Path(thumbnail)
        if relative.is_absolute() or ".." in relative.parts:
            raise WorkspaceError(f"Audit thumbnail path must be relative: {thumbnail}")
        source = (source_root / relative).resolve()
        target = (destination.parent / relative).resolve()
        if (source_root != source and source_root not in source.parents) or (
            destination.parent.resolve() != target and destination.parent.resolve() not in target.parents
        ):
            raise WorkspaceError(f"Audit thumbnail path is unsafe: {thumbnail}")
        if not source.is_file():
            raise WorkspaceError(f"Audit thumbnail is missing: {thumbnail}")
        if target not in copied:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            copied.add(target)
    shutil.copy2(audit_path, destination)


def prepare_workspace(
    output: Path,
    *,
    audit_path: Path,
    audit: dict[str, Any],
    config: ReconstructionConfig,
    resume: bool,
    preset_metadata: dict[str, Any] | None = None,
    runtime_config: RuntimeConfiguration | None = None,
    resolved_runtime: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    root = output.expanduser().resolve()
    run_path = root / "run.json"
    audit_digest = sha256_file(audit_path)
    input_manifest = build_input_manifest(audit)
    requested = reconstruction_config_dict(config)
    runtime = runtime_config or runtime_config_for(config)
    preset = preset_metadata or {
        "name": "Custom", "version": 1, "schema_version": 1,
        "validation_status": "user_defined", "source": "direct_configuration",
    }
    if root.exists() and any(root.iterdir()) and not resume:
        raise WorkspaceError(f"Run directory is non-empty; use --resume to continue: {root}")
    if resume and not run_path.is_file():
        raise WorkspaceError(f"Cannot resume because run.json is missing: {run_path}")
    if not run_path.is_file():
        config.validate_fusion_input()
        if not input_manifest["images"]:
            raise WorkspaceError("Feature extraction requires at least one usable photograph.")
    # Only the old collapsed zoom groups carry this warning. Existing runs keep their recorded assignments.
    if not run_path.is_file() and any(
        LEGACY_ZOOM_WARNING in group.get("warnings", []) for group in audit["camera_groups"]
    ):
        raise WorkspaceError(
            "This audit groups different zoom settings under one camera. "
            "Run a fresh photo audit before starting a new reconstruction."
        )
    for relative in RUN_DIRECTORIES:
        (root / relative).mkdir(parents=True, exist_ok=True)
    if run_path.exists():
        run = json.loads(run_path.read_text(encoding="utf-8"))
        if runtime_config is None and run["artifacts"].get("requested_runtime"):
            stored_runtime = json.loads((root / run["artifacts"]["requested_runtime"]).read_text(encoding="utf-8"))
            runtime = runtime_config_from_dict(stored_runtime)
        normalized_stored = reconstruction_config_dict(load_run_config(root, run["artifacts"]))
        if normalized_stored != requested:
            raise WorkspaceError("Requested configuration differs from the configuration frozen in this run")
        if run["artifacts"].get("requested_runtime"):
            stored_runtime = json.loads((root / run["artifacts"]["requested_runtime"]).read_text(encoding="utf-8"))
            if stored_runtime != runtime.to_dict():
                raise WorkspaceError("Requested runtime configuration differs from the configuration frozen in this run")
        if run.get("audit_sha256") != audit_digest:
            raise WorkspaceError("Audit file differs from the audit frozen in this run")
        if Path(input_manifest["source_root"]).resolve() != Path(run["source_root"]).resolve():
            raise WorkspaceError("Image source differs from the source frozen in this run")
    else:
        run = {
            "schema_version": 1,
            "application": {"name": "ReconFrame", "version": __version__},
            "status": "created",
            "created_at": _now(),
            "updated_at": _now(),
            "source_root": input_manifest["source_root"],
            "audit_sha256": audit_digest,
            "preset": preset,
            "artifacts": {
                "audit": "input/audit/audit.json",
                "input_manifest": "input/manifest.json",
                "requested_config": "config/reconstruction-requested.json",
                "resolved_config": "config/reconstruction-resolved.json",
                "requested_runtime": "config/runtime-requested.json",
                "resolved_runtime": "config/runtime-resolved.json",
                "preset_metadata": "config/preset.json",
                "stage_state": "state/stages.json",
                "pipeline_state": "state/pipeline.json",
                "commands": "logs/commands.json",
                "environment": "environment.json",
                "database": "colmap/database.db",
                "matching_diagnostics": "diagnostics/matching.json",
                "sparse": "colmap/sparse",
                "sparse_diagnostics": "diagnostics/sparse.json",
                "camera_poses": "diagnostics/camera_poses.json",
                "dense": "colmap/dense",
                "dense_workspace_diagnostics": "diagnostics/dense_workspace.json",
                "dense_stereo": "colmap/dense-stereo",
                "patchmatch_diagnostics": "diagnostics/patchmatch.json",
                "point_cloud": "outputs/cloud.ply",
                "dense_diagnostics": "diagnostics/dense.json",
            },
        }
        write_json(run_path, run)
        write_json(root / "input/manifest.json", input_manifest)
        write_json(root / run["artifacts"]["requested_config"], requested)
        write_json(root / run["artifacts"]["resolved_config"], reconstruction_config_dict(config, resolved=True))
        write_json(root / run["artifacts"]["requested_runtime"], runtime.to_dict())
        if resolved_runtime is not None:
            write_json(root / run["artifacts"]["resolved_runtime"], {"schema_version": 1, "colmap": resolved_runtime})
        write_json(root / "config/preset.json", preset)
    run["artifacts"].setdefault("audit", "input/audit.json")
    stored_audit = root / run["artifacts"]["audit"]
    _preserve_audit(audit_path, audit, stored_audit)
    write_json(run_path, run)
    for index, group in enumerate(input_manifest["camera_groups"], start=1):
        list_path = root / "input/camera_groups" / f"{index:04d}.txt"
        list_path.write_text("".join(f"{name}\n" for name in group["images"]), encoding="utf-8")
        group["image_list"] = str(list_path.relative_to(root))
    write_json(root / "input/manifest.json", input_manifest)
    return root, run, input_manifest


def record_resolved_environment(
    root: Path, artifacts: dict[str, str], config: ReconstructionConfig, installation: Any,
) -> None:
    identity = installation.to_dict()
    runtime_name = artifacts.get("resolved_runtime")
    if runtime_name:
        path = root / runtime_name
        prior = json.loads(path.read_text(encoding="utf-8")).get("colmap", {}) if path.is_file() else {}
        if prior.get("sha256") and prior["sha256"] != installation.sha256:
            raise ConfigurationError("COLMAP executable bytes differ from the executable frozen in this run")
        write_json(root / artifacts["resolved_config"], reconstruction_config_dict(config, resolved=True))
        write_json(path, {"schema_version": 1, "colmap": identity})
        return
    path = root / artifacts["resolved_config"]
    prior = json.loads(path.read_text(encoding="utf-8")).get("colmap", {}) if path.is_file() else {}
    if prior.get("sha256") and prior["sha256"] != installation.sha256:
        raise ConfigurationError("COLMAP executable bytes differ from the executable frozen in this run")
    write_json(path, {**resolved_config_dict(config), "colmap": identity})


def software_environment() -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for name in ("numpy", "Pillow", "opencv-python-headless", "opencv-python"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "schema_version": 1,
        "captured_at": _now(),
        "reconframe": __version__,
        "python": sys.version.splitlines()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
    }
