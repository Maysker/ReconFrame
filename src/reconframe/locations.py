from __future__ import annotations

import os
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

from .errors import WorkspaceError


WORKSPACE_ROOT_ENV = "RECONFRAME_WORKSPACE"
DEFAULT_WORKSPACE_DIRECTORY = "ReconFrame"
_UNSAFE = re.compile(r"[^\w.-]+", re.UNICODE)


def default_workspace_root() -> Path:
    """Folder that holds new reconstructions: $RECONFRAME_WORKSPACE, otherwise ~/ReconFrame."""
    configured = os.environ.get(WORKSPACE_ROOT_ENV)
    return Path(configured).expanduser() if configured else Path.home() / DEFAULT_WORKSPACE_DIRECTORY


def dataset_name(image_directory: Path) -> str:
    """Readable folder-name component derived from the photo folder (letters, digits, '.', '-', '_')."""
    name = unicodedata.normalize("NFKC", image_directory.name)
    name = _UNSAFE.sub("-", name).strip("-._")
    return re.sub(r"-{2,}", "-", name)[:60].strip("-._") or "photos"


def _inside(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def _creatable(path: Path) -> bool:
    """True when the nearest existing ancestor of `path` is a writable directory."""
    ancestor = path
    while not ancestor.exists():
        if ancestor.parent == ancestor:
            return False
        ancestor = ancestor.parent
    return ancestor.is_dir() and os.access(ancestor, os.W_OK | os.X_OK)


def _photo_folder(image_directory: Path) -> Path:
    try:
        source = image_directory.expanduser().resolve(strict=True)
    except (FileNotFoundError, RuntimeError) as error:
        raise WorkspaceError(f"Photo folder not found: {image_directory}") from error
    if not source.is_dir():
        raise WorkspaceError(f"Photo folder is not a directory: {source}")
    if not os.access(source, os.R_OK | os.X_OK):
        raise WorkspaceError(f"Photo folder cannot be read (permission denied): {source}")
    return source


def suggest_locations(
    image_directory: Path, *, workspace_root: Path | None = None, now: datetime | None = None,
) -> dict[str, Any]:
    """Propose new, unused audit and run folders for a photo folder. Nothing is created.

    Layout: <workspace root>/<photo folder name>_<YYYY-MM-DD_HHMMSS>[-N]/{audit,run}. The folders never lie
    inside the photo folder, and an existing name is never reused. The audit and run stages still refuse
    non-empty folders, so a folder that appears after the suggestion cannot be overwritten either.
    """
    source = _photo_folder(image_directory)
    root = (workspace_root or default_workspace_root()).expanduser().resolve()
    if _inside(root, source):
        raise WorkspaceError(
            f"The reconstruction workspace {root} is inside the photo folder; choose a location outside the photos"
        )
    base = f"{dataset_name(source)}_{(now or datetime.now()).strftime('%Y-%m-%d_%H%M%S')}"
    project = root / base
    suffix = 2
    while project.exists():
        project = root / f"{base}-{suffix}"
        suffix += 1
    writable = _creatable(project)
    return {
        "schema_version": 1,
        "image_directory": str(source),
        "workspace_root": str(root),
        "project_directory": str(project),
        "audit_output": str(project / "audit"),
        "run_directory": str(project / "run"),
        "writable": writable,
        "message": None if writable else f"Cannot create folders in {root} (permission denied); choose another location",
    }


def validate_new_run_directory(run_directory: Path, image_directory: Path) -> Path:
    """Check a folder for a new run: outside the photos, new or empty, and creatable. Returns the resolved path."""
    source = image_directory.expanduser().resolve()
    run = run_directory.expanduser().resolve()
    if _inside(run, source):
        raise WorkspaceError(f"The run folder must not be inside the photo folder: {run}")
    if run.exists():
        if not run.is_dir():
            raise WorkspaceError(f"The run folder path exists and is not a directory: {run}")
        if any(run.iterdir()):
            raise WorkspaceError(f"The run folder already contains files; choose a new folder so nothing is overwritten: {run}")
        if not os.access(run, os.W_OK | os.X_OK):
            raise WorkspaceError(f"The run folder is not writable (permission denied): {run}")
    elif not _creatable(run):
        raise WorkspaceError(f"The run folder cannot be created (permission denied): {run}")
    return run


def check_run_directory(run_directory: Path, image_directory: Path) -> dict[str, Any]:
    try:
        return {"ok": True, "run_directory": str(validate_new_run_directory(run_directory, image_directory)), "message": None}
    except WorkspaceError as error:
        return {"ok": False, "run_directory": str(run_directory), "message": str(error)}
