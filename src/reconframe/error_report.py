from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .errors import WorkspaceError
from .gpu_memory import gpu_out_of_memory_evidence


# Display names and the COLMAP command names (logs/commands.json "name") recorded by each stage.
STAGE_LABELS = {
    "features": "Feature extraction", "matching": "Feature matching", "sparse": "Sparse reconstruction",
    "dense_preparation": "Dense preparation", "patchmatch": "PatchMatch stereo", "fusion": "Stereo fusion",
    "metric": "Metric calibration", "audit": "Photo audit",
}
STAGE_COMMANDS = {
    "features": ("feature_extraction_group_",), "matching": ("matching_",), "sparse": ("sparse_mapper",),
    "dense_preparation": ("image_undistortion",), "patchmatch": ("patch_match_stereo",), "fusion": ("stereo_fusion",),
}
GPU_STAGES = {"features", "matching", "patchmatch"}
LOG_VIEW_BYTES = 256 * 1024
_ERROR_PREFIX = re.compile(r"^(?P<type>[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Interrupted)?):\s*(?P<message>.*)$", re.DOTALL)
_LOG_REFERENCE = re.compile(r"\blogs/[\w.\-]+\.log\b")
_FAILED_COMMAND_LOG = re.compile(r"^COLMAP command '[^']+' failed with exit status -?\d+; see (logs/[\w.\-]+\.log)$")
_GPU_STAGE_RECORDS = {"features": "feature_extraction", "matching": "matching", "patchmatch": "patchmatch_stereo"}
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _split(error: str) -> tuple[str | None, str]:
    match = _ERROR_PREFIX.match(error.strip())
    if match and (match["type"].endswith(("Error", "Exception")) or match["type"] == "Interrupted"):
        return match["type"], match["message"].strip()
    return None, error.strip()


def _logs_root(run_root: Path) -> Path:
    return (run_root / "logs").resolve()


def stage_logs(run_root: Path, stage: str) -> list[str]:
    """Relative paths of the logs written by the latest attempt of each COLMAP command of a stage."""
    prefixes = STAGE_COMMANDS.get(stage)
    commands_path = run_root / "logs" / "commands.json"
    if not prefixes or not commands_path.is_file():
        return []
    try:
        commands = json.loads(commands_path.read_text(encoding="utf-8")).get("commands", [])
    except (OSError, ValueError):
        return []
    latest: dict[str, dict[str, Any]] = {}
    for record in commands:
        name = str(record.get("name", ""))
        if name.startswith(prefixes) and int(record.get("attempt", 0)) >= int(latest.get(name, {}).get("attempt", 0)):
            latest[name] = record
    return [path for record in latest.values() if (path := record.get("log")) and _allowed_log(run_root, path)]


def _allowed_log(run_root: Path, relative: str) -> Path | None:
    """Resolve a log path of this run; None unless it is a regular file inside <run>/logs (no traversal, no symlink escape)."""
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or "\x00" in relative:
        return None
    root = _logs_root(run_root)
    candidate = (run_root / relative)
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if root not in resolved.parents or not resolved.is_file() or resolved.suffix != ".log":
        return None
    return resolved


def _failed_validation_log(run_root: Path, stage: str, error: str) -> Path | None:
    """Associate a legacy validation error with a single command inside its recorded attempt."""
    try:
        run = json.loads((run_root / "run.json").read_text(encoding="utf-8"))
        state_path = run_root / run.get("artifacts", {}).get("stage_state", "state/stages.json")
        record = json.loads(state_path.read_text(encoding="utf-8"))["stages"][_GPU_STAGE_RECORDS[stage]]
        if record["status"] != "failed" or record["error"] != error:
            return None
        start = datetime.fromisoformat(record["started_at"])
        finish = datetime.fromisoformat(record["finished_at"])
        commands = json.loads((run_root / "logs/commands.json").read_text(encoding="utf-8"))["commands"]
        candidates = [command for command in commands if command["name"].startswith(STAGE_COMMANDS[stage])
                      and start <= datetime.fromisoformat(command["started_at"]) <= finish]
        if len(candidates) == 1 and datetime.fromisoformat(candidates[0]["finished_at"]) <= finish:
            return _allowed_log(run_root, candidates[0]["log"])
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def describe_error(error: str | None, stage: str | None, run_root: Path | None) -> dict[str, Any] | None:
    """User-facing description of a stored error string. Categories are only assigned from the exception type or
    from explicit evidence in this stage's COLMAP logs; anything else is reported neutrally."""
    if not error:
        return None
    kind, message = _split(error)
    label = STAGE_LABELS.get(stage or "", "The operation")
    logs = stage_logs(run_root, stage) if run_root is not None and stage else []
    referenced = [path for path in _LOG_REFERENCE.findall(error) if run_root is not None and _allowed_log(run_root, path)]
    logs = list(dict.fromkeys(referenced + logs))
    report = {"category": "unknown", "title": f"{label} failed", "advice": None,
              "technical": error, "error_type": kind, "logs": logs, "stage": stage}

    evidence = None
    if run_root is not None and stage in GPU_STAGES:
        evidence_log = None
        if kind == "DatabaseValidationError":
            evidence_log = _failed_validation_log(run_root, stage, error)
        elif kind == "ColmapError" and (match := _FAILED_COMMAND_LOG.fullmatch(message)):
            relative = match[1]
            if Path(relative).name.startswith(STAGE_COMMANDS[stage]):
                evidence_log = _allowed_log(run_root, relative)
        if evidence_log is not None:
            evidence = gpu_out_of_memory_evidence([evidence_log])
    if kind == "GpuOutOfMemoryError" or evidence:
        report.update(category="gpu_out_of_memory", title=f"{label} ran out of GPU memory",
                      advice="Choose a less demanding preset (Fast or Balanced), or lower the image size with Custom, "
                             "and close other applications that use the GPU. Then start a new reconstruction.")
        if evidence and kind != "GpuOutOfMemoryError":
            report["note"] = f"Detected in the COLMAP log ({evidence['matching_lines']} out-of-memory lines)."
    elif kind == "JobCancelledError":
        report.update(category="cancelled", title=f"{label} was cancelled",
                      advice="The attempt output and log were kept. Resume the reconstruction to continue.")
    elif kind == "VerificationError" or "source files must match" in message.lower():
        report.update(category="source_changed", title="The photos changed after the audit",
                      advice="Restore the original photos to the audited folder, or start a new reconstruction with a new audit.")
    elif kind == "ColmapError" and ("was not configured" in message or "does not exist" in message
                                     or "is not executable" in message or "Could not execute COLMAP" in message):
        report.update(category="colmap_missing", title="COLMAP is not available",
                      advice="Reconstruction needs an external COLMAP 4.x built with CUDA, which this installation does "
                             "not include. Install it and put colmap on the PATH, or enter its path in Quality → COLMAP "
                             "executable (Advanced).")
    elif kind == "ColmapError" and "failed with exit status" in message:
        report.update(category="colmap_failed", title=f"COLMAP stopped with an error during {label.lower()}",
                      advice="Open the log to see COLMAP's own message." if logs else None)
    elif kind == "DatabaseValidationError":
        missing = re.search(r"missing=\[(?P<items>.*?)\]", message, re.DOTALL)
        count = len(re.findall(r"'[^']*'", missing["items"])) if missing else 0
        title = f"{label} did not produce a valid result"
        report.update(category="invalid_result", title=title + (f": {count} image{'s' if count != 1 else ''} missing" if count else ""),
                      advice="ReconFrame did not accept the incomplete result." + (" Open the log to see what COLMAP reported." if logs else ""))
    elif kind == "SparseModelError":
        report.update(category="sparse_failed", title="Sparse reconstruction did not produce a usable model",
                      advice="Open the log and check the photo audit warnings." if logs else "Check the photo audit warnings.")
    elif kind == "Interrupted":
        report.update(category="interrupted", title="Reconstruction was interrupted",
                      advice="ReconFrame stopped while this stage was running. Resume the reconstruction to continue from the last completed stage.")
    elif "No space left on device" in message or "[Errno 28]" in message:
        report.update(category="disk_full", title="Not enough disk space",
                      advice="Free disk space or choose a results folder on another drive, then resume.")
    elif "Permission denied" in message or "permission denied" in message or "[Errno 13]" in message:
        report.update(category="permission_denied", title="A reconstruction folder is not accessible",
                      advice="Check that the results folder exists and is writable, then try again.")
    return report


def read_log(run_root: Path, relative: str, *, max_bytes: int = LOG_VIEW_BYTES) -> dict[str, Any]:
    """Tail of an allowed log of the open run, for display."""
    path = _allowed_log(run_root, relative)
    if path is None:
        raise WorkspaceError("This log is not available for the open reconstruction")
    size = path.stat().st_size
    with path.open("rb") as stream:
        if size > max_bytes:
            stream.seek(size - max_bytes)
        data = stream.read(max_bytes)
    text = data.decode("utf-8", errors="replace")
    if size > max_bytes:
        text = text.split("\n", 1)[-1]                         # drop the partial first line
    text = _ANSI.sub("", text)                                  # terminal colours only; the download keeps raw bytes
    return {"path": relative, "size_bytes": size, "truncated": size > max_bytes, "text": text}


def log_file(run_root: Path, relative: str) -> Path:
    path = _allowed_log(run_root, relative)
    if path is None:
        raise WorkspaceError("This log is not available for the open reconstruction")
    return path
