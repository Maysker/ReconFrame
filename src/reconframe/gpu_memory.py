from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from .errors import GpuOutOfMemoryError, JobCancelledError, ReconFrameError


_ANSI = re.compile(r"\x1b\[[0-9;]*m")
# Only explicit GPU allocation failures count. SiftGPU reports "<Class>::<method>:<tab>out of memory"; COLMAP's CUDA
# checks report the CUDA error string. Host-side failures (std::bad_alloc, "Cannot allocate memory", OOM kills)
# are deliberately not matched: they are not evidence of exhausted video memory.
_GPU_OOM_PATTERNS = (
    re.compile(r"^(?:CuTexImage|PyramidCU|ProgramCU|SiftGPU|SiftMatchCU|FilterH|FilterV|ResizePyramid)\b[\w:]*:\s+out of memory$"),
    re.compile(r"\bCUDA error\b.*\bout of memory\b", re.IGNORECASE),
    re.compile(r"\b(?:cudaErrorMemoryAllocation|CUDA_ERROR_OUT_OF_MEMORY)\b"),
)


def gpu_out_of_memory_evidence(log_paths: Iterable[Path]) -> dict[str, object] | None:
    """Return the matching lines of COLMAP logs that prove a GPU out-of-memory failure, or None."""
    lines: list[str] = []
    count = 0
    logs: list[str] = []
    for path in log_paths:
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        found = False
        for raw in text.splitlines():
            line = _ANSI.sub("", raw).strip()
            if any(pattern.search(line) for pattern in _GPU_OOM_PATTERNS):
                count += 1
                found = True
                if len(lines) < 3 and line not in lines:
                    lines.append(line)
        if found:
            logs.append(Path(path).name)
    return {"matching_lines": count, "examples": lines, "logs": logs} if count else None


def classify_gpu_failure(error: BaseException, log_paths: Iterable[Path], stage_label: str) -> BaseException:
    """Replace a failed GPU stage's error by GpuOutOfMemoryError when its logs prove exhausted video memory.

    The stage still fails; only the explanation changes. Cancellations and non-ReconFrame errors are kept as is.
    """
    if isinstance(error, (JobCancelledError, GpuOutOfMemoryError)) or not isinstance(error, ReconFrameError):
        return error
    evidence = gpu_out_of_memory_evidence(log_paths)
    if evidence is None:
        return error
    oom = GpuOutOfMemoryError(
        f"{stage_label} ran out of GPU memory: COLMAP reported CUDA out-of-memory "
        f"({evidence['matching_lines']} log lines, e.g. {evidence['examples'][0]!r}; see logs/{evidence['logs'][0]}). "
        "No result was accepted. Video memory use depends on the selected settings, the images and the GPU. "
        f"Original failure: {type(error).__name__}"
    )
    oom.evidence = evidence
    return oom
