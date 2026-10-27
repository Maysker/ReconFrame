from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


_VIEW = re.compile(r"Processing view\s+(\d+)\s*/\s*(\d+)")
_FUSION = re.compile(r"Fusing image\s+\[(\d+)\s*/\s*(\d+)\]")
_BRACKET_PROGRESS = re.compile(r"(?:Processed file|Undistorting image)\s+\[(\d+)\s*/\s*(\d+)\]")
_REGISTERED = re.compile(r"Registered images:\s*(\d+)")


@dataclass
class ColmapProgressParser:
    stage: str
    phase: str | None = None

    def parse(self, line: str) -> dict[str, Any] | None:
        lowered = line.lower()
        if "geom_consistency: 0" in lowered:
            self.phase = "Photometric consistency"
        elif "geom_consistency: 1" in lowered:
            self.phase = "Geometric consistency"
        match = _VIEW.search(line)
        if match:
            current, total = map(int, match.groups())
            phase = self.phase or "PatchMatch stereo"
            return {"kind": "progress", "phase": phase, "current": current, "total": total,
                    "message": f"{phase}: {current} / {total} images"}
        match = _FUSION.search(line)
        if match:
            current, total = map(int, match.groups())
            return {"kind": "progress", "phase": "Stereo fusion", "current": current, "total": total,
                    "message": f"Stereo fusion: {current} / {total} images"}
        match = _BRACKET_PROGRESS.search(line)
        if match:
            current, total = map(int, match.groups())
            return {"kind": "progress", "current": current, "total": total,
                    "message": f"{current} / {total} images"}
        match = _REGISTERED.search(line)
        if match:
            current = int(match.group(1))
            return {"kind": "progress", "phase": "Sparse reconstruction", "current": current,
                    "total": None, "message": f"Sparse reconstruction: {current} images registered"}
        return None
