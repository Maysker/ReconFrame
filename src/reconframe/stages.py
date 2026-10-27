from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .errors import JobCancelledError, WorkspaceError
from .util.json_io import write_json


def _now() -> str:
    return datetime.now(UTC).isoformat()


class StageStore:
    def __init__(self, path: Path):
        self.path = path
        self.data = (
            json.loads(path.read_text(encoding="utf-8"))
            if path.exists()
            else {"schema_version": 1, "stages": {}}
        )

    def save(self) -> None:
        write_json(self.path, self.data)

    def get(self, name: str) -> dict[str, Any] | None:
        return self.data["stages"].get(name)

    def completed(self, name: str, required_paths: tuple[Path, ...] = ()) -> bool:
        stage = self.get(name)
        if not stage or stage.get("status") != "completed":
            return False
        missing = [str(path) for path in required_paths if not path.exists()]
        if missing:
            raise WorkspaceError(
                f"Stage {name!r} is recorded complete but output is missing: {', '.join(missing)}"
            )
        return True

    def begin(self, name: str) -> int:
        previous = self.get(name) or {}
        attempt = int(previous.get("attempt", 0)) + 1
        attempts = list(previous.get("attempts", []))
        if previous.get("status"):
            attempts.append({key: value for key, value in previous.items() if key != "attempts"})
        self.data["stages"][name] = {
            "status": "running",
            "attempt": attempt,
            "attempts": attempts,
            "started_at": _now(),
            "finished_at": None,
            "outputs": previous.get("outputs", []),
            "details": previous.get("details"),
            "error": None,
        }
        self.save()
        return attempt

    def complete(self, name: str, outputs: list[str], details: dict[str, Any] | None = None) -> None:
        stage = self.data["stages"].setdefault(name, {})
        stage.update(
            {
                "status": "completed",
                "finished_at": _now(),
                "outputs": outputs,
                "details": details,
                "error": None,
            }
        )
        self.save()

    def fail(self, name: str, error: BaseException) -> None:
        stage = self.data["stages"].setdefault(name, {})
        stage.update(
            {
                "status": "cancelled" if isinstance(error, JobCancelledError) else "failed",
                "finished_at": _now(),
                "error": f"{type(error).__name__}: {error}",
            }
        )
        self.save()
