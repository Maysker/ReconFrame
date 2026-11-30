from __future__ import annotations

import threading
import uuid
from collections import deque
from datetime import UTC, datetime
from typing import Any, Callable

from .errors import JobCancelledError, JobConflictError, PipelineReviewRequired
from .execution import ExecutionContext, execution_context


def _now() -> str:
    return datetime.now(UTC).isoformat()


class JobController:
    """Runs at most one local operation in a background thread."""

    def __init__(self, recent_limit: int = 100):
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._shutting_down = False
        self._force_stopping = False
        self._stop_command: Callable[[], None] | None = None
        self._job: dict[str, Any] | None = None
        self._events: deque[dict[str, Any]] = deque(maxlen=recent_limit)
        self._sequence = 0

    def _emit(self, values: dict[str, Any]) -> None:
        with self._lock:
            self._sequence += 1
            event = {"sequence": self._sequence, "timestamp": _now(), **values}
            self._events.append(event)
            if self._job is not None:
                self._job["latest_event"] = event
                if values.get("kind") == "progress":
                    # Log lines replace latest_event constantly; keep the last real counter separately.
                    self._job["latest_progress"] = event

    def start(self, stage: str, operation: Callable[[], Any]) -> dict[str, Any]:
        with self._lock:
            if self._shutting_down:
                raise JobConflictError("ReconFrame is shutting down")
            if self._thread is not None and self._thread.is_alive():
                raise JobConflictError(f"A {self._job['stage']} job is already running")
            self._cancel = threading.Event()
            self._job = {
                "id": uuid.uuid4().hex,
                "stage": stage,
                "status": "running",
                "started_at": _now(),
                "finished_at": None,
                "error": None,
                "latest_event": None,
                "latest_progress": None,
            }
            job_id = self._job["id"]

            def target() -> None:
                context = ExecutionContext(stage=stage, cancel_event=self._cancel, emit=self._emit,
                                           track_command=self._track_command)
                self._emit({"stage": stage, "kind": "stage", "message": f"{stage} started"})
                try:
                    with execution_context(context):
                        operation()
                    status, error = "completed", None
                    self._emit({"stage": stage, "kind": "stage", "message": f"{stage} completed"})
                except PipelineReviewRequired as exc:
                    status, error = "review_required", None
                    self._emit({"stage": stage, "kind": "review", "message": str(exc)})
                except JobCancelledError as exc:
                    status, error = "cancelled", str(exc)
                    self._emit({"stage": stage, "kind": "stage", "message": str(exc)})
                except BaseException as exc:
                    status, error = "failed", f"{type(exc).__name__}: {exc}"
                    self._emit({"stage": stage, "kind": "error", "message": error})
                with self._lock:
                    if self._job is not None and self._job["id"] == job_id:
                        self._job.update(status=status, error=error, finished_at=_now())

            self._thread = threading.Thread(target=target, name=f"reconframe-{stage}", daemon=True)
            self._thread.start()
            return dict(self._job)

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if self._thread is None or not self._thread.is_alive() or self._job is None:
                raise JobConflictError("No reconstruction job is running")
            self._cancel.set()
            self._emit({"stage": self._job["stage"], "kind": "cancellation", "message": "Cancellation requested"})
            return dict(self._job)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            job = dict(self._job) if self._job is not None else None
            return {
                "active_job": job if job and job["status"] == "running" else None,
                "latest_job": job,
                "recent_events": list(self._events),
            }

    def wait(self, timeout: float | None = None) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _track_command(self, stop: Callable[[], None] | None) -> None:
        with self._lock:
            self._stop_command = stop
            if self._force_stopping and stop is not None:
                stop()

    def shutdown(self, timeout: float) -> bool:
        """Stop accepting jobs and give the active job time to cancel and persist its state."""
        with self._lock:
            self._shutting_down = True
            thread = self._thread
            if thread is None or not thread.is_alive():
                return True
            self.cancel()
        thread.join(timeout)
        if thread.is_alive():
            with self._lock:
                self._force_stopping = True
                if self._stop_command is not None:
                    self._stop_command()
            thread.join(1)
        return not thread.is_alive()
