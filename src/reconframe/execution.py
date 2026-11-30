from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Event
from typing import Any, Callable, Iterator

from .errors import JobCancelledError


EventCallback = Callable[[dict[str, Any]], None]


@dataclass(frozen=True)
class ExecutionContext:
    stage: str
    cancel_event: Event
    emit: EventCallback
    track_command: Callable[[Callable[[], None] | None], None] | None = None


_CONTEXT: ContextVar[ExecutionContext | None] = ContextVar("reconframe_execution", default=None)
_EVENT_STAGE: ContextVar[str | None] = ContextVar("reconframe_event_stage", default=None)


@contextmanager
def execution_context(context: ExecutionContext) -> Iterator[None]:
    token = _CONTEXT.set(context)
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def current_execution() -> ExecutionContext | None:
    return _CONTEXT.get()


@contextmanager
def stage_scope(stage: str) -> Iterator[None]:
    """Associate nested backend progress events with an orchestrated stage."""
    token = _EVENT_STAGE.set(stage)
    try:
        yield
    finally:
        _EVENT_STAGE.reset(token)


def check_cancelled() -> None:
    context = current_execution()
    if context is not None and context.cancel_event.is_set():
        raise JobCancelledError(f"{context.stage} was cancelled")


def outcome_status(error: BaseException) -> str:
    return "cancelled" if isinstance(error, JobCancelledError) else "failed"


def emit_event(**values: Any) -> None:
    context = current_execution()
    if context is not None:
        context.emit({"stage": _EVENT_STAGE.get() or context.stage, **values})
