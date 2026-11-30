from __future__ import annotations

import json
import os
import queue
import signal
import shlex
import subprocess
import threading
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterator, Sequence

from .errors import ColmapError, JobCancelledError
from .execution import check_cancelled, current_execution, emit_event
from .progress import ColmapProgressParser
from .util.json_io import write_json


def _signal_command(process: subprocess.Popen[str], *, force: bool = False) -> None:
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
        elif force:
            process.kill()
        else:
            process.terminate()
    except ProcessLookupError:
        pass


def _stop_command(process: subprocess.Popen[str], name: str) -> None:
    emit_event(kind="cancellation", message=f"Terminating {name}", command=name)
    _signal_command(process)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        emit_event(kind="cancellation", message=f"Force-killing {name}", command=name)
    # The group can still contain live children after its leader has exited.
    if os.name == "posix" or process.poll() is None:
        _signal_command(process, force=True)
    process.wait(timeout=5)


@contextmanager
def _track_command(process: subprocess.Popen[str]) -> Iterator[None]:
    context = current_execution()
    track = context.track_command if context is not None else None
    try:
        if track is not None:
            track(lambda: _signal_command(process, force=True))
        yield
    except BaseException:
        _signal_command(process, force=True)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        raise
    finally:
        if track is not None:
            track(None)


class CommandRunner:
    def __init__(self, run_root: Path):
        self.run_root = run_root
        self.logs = run_root / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.commands_path = self.logs / "commands.json"
        self.commands = (
            json.loads(self.commands_path.read_text(encoding="utf-8"))
            if self.commands_path.exists()
            else {"schema_version": 1, "commands": []}
        )
        self.session_logs: list[Path] = []

    def run(self, command: Sequence[str | Path], name: str) -> Path:
        check_cancelled()
        argv = [str(value) for value in command]
        attempt = 1 + sum(1 for record in self.commands["commands"] if record["name"] == name)
        log_name = f"{name}.attempt-{attempt:02d}.log"
        log_path = self.logs / log_name
        self.session_logs.append(log_path)
        record = {
            "name": name,
            "attempt": attempt,
            "argv": argv,
            "shell_escaped": shlex.join(argv),
            "working_directory": ".",
            "log": f"logs/{log_name}",
            "started_at": datetime.now(UTC).isoformat(),
            "finished_at": None,
            "exit_status": None,
        }
        self.commands["commands"].append(record)
        write_json(self.commands_path, self.commands)
        emit_event(kind="command", message=f"Starting {name}", command=name, attempt=attempt)
        with log_path.open("w", encoding="utf-8") as log, ExitStack() as command_scope:
            log.write(f"COMMAND: {record['shell_escaped']}\n\n")
            log.flush()
            check_cancelled()
            try:
                process = subprocess.Popen(
                    argv,
                    cwd=self.run_root,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                    env=os.environ.copy(),
                    start_new_session=True,
                )
            except OSError as error:
                record["finished_at"] = datetime.now(UTC).isoformat()
                record["exit_status"] = -1
                write_json(self.commands_path, self.commands)
                raise ColmapError(f"Could not start COLMAP command {name!r}: {error}") from error
            command_scope.enter_context(_track_command(process))
            assert process.stdout is not None
            lines: queue.Queue[str | None] = queue.Queue()

            def read_output() -> None:
                try:
                    for line in process.stdout:
                        lines.put(line)
                finally:
                    lines.put(None)

            reader = threading.Thread(target=read_output, name=f"reconframe-output-{name}", daemon=True)
            reader.start()
            parser = ColmapProgressParser(name)
            context = current_execution()
            cancelled = False
            output_finished = False
            while True:
                if not cancelled and context is not None and context.cancel_event.is_set():
                    cancelled = True
                    _stop_command(process, name)
                if output_finished and process.poll() is not None:
                    break
                try:
                    line = lines.get(timeout=0.1)
                except queue.Empty:
                    if cancelled:
                        break
                    continue
                if line is None:
                    output_finished = True
                    continue
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
                stripped = line.rstrip()
                if stripped:
                    emit_event(kind="log", message=stripped, command=name)
                    progress = parser.parse(stripped)
                    if progress is not None:
                        emit_event(command=name, **progress)
            reader.join(timeout=1)
            returncode = process.wait()
        record["finished_at"] = datetime.now(UTC).isoformat()
        record["exit_status"] = returncode
        write_json(self.commands_path, self.commands)
        if cancelled:
            raise JobCancelledError(f"{name} was cancelled; attempt output and log were preserved")
        check_cancelled()
        if returncode != 0:
            raise ColmapError(
                f"COLMAP command {name!r} failed with exit status {returncode}; see logs/{log_name}"
            )
        return log_path
