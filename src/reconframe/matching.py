from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .colmap import discover_colmap, matcher_command
from .config import load_run_config
from .database import (
    copy_database_snapshot,
    promote_database,
    validate_feature_database,
    validate_matching_database,
)
from .errors import WorkspaceError
from .execution import check_cancelled, outcome_status
from .gpu_memory import classify_gpu_failure
from .runner import CommandRunner
from .stages import StageStore
from .util.json_io import write_json
from .workspace import record_resolved_environment, require_reconstruction_photos


def _now() -> str:
    return datetime.now(UTC).isoformat()


def run_matching(*, run_directory: Path, resume: bool = False) -> dict[str, Any]:
    root = run_directory.expanduser().resolve(strict=True)
    run_path = root / "run.json"
    if not run_path.is_file():
        raise WorkspaceError(f"Not a ReconFrame run directory: {root}")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    artifacts = run.get("artifacts", {})
    try:
        config_path = root / artifacts["requested_config"]
        input_manifest_path = root / artifacts["input_manifest"]
        state_path = root / artifacts["stage_state"]
        database = root / artifacts["database"]
    except KeyError as error:
        raise WorkspaceError(f"Run manifest lacks required artifact: {error}") from error
    config = load_run_config(root, artifacts)
    input_manifest = json.loads(input_manifest_path.read_text(encoding="utf-8"))
    stages = StageStore(state_path)
    if not stages.completed("feature_extraction", (database,)):
        raise WorkspaceError("Matching requires a completed feature_extraction stage")
    require_reconstruction_photos(len(input_manifest["images"]))
    feature_details = validate_feature_database(database, input_manifest, config)

    installation = discover_colmap(config.colmap.executable)
    record_resolved_environment(root, artifacts, config, installation)

    artifacts.setdefault("matching_diagnostics", "diagnostics/matching.json")
    run["artifacts"] = artifacts
    diagnostics_path = root / artifacts["matching_diagnostics"]
    if stages.completed("matching", (database, diagnostics_path)):
        matching_details = validate_matching_database(database, input_manifest, config)
        write_json(diagnostics_path, matching_details)
        run.pop("last_error", None)
        run.update(
            status="matching_complete",
            updated_at=_now(),
            feature_extraction=feature_details,
            matching=matching_details,
        )
        write_json(run_path, run)
        return run
    if root.exists() and not resume and stages.get("matching") is not None:
        raise WorkspaceError("Matching was already attempted; use --resume to make a new preserved attempt")

    attempt_number = stages.begin("matching")
    before_database = root / "colmap" / f"database.before-matching-{attempt_number:02d}.db"
    attempt_database = root / "colmap" / f"database.matching-attempt-{attempt_number:02d}.db"
    promotion_database = root / "colmap" / f"database.matching-promotion-{attempt_number:02d}.db"
    for path in (before_database, attempt_database, promotion_database):
        if path.exists():
            error = WorkspaceError(f"Refusing to overwrite existing matching artifact: {path}")
            stages.fail("matching", error)
            raise error
    runner = CommandRunner(root)
    try:
        copy_database_snapshot(database, before_database)
        copy_database_snapshot(before_database, attempt_database)
        runner.run(
            matcher_command(installation, config, database_path=attempt_database),
            f"matching_{config.matching.strategy}",
        )
        matching_details = validate_matching_database(attempt_database, input_manifest, config)
        copy_database_snapshot(attempt_database, promotion_database)
        validate_matching_database(promotion_database, input_manifest, config)
        check_cancelled()
        promote_database(promotion_database, database)
        matching_details = validate_matching_database(database, input_manifest, config)
        write_json(diagnostics_path, matching_details)
        stages.complete(
            "matching",
            [artifacts["database"], artifacts["matching_diagnostics"]],
            matching_details,
        )
    except BaseException as caught:
        error = classify_gpu_failure(caught, getattr(runner, "session_logs", ()), "Feature matching")
        stages.fail("matching", error)
        run.update(status=outcome_status(error), updated_at=_now(), last_error=f"{type(error).__name__}: {error}")
        write_json(run_path, run)
        if error is caught:
            raise
        raise error from caught
    run.pop("last_error", None)
    run.update(
        status="matching_complete",
        updated_at=_now(),
        feature_extraction=feature_details,
        matching=matching_details,
    )
    write_json(run_path, run)
    return run
