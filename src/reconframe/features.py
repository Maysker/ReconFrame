from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .colmap import discover_colmap, feature_extractor_command
from .config import ReconstructionConfig, load_config, load_run_config
from .database import validate_feature_database
from .errors import ReconFrameError
from .execution import check_cancelled, outcome_status
from .gpu_memory import classify_gpu_failure
from .inputs.verification import verify_audit
from .runner import CommandRunner
from .stages import StageStore
from .util.json_io import write_json
from .workspace import prepare_workspace, record_resolved_environment, software_environment


def _now() -> str:
    return datetime.now(UTC).isoformat()


def extract_features(
    *,
    image_directory: Path,
    audit_path: Path,
    output: Path,
    config_path: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    source = image_directory.expanduser().resolve(strict=True)
    audit_file = audit_path.expanduser().resolve(strict=True)
    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    if Path(audit.get("source_root", "")).resolve() != source:
        raise ReconFrameError(f"Audit source does not match requested image directory: {source}")
    verify_audit(audit_file)
    config = load_config(config_path)
    root, run, input_manifest = prepare_workspace(
        output, audit_path=audit_file, audit=audit, config=config, resume=resume
    )
    config = load_run_config(root, run["artifacts"])
    stages = StageStore(root / "state/stages.json")
    database = root / "colmap/database.db"

    installation = discover_colmap(config.colmap.executable)
    record_resolved_environment(root, run["artifacts"], config, installation)
    environment = software_environment()
    environment["colmap"] = installation.to_dict()
    write_json(root / "environment.json", environment)

    if stages.completed("feature_extraction", (database,)):
        details = validate_feature_database(database, input_manifest, config)
        run.pop("last_error", None)
        run.update(status="features_complete", updated_at=_now(), feature_extraction=details)
        write_json(root / "run.json", run)
        return run

    attempt = stages.begin("feature_extraction")
    attempt_database = root / "colmap" / f"database.attempt-{attempt:02d}.db"
    if attempt_database.exists():
        raise ReconFrameError(f"Refusing to overwrite existing attempt database: {attempt_database}")
    runner = CommandRunner(root)
    command_log_start = None
    try:
        for index, group in enumerate(input_manifest["camera_groups"], start=1):
            image_list = root / group["image_list"]
            command = feature_extractor_command(
                installation,
                config,
                database_path=attempt_database,
                image_path=source,
                image_list_path=image_list,
            )
            command_log_start = len(getattr(runner, "session_logs", ()))
            runner.run(command, f"feature_extraction_group_{index:04d}")
            command_log_start = None
        details = validate_feature_database(attempt_database, input_manifest, config)
        check_cancelled()
        os.replace(attempt_database, database)
        details = validate_feature_database(database, input_manifest, config)
        stages.complete("feature_extraction", ["colmap/database.db"], details)
    except BaseException as caught:
        logs = getattr(runner, "session_logs", ())
        if command_log_start is not None:
            logs = logs[command_log_start:]
        elif len(logs) != 1:
            # A validation failure across several groups does not identify the responsible command.
            logs = ()
        error = classify_gpu_failure(caught, logs, "Feature extraction")
        stages.fail("feature_extraction", error)
        run.update(status=outcome_status(error), updated_at=_now(), last_error=f"{type(error).__name__}: {error}")
        write_json(root / "run.json", run)
        if error is caught:
            raise
        raise error from caught
    run.pop("last_error", None)
    run.update(status="features_complete", updated_at=_now(), feature_extraction=details)
    write_json(root / "run.json", run)
    return run
