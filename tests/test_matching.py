from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

import reconframe.matching as matching_module
from reconframe.colmap import ColmapInstallation
from reconframe.config import ReconstructionConfig
from reconframe.database import copy_database_snapshot, image_ids_to_pair_id, validate_feature_database, validate_matching_database
from reconframe.errors import ColmapError, DatabaseValidationError, WorkspaceError
from reconframe.matching import run_matching
from reconframe.util.hashing import sha256_file


def _manifest() -> dict:
    return {
        "schema_version": 1,
        "source_root": "/read-only/images",
        "images": [
            {
                "relative_path": "one.jpg",
                "sha256": "a" * 64,
                "file_size_bytes": 1,
                "width": 100,
                "height": 80,
                "camera_group": "camera-a",
            },
            {
                "relative_path": "two.jpg",
                "sha256": "b" * 64,
                "file_size_bytes": 1,
                "width": 100,
                "height": 80,
                "camera_group": "camera-a",
            },
        ],
        "camera_groups": [
            {"group_id": "camera-a", "images": ["one.jpg", "two.jpg"], "image_list": "input/camera_groups/0001.txt"}
        ],
    }


def _database(path: Path, *, raw_rows: int | None = None, verified_rows: int | None = None) -> None:
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE cameras(camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER);
        CREATE TABLE images(image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER);
        CREATE TABLE keypoints(image_id INTEGER PRIMARY KEY, rows INTEGER);
        CREATE TABLE descriptors(image_id INTEGER PRIMARY KEY, rows INTEGER);
        CREATE TABLE matches(pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);
        CREATE TABLE two_view_geometries(pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);
        """
    )
    connection.execute("INSERT INTO cameras VALUES (1, 2, 100, 80)")
    connection.executemany("INSERT INTO images VALUES (?, ?, 1)", [(1, "one.jpg"), (2, "two.jpg")])
    connection.executemany("INSERT INTO keypoints VALUES (?, 20)", [(1,), (2,)])
    connection.executemany("INSERT INTO descriptors VALUES (?, 20)", [(1,), (2,)])
    pair_id = image_ids_to_pair_id(1, 2)
    if raw_rows is not None:
        connection.execute(
            "INSERT INTO matches VALUES (?, ?, 2, ?)",
            (pair_id, raw_rows, sqlite3.Binary(bytes(raw_rows * 8))),
        )
    if verified_rows is not None:
        connection.execute(
            "INSERT INTO two_view_geometries VALUES (?, ?, 2, ?)",
            (pair_id, verified_rows, sqlite3.Binary(bytes(verified_rows * 8))),
        )
    connection.commit()
    connection.close()


def _add_matches(path: Path, raw_rows: int = 7, verified_rows: int = 5) -> None:
    connection = sqlite3.connect(path)
    pair_id = image_ids_to_pair_id(1, 2)
    connection.execute(
        "INSERT INTO matches VALUES (?, ?, 2, ?)",
        (pair_id, raw_rows, sqlite3.Binary(bytes(raw_rows * 8))),
    )
    connection.execute(
        "INSERT INTO two_view_geometries VALUES (?, ?, 2, ?)",
        (pair_id, verified_rows, sqlite3.Binary(bytes(verified_rows * 8))),
    )
    connection.commit()
    connection.close()


def _run_directory(root: Path) -> Path:
    for relative in ("config", "input", "state", "logs", "colmap"):
        (root / relative).mkdir(parents=True, exist_ok=True)
    artifacts = {
        "requested_config": "config/requested.json",
        "resolved_config": "config/resolved.json",
        "input_manifest": "input/manifest.json",
        "stage_state": "state/stages.json",
        "database": "colmap/database.db",
        "commands": "logs/commands.json",
    }
    (root / "run.json").write_text(
        json.dumps({"schema_version": 1, "status": "features_complete", "artifacts": artifacts}),
        encoding="utf-8",
    )
    (root / "config/requested.json").write_text(
        json.dumps(ReconstructionConfig().to_dict()), encoding="utf-8"
    )
    (root / "input/manifest.json").write_text(json.dumps(_manifest()), encoding="utf-8")
    (root / "state/stages.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stages": {
                    "feature_extraction": {
                        "status": "completed",
                        "attempt": 1,
                        "outputs": ["colmap/database.db"],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    _database(root / "colmap/database.db")
    return root


def test_matching_validation_and_connectivity_diagnostics(tmp_path: Path) -> None:
    database = tmp_path / "database.db"
    _database(database, raw_rows=7, verified_rows=5)
    summary = validate_matching_database(database, _manifest(), ReconstructionConfig())
    assert summary["image_count"] == 2
    assert summary["maximum_possible_pair_count"] == 1
    assert summary["raw_matched_pair_count"] == 1
    assert summary["geometrically_verified_pair_count"] == 1
    assert summary["total_raw_correspondences"] == 7
    assert summary["total_verified_inliers"] == 5
    assert summary["sqlite_integrity"] == "ok"
    assert summary["per_image_connectivity"][0]["raw_matched_image_ids"] == [2]
    assert summary["per_image_connectivity"][1]["verified_image_ids"] == [1]


def test_database_validation_and_snapshot_encode_file_uri(tmp_path: Path, monkeypatch) -> None:
    directory = tmp_path / "run #1 ? %20"
    directory.mkdir()
    monkeypatch.chdir(tmp_path)
    source = Path(directory.name, "features #? %23.db")
    destination = Path(directory.name, "snapshot #? %.db")
    _database(source, raw_rows=7, verified_rows=5)
    before = source.read_bytes()
    config = ReconstructionConfig()
    assert validate_feature_database(source, _manifest(), config)["image_count"] == 2
    assert validate_matching_database(source, _manifest(), config)["geometrically_verified_pair_count"] == 1
    copy_database_snapshot(source, destination)
    assert validate_matching_database(destination, _manifest(), config)["total_verified_inliers"] == 5
    with pytest.raises(FileExistsError):
        copy_database_snapshot(source, destination)
    assert source.read_bytes() == before
    missing = directory / "missing #?.db"
    with pytest.raises(sqlite3.OperationalError):
        copy_database_snapshot(missing, directory / "absent snapshot.db")
    assert set(directory.iterdir()) == {tmp_path / source, tmp_path / destination}


def test_matching_refuses_single_photo_before_invoking_colmap(tmp_path: Path, monkeypatch) -> None:
    run = _run_directory(tmp_path / "run")
    manifest = _manifest()
    manifest["images"].pop()
    (run / "input/manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(matching_module, "discover_colmap", lambda *_: pytest.fail("must reject before COLMAP"))
    with pytest.raises(WorkspaceError, match="at least two usable photographs"):
        run_matching(run_directory=run)


def test_matching_validation_rejects_missing_matches(tmp_path: Path) -> None:
    database = tmp_path / "database.db"
    _database(database, verified_rows=5)
    with pytest.raises(DatabaseValidationError, match="No non-empty raw match"):
        validate_matching_database(database, _manifest(), ReconstructionConfig())


def test_matching_validation_rejects_missing_two_view_geometry(tmp_path: Path) -> None:
    database = tmp_path / "database.db"
    _database(database, raw_rows=7)
    with pytest.raises(DatabaseValidationError, match="No non-empty geometrically verified"):
        validate_matching_database(database, _manifest(), ReconstructionConfig())


def test_matching_requires_completed_feature_stage(tmp_path: Path) -> None:
    run = _run_directory(tmp_path / "run")
    state_path = run / "state/stages.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["stages"]["feature_extraction"]["status"] = "failed"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(WorkspaceError, match="completed feature_extraction"):
        run_matching(run_directory=run)


def test_failed_attempt_preserves_canonical_database_then_resume_and_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run_directory(tmp_path / "run")
    canonical = run / "colmap/database.db"
    original_hash = sha256_file(canonical)
    installation = ColmapInstallation("/fake/colmap", "4.2.0", "COLMAP 4.2.0", "hash", "configured")
    monkeypatch.setattr(matching_module, "discover_colmap", lambda _explicit: installation)

    class FailingRunner:
        def __init__(self, _root: Path):
            pass

        def run(self, command: list[str], _name: str) -> Path:
            attempt = Path(command[command.index("--database_path") + 1])
            _add_matches(attempt)
            raise ColmapError("synthetic matcher failure")

    monkeypatch.setattr(matching_module, "CommandRunner", FailingRunner)
    with pytest.raises(ColmapError, match="synthetic"):
        run_matching(run_directory=run)
    assert sha256_file(canonical) == original_hash
    assert (run / "colmap/database.before-matching-01.db").is_file()
    assert (run / "colmap/database.matching-attempt-01.db").is_file()
    with pytest.raises(WorkspaceError, match="use --resume"):
        run_matching(run_directory=run)

    calls = 0

    class SuccessfulRunner:
        def __init__(self, _root: Path):
            pass

        def run(self, command: list[str], _name: str) -> Path:
            nonlocal calls
            calls += 1
            attempt = Path(command[command.index("--database_path") + 1])
            _add_matches(attempt)
            return attempt

    monkeypatch.setattr(matching_module, "CommandRunner", SuccessfulRunner)
    result = run_matching(run_directory=run, resume=True)
    assert result["status"] == "matching_complete"
    assert result["matching"]["geometrically_verified_pair_count"] == 1
    assert calls == 1
    state = json.loads((run / "state/stages.json").read_text(encoding="utf-8"))["stages"]["matching"]
    assert state["attempt"] == 2
    assert state["attempts"][0]["status"] == "failed"
    validate_matching_database(canonical, _manifest(), ReconstructionConfig())

    class ForbiddenRunner:
        def __init__(self, _root: Path):
            raise AssertionError("Validated completed matching must be skipped")

    monkeypatch.setattr(matching_module, "CommandRunner", ForbiddenRunner)
    resumed = run_matching(run_directory=run, resume=True)
    assert resumed["status"] == "matching_complete"
    assert calls == 1

    connection = sqlite3.connect(canonical)
    connection.execute("DELETE FROM two_view_geometries")
    connection.commit()
    connection.close()
    with pytest.raises(DatabaseValidationError, match="No non-empty geometrically verified"):
        run_matching(run_directory=run, resume=True)
