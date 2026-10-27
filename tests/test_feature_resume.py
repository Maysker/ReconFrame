from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from PIL import Image

import reconframe.features as feature_module
from reconframe.colmap import ColmapInstallation
from reconframe.features import extract_features
from reconframe.errors import DatabaseValidationError
from reconframe.inputs.audit import run_audit


def _write_valid_database(path: Path, image_name: str, width: int, height: int) -> None:
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE cameras(camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER);
        CREATE TABLE images(image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER);
        CREATE TABLE keypoints(image_id INTEGER PRIMARY KEY, rows INTEGER);
        CREATE TABLE descriptors(image_id INTEGER PRIMARY KEY, rows INTEGER);
        """
    )
    connection.execute("INSERT INTO cameras VALUES (1, 2, ?, ?)", (width, height))
    connection.execute("INSERT INTO images VALUES (1, ?, 1)", (image_name,))
    connection.execute("INSERT INTO keypoints VALUES (1, 25)")
    connection.execute("INSERT INTO descriptors VALUES (1, 25)")
    connection.commit()
    connection.close()


def test_completed_valid_feature_stage_is_skipped_on_resume(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "images"
    source.mkdir()
    Image.new("RGB", (20, 12), (10, 20, 30)).save(source / "one.jpg")
    audit_dir = tmp_path / "audit"
    run_audit(source, audit_dir)
    installation = ColmapInstallation("/fake/colmap", "4.2.0", "COLMAP 4.2.0", "hash", "configured")
    monkeypatch.setattr(feature_module, "discover_colmap", lambda _explicit: installation)

    calls: list[list[str]] = []

    class FakeRunner:
        def __init__(self, _root: Path):
            pass

        def run(self, command: list[str], _name: str) -> Path:
            calls.append(command)
            database = Path(command[command.index("--database_path") + 1])
            _write_valid_database(database, "one.jpg", 20, 12)
            return database

    monkeypatch.setattr(feature_module, "CommandRunner", FakeRunner)
    output = tmp_path / "run"
    first = extract_features(
        image_directory=source,
        audit_path=audit_dir / "audit.json",
        output=output,
    )
    assert first["status"] == "features_complete"
    assert len(calls) == 1

    class ForbiddenRunner:
        def __init__(self, _root: Path):
            raise AssertionError("Runner must not be created for a validated completed stage")

    monkeypatch.setattr(feature_module, "CommandRunner", ForbiddenRunner)
    second = extract_features(
        image_directory=source,
        audit_path=audit_dir / "audit.json",
        output=output,
        resume=True,
    )
    assert second["status"] == "features_complete"
    assert "last_error" not in second
    assert len(calls) == 1

    connection = sqlite3.connect(output / "colmap/database.db")
    connection.execute("DELETE FROM descriptors")
    connection.commit()
    connection.close()
    with pytest.raises(DatabaseValidationError, match="no descriptors"):
        extract_features(
            image_directory=source,
            audit_path=audit_dir / "audit.json",
            output=output,
            resume=True,
        )
    assert len(calls) == 1
