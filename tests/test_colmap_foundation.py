from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from reconframe.colmap import ColmapInstallation, discover_colmap, feature_extractor_command, image_undistorter_command, mapper_command, matcher_command, patch_match_command, stereo_fusion_command
from reconframe.config import ReconstructionConfig, config_from_dict
from reconframe.database import validate_feature_database
from reconframe.errors import ColmapError, DatabaseValidationError
from reconframe.util.hashing import sha256_file
from reconframe.workspace import build_input_manifest, prepare_workspace


def _audit(source: Path) -> dict:
    images = [
        {
            "relative_path": "a.jpg",
            "decode_success": True,
            "sha256": "a" * 64,
            "file_size_bytes": 10,
            "width": 100,
            "height": 80,
            "proposed_camera_group": "group-a",
        },
        {
            "relative_path": "nested/b.jpg",
            "decode_success": True,
            "sha256": "b" * 64,
            "file_size_bytes": 20,
            "width": 200,
            "height": 160,
            "proposed_camera_group": "group-b",
        },
    ]
    return {
        "schema_version": 1,
        "source_root": str(source),
        "finished_at": "2026-01-01T00:00:00+00:00",
        "images": images,
        "camera_groups": [
            {"group_id": "group-a", "confidence": "high", "images": ["a.jpg"]},
            {"group_id": "group-b", "confidence": "high", "images": ["nested/b.jpg"]},
        ],
    }


def _database(path: Path, *, wrong_assignment: bool = False) -> None:
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE cameras(camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER);
        CREATE TABLE images(image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER);
        CREATE TABLE keypoints(image_id INTEGER PRIMARY KEY, rows INTEGER);
        CREATE TABLE descriptors(image_id INTEGER PRIMARY KEY, rows INTEGER);
        """
    )
    connection.executemany("INSERT INTO cameras VALUES (?, ?, ?, ?)", [(1, 2, 100, 80), (2, 2, 200, 160)])
    connection.executemany(
        "INSERT INTO images VALUES (?, ?, ?)",
        [(1, "a.jpg", 1), (2, "nested/b.jpg", 1 if wrong_assignment else 2)],
    )
    connection.executemany("INSERT INTO keypoints VALUES (?, ?)", [(1, 20), (2, 30)])
    connection.executemany("INSERT INTO descriptors VALUES (?, ?)", [(1, 20), (2, 30)])
    connection.commit()
    connection.close()


def test_explicit_colmap_discovery_records_version_and_hash(tmp_path: Path) -> None:
    executable = tmp_path / "colmap"
    executable.write_text("#!/bin/sh\nprintf 'COLMAP 9.9.1 (Commit test with CUDA)\\n'\n", encoding="utf-8")
    executable.chmod(0o755)
    result = discover_colmap(str(executable))
    assert result.version == "9.9.1"
    assert result.source == "configured"
    assert result.sha256 == sha256_file(executable)


def test_colmap_discovery_fails_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("reconframe.colmap.shutil.which", lambda _name: None)
    with pytest.raises(ColmapError, match="PATH"):
        discover_colmap()


def test_colmap_discovery_uses_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executable = tmp_path / "colmap"
    executable.write_text("#!/bin/sh\nprintf 'COLMAP 3.12.6 (Commit path-test)\\n'\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setattr("reconframe.colmap.shutil.which", lambda _name: str(executable))
    result = discover_colmap()
    assert result.executable == str(executable.resolve())
    assert result.version == "3.12.6"
    assert result.source == "PATH"


def test_feature_command_contains_resolved_group_and_quality_settings(tmp_path: Path) -> None:
    install = ColmapInstallation("/opt/colmap", "4.2.0", "COLMAP 4.2.0", "hash", "configured")
    command = feature_extractor_command(
        install,
        ReconstructionConfig(),
        database_path=tmp_path / "database.db",
        image_path=tmp_path / "images",
        image_list_path=tmp_path / "group.txt",
    )
    assert command[:2] == ["/opt/colmap", "feature_extractor"]
    assert command[command.index("--ImageReader.single_camera") + 1] == "1"
    assert command[command.index("--ImageReader.camera_model") + 1] == "SIMPLE_RADIAL"
    assert command[command.index("--FeatureExtraction.max_image_size") + 1] == "3200"
    assert command[command.index("--SiftExtraction.max_num_features") + 1] == "8192"


def test_exhaustive_matcher_command(tmp_path: Path) -> None:
    install = ColmapInstallation("/opt/colmap", "4.2.0", "COLMAP 4.2.0", "hash", "configured")
    command = matcher_command(install, ReconstructionConfig(), database_path=tmp_path / "database.db")
    assert command[:2] == ["/opt/colmap", "exhaustive_matcher"]
    assert command[command.index("--FeatureMatching.guided_matching") + 1] == "0"
    assert command[command.index("--SiftMatching.max_ratio") + 1] == "0.8"
    assert "--SequentialMatching.overlap" not in command


def test_sequential_matcher_command(tmp_path: Path) -> None:
    install = ColmapInstallation("/opt/colmap", "4.2.0", "COLMAP 4.2.0", "hash", "configured")
    config = config_from_dict(
        {
            "matching": {
                "strategy": "sequential",
                "use_gpu": False,
                "sequential_overlap": 7,
                "sequential_quadratic_overlap": False,
            }
        }
    )
    command = matcher_command(install, config, database_path=tmp_path / "database.db")
    assert command[:2] == ["/opt/colmap", "sequential_matcher"]
    assert command[command.index("--FeatureMatching.use_gpu") + 1] == "0"
    assert command[command.index("--SequentialMatching.overlap") + 1] == "7"
    assert command[command.index("--SequentialMatching.quadratic_overlap") + 1] == "0"
    assert command[command.index("--SequentialMatching.loop_detection") + 1] == "0"


def test_mapper_command_contains_product_settings(tmp_path: Path) -> None:
    install = ColmapInstallation("/opt/colmap", "4.2.0", "COLMAP 4.2.0", "hash", "configured")
    config = config_from_dict({"mapper": {"max_num_models": 8, "min_model_size": 4, "num_threads": 2}})
    command = mapper_command(install, config, database_path=tmp_path / "database.db", image_path=tmp_path / "images", output_path=tmp_path / "sparse-attempt-01")
    assert command[:2] == ["/opt/colmap", "mapper"]
    assert command[command.index("--Mapper.max_num_models") + 1] == "8"
    assert command[command.index("--Mapper.min_model_size") + 1] == "4"
    assert command[command.index("--Mapper.num_threads") + 1] == "2"
    assert command[command.index("--Mapper.random_seed") + 1] == "0"


def test_image_undistorter_command_contains_dense_settings(tmp_path: Path) -> None:
    install = ColmapInstallation("/opt/colmap", "4.2.0", "COLMAP 4.2.0", "hash", "configured")
    config = config_from_dict({"dense": {"max_image_size": 2400, "copy_policy": "HARD_LINK", "num_threads": 3}})
    command = image_undistorter_command(install, config, image_path=tmp_path / "images", input_path=tmp_path / "sparse/0", output_path=tmp_path / "dense-attempt-01")
    assert command[:2] == ["/opt/colmap", "image_undistorter"]
    assert command[command.index("--output_type") + 1] == "COLMAP"
    assert command[command.index("--copy_policy") + 1] == "HARD_LINK"
    assert command[command.index("--max_image_size") + 1] == "2400"
    assert command[command.index("--num_threads") + 1] == "3"


def test_patch_match_command_contains_resolved_product_settings(tmp_path: Path) -> None:
    install = ColmapInstallation("/opt/colmap", "4.2.0", "COLMAP 4.2.0 with CUDA", "hash", "configured")
    config = config_from_dict({"patch_match": {"consistency_mode": "photometric", "gpu_index": "2", "max_image_size": 2400, "cache_size_gib": 6}})
    command = patch_match_command(install, config, workspace_path=tmp_path / "patchmatch-attempt-01")
    assert command[:2] == ["/opt/colmap", "patch_match_stereo"]
    assert command[command.index("--PatchMatchStereo.geom_consistency") + 1] == "0"
    assert command[command.index("--PatchMatchStereo.gpu_index") + 1] == "2"
    assert command[command.index("--PatchMatchStereo.max_image_size") + 1] == "2400"
    assert command[command.index("--PatchMatchStereo.cache_size") + 1] == "6"
    assert command[command.index("--PatchMatchStereo.write_consistency_graph") + 1] == "0"


@pytest.mark.parametrize("input_type", ["geometric", "photometric"])
def test_stereo_fusion_command_contains_product_settings(tmp_path: Path, input_type: str) -> None:
    install = ColmapInstallation("/opt/colmap", "4.2.0", "COLMAP 4.2.0", "hash", "configured")
    settings = {
        "input_type": input_type,
        "min_num_pixels": 7,
        "max_reprojection_error": 1.5,
        "max_depth_error": 0.02,
        "max_normal_error": 8.0,
    }
    command = stereo_fusion_command(
        install,
        workspace_path=tmp_path / "dense-stereo",
        output_path=tmp_path / "attempt/cloud.ply",
        settings=settings,
    )
    assert command[:2] == ["/opt/colmap", "stereo_fusion"]
    assert command[command.index("--input_type") + 1] == input_type
    assert command[command.index("--output_type") + 1] == "PLY"
    assert command[command.index("--StereoFusion.min_num_pixels") + 1] == "7"
    assert command[command.index("--StereoFusion.max_reproj_error") + 1] == "1.5"
    assert command[command.index("--StereoFusion.max_depth_error") + 1] == "0.02"
    assert command[command.index("--StereoFusion.max_normal_error") + 1] == "8.0"


def test_workspace_uses_relative_artifacts_and_writes_group_lists(tmp_path: Path) -> None:
    source = tmp_path / "images"
    source.mkdir()
    audit = _audit(source)
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    root, run, manifest = prepare_workspace(
        tmp_path / "run",
        audit_path=audit_path,
        audit=audit,
        config=ReconstructionConfig(),
        resume=False,
    )
    assert all(not Path(value).is_absolute() for value in run["artifacts"].values())
    assert [group["image_list"] for group in manifest["camera_groups"]] == [
        "input/camera_groups/0001.txt",
        "input/camera_groups/0002.txt",
    ]
    assert (root / "input/camera_groups/0002.txt").read_text() == "nested/b.jpg\n"
    assert (root / run["artifacts"]["requested_config"]).is_file()
    assert (root / run["artifacts"]["requested_runtime"]).is_file()
    assert (root / "state").is_dir()
    assert (root / "logs").is_dir()


def test_database_validation_supports_multiple_camera_groups(tmp_path: Path) -> None:
    source = tmp_path / "images"
    manifest = build_input_manifest(_audit(source))
    database = tmp_path / "database.db"
    _database(database)
    result = validate_feature_database(database, manifest, ReconstructionConfig())
    assert result == {
        "image_count": 2,
        "camera_count": 2,
        "total_keypoints": 50,
        "camera_group_mapping": {"group-a": 1, "group-b": 2},
    }


def test_database_validation_rejects_group_assignment_mismatch(tmp_path: Path) -> None:
    source = tmp_path / "images"
    manifest = build_input_manifest(_audit(source))
    database = tmp_path / "database.db"
    _database(database, wrong_assignment=True)
    with pytest.raises(DatabaseValidationError, match="Distinct audit camera groups"):
        validate_feature_database(database, manifest, ReconstructionConfig())
