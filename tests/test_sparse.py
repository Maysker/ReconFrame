from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

import reconframe.sparse as sparse_module
from reconframe.colmap import ColmapInstallation
from reconframe.config import ReconstructionConfig
from reconframe.database import image_ids_to_pair_id
from reconframe.errors import ColmapError, SparseModelError, WorkspaceError
from reconframe.sparse import reconstruct_sparse, select_sparse_model
from reconframe.sparse_model import analyze_model


def _write_model(path: Path, images: list[tuple[int, str, list[float]]], *, bad_camera: bool = False) -> None:
    path.mkdir(parents=True)
    (path / "cameras.txt").write_text("1 SIMPLE_RADIAL 100 80 50 50 40 0.01\n", encoding="utf-8")
    image_lines = []
    tracks = []
    for index, (image_id, name, tvec) in enumerate(images):
        image_lines.extend([
            f"{image_id} 1 0 0 0 {tvec[0]} {tvec[1]} {tvec[2]} {99 if bad_camera else 1} {name}",
            "10 20 7",
        ])
        tracks.extend([str(image_id), "0"])
    (path / "images.txt").write_text("\n".join(image_lines) + "\n", encoding="utf-8")
    (path / "points3D.txt").write_text("7 0 0 1 255 0 0 0.5 " + " ".join(tracks) + "\n", encoding="utf-8")


def _database(path: Path) -> None:
    connection = sqlite3.connect(path)
    connection.executescript("""
        CREATE TABLE cameras(camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER);
        CREATE TABLE images(image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER);
        CREATE TABLE keypoints(image_id INTEGER PRIMARY KEY, rows INTEGER);
        CREATE TABLE descriptors(image_id INTEGER PRIMARY KEY, rows INTEGER);
        CREATE TABLE matches(pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);
        CREATE TABLE two_view_geometries(pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);
    """)
    connection.execute("INSERT INTO cameras VALUES (1, 2, 100, 80)")
    connection.executemany("INSERT INTO images VALUES (?, ?, 1)", [(1, "one.jpg"), (2, "two.jpg")])
    connection.executemany("INSERT INTO keypoints VALUES (?, 20)", [(1,), (2,)])
    connection.executemany("INSERT INTO descriptors VALUES (?, 20)", [(1,), (2,)])
    pair = image_ids_to_pair_id(1, 2)
    connection.execute("INSERT INTO matches VALUES (?, 5, 2, ?)", (pair, sqlite3.Binary(bytes(40))))
    connection.execute("INSERT INTO two_view_geometries VALUES (?, 4, 2, ?)", (pair, sqlite3.Binary(bytes(32))))
    connection.commit()
    connection.close()


def _run(root: Path, *, matching_complete: bool = True) -> Path:
    source = root / "source"
    source.mkdir(parents=True)
    for relative in ("config", "input", "state", "logs", "colmap"):
        (root / relative).mkdir(exist_ok=True)
    artifacts = {"requested_config": "config/requested.json", "resolved_config": "config/resolved.json", "input_manifest": "input/manifest.json", "stage_state": "state/stages.json", "database": "colmap/database.db", "commands": "logs/commands.json"}
    (root / "run.json").write_text(json.dumps({"schema_version": 1, "status": "matching_complete", "artifacts": artifacts}), encoding="utf-8")
    (root / "config/requested.json").write_text(json.dumps(ReconstructionConfig().to_dict()), encoding="utf-8")
    manifest = {"schema_version": 1, "source_root": str(source), "images": [
        {"relative_path": "one.jpg", "width": 100, "height": 80, "camera_group": "camera-a"},
        {"relative_path": "two.jpg", "width": 100, "height": 80, "camera_group": "camera-a"},
    ], "camera_groups": [{"group_id": "camera-a", "images": ["one.jpg", "two.jpg"]}]}
    (root / "input/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    stages = {"schema_version": 1, "stages": {"feature_extraction": {"status": "completed", "attempt": 1}, "matching": {"status": "completed" if matching_complete else "failed", "attempt": 1}}}
    (root / "state/stages.json").write_text(json.dumps(stages), encoding="utf-8")
    _database(root / "colmap/database.db")
    return root


def _installation(monkeypatch: pytest.MonkeyPatch) -> None:
    installation = ColmapInstallation("/fake/colmap", "4.2.0", "COLMAP 4.2.0", "hash", "configured")
    monkeypatch.setattr(sparse_module, "discover_colmap", lambda _explicit: installation)


def test_sparse_stage_requires_completed_matching(tmp_path: Path) -> None:
    run = _run(tmp_path / "run", matching_complete=False)
    with pytest.raises(WorkspaceError, match="completed matching"):
        reconstruct_sparse(run_directory=run)


def test_zero_model_failure_preserves_attempt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _run(tmp_path / "run")
    _installation(monkeypatch)
    class EmptyRunner:
        def __init__(self, _root: Path): pass
        def run(self, _command: list[str], _name: str) -> Path: return run
    monkeypatch.setattr(sparse_module, "CommandRunner", EmptyRunner)
    with pytest.raises(SparseModelError, match="zero sparse models"):
        reconstruct_sparse(run_directory=run)
    assert (run / "colmap/sparse-attempt-01").is_dir()
    assert not (run / "colmap/sparse").exists()
    state = json.loads((run / "state/stages.json").read_text())["stages"]["sparse_reconstruction"]
    assert state["status"] == "failed"


def test_one_model_promotes_exports_pose_selects_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _run(tmp_path / "run")
    _installation(monkeypatch)
    calls = 0
    class OneModelRunner:
        def __init__(self, _root: Path): pass
        def run(self, command: list[str], _name: str) -> Path:
            nonlocal calls
            calls += 1
            output = Path(command[command.index("--output_path") + 1])
            _write_model(output / "0", [(1, "one.jpg", [1, 2, 3]), (2, "two.jpg", [0, 0, 0])])
            return output
    monkeypatch.setattr(sparse_module, "CommandRunner", OneModelRunner)
    result = reconstruct_sparse(run_directory=run)
    assert result["status"] == "sparse_complete"
    assert result["sparse"]["selected_model"] == "0"
    assert result["sparse"]["models"][0]["registered_image_count"] == 2
    assert result["sparse"]["models"][0]["sparse_point_count"] == 1
    assert (run / "colmap/sparse-attempt-01/0/cameras.txt").is_file()
    assert (run / "colmap/sparse/0/cameras.txt").is_file()
    poses = json.loads((run / "diagnostics/camera_poses.json").read_text())
    assert poses["models"]["0"][0]["camera_center"] == pytest.approx([-1, -2, -3])
    assert poses["models"]["0"][0]["world_to_camera_4x4"][0] == [1.0, 0.0, 0.0, 1.0]
    class ForbiddenRunner:
        def __init__(self, _root: Path): raise AssertionError("resume must not run mapper")
    monkeypatch.setattr(sparse_module, "CommandRunner", ForbiddenRunner)
    assert reconstruct_sparse(run_directory=run, resume=True)["status"] == "sparse_complete"
    assert calls == 1
    (run / "colmap/sparse/0/points3D.txt").write_text("malformed\n", encoding="utf-8")
    with pytest.raises(SparseModelError, match="Malformed 3D point"):
        reconstruct_sparse(run_directory=run, resume=True)


@pytest.fixture
def sparse_review_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    run = _run(tmp_path / "run")
    _installation(monkeypatch)
    class MultiRunner:
        def __init__(self, _root: Path): pass
        def run(self, command: list[str], _name: str) -> Path:
            output = Path(command[command.index("--output_path") + 1])
            _write_model(output / "0", [(1, "one.jpg", [0, 0, 0])])
            _write_model(output / "1", [(2, "two.jpg", [0, 0, 0])])
            return output
    monkeypatch.setattr(sparse_module, "CommandRunner", MultiRunner)
    result = reconstruct_sparse(run_directory=run)
    assert result["status"] == "sparse_review_required"
    assert result["sparse"]["model_count"] == 2
    assert result["sparse"]["selected_model"] is None
    return run


def test_multiple_models_require_explicit_selection(sparse_review_run: Path) -> None:
    run = sparse_review_run
    selected = select_sparse_model(run_directory=run, model_id="1")
    assert selected["status"] == "sparse_complete"
    assert selected["selected_model"] == "1"
    with pytest.raises(SparseModelError, match="refusing to change"):
        select_sparse_model(run_directory=run, model_id="0")


@pytest.mark.parametrize("retry", ["resume", "select"])
def test_recovers_interrupted_explicit_selection(sparse_review_run, monkeypatch, retry) -> None:
    run = sparse_review_run
    sparse_path = run / "diagnostics/sparse.json"
    poses_path = run / "diagnostics/camera_poses.json"
    poses = json.loads(poses_path.read_text())
    poses["provenance"] = {"label": "preserve this"}
    poses_path.write_text(json.dumps(poses))
    write_json = sparse_module.write_json

    def interrupt(path, value):
        if path == poses_path:
            raise RuntimeError("interrupted before pose selection")
        write_json(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(sparse_module, "write_json", interrupt)
        with pytest.raises(RuntimeError, match="interrupted before pose selection"):
            select_sparse_model(run_directory=run, model_id="1")
    assert json.loads(sparse_path.read_text())["selected_model"] == "1"
    assert json.loads(poses_path.read_text())["selected_model"] is None
    frozen = {path: path.read_bytes() for path in [sparse_path, run / "config/requested.json",
              *sorted((run / "colmap/sparse").glob("*/*.txt"))]}
    with pytest.raises(SparseModelError, match="disagree"):
        select_sparse_model(run_directory=run, model_id="0")
    if retry == "resume":
        result = reconstruct_sparse(run_directory=run, resume=True)
    else:
        result = select_sparse_model(run_directory=run, model_id="1")
    assert result["status"] == "sparse_complete"
    assert result["sparse"]["selected_model"] == "1"
    assert json.loads(poses_path.read_text()) == {**poses, "selected_model": "1"}
    stages = json.loads((run / "state/stages.json").read_text())["stages"]["sparse_reconstruction"]
    assert stages["attempt"] == 1 and stages["details"]["selected_model"] == "1"

    frozen[poses_path] = poses_path.read_bytes()
    assert reconstruct_sparse(run_directory=run, resume=True)["sparse"]["selected_model"] == "1"
    assert select_sparse_model(run_directory=run, model_id="1")["selected_model"] == "1"
    assert all(path.read_bytes() == before for path, before in frozen.items())


@pytest.mark.parametrize("problem", ["conflicting pose selection", "conflicting run selection", "changed canonical model"])
def test_sparse_selection_recovery_refuses_ambiguous_state(sparse_review_run, problem) -> None:
    run = sparse_review_run
    sparse_path, poses_path = (run / "diagnostics" / filename for filename in ("sparse.json", "camera_poses.json"))
    sparse = json.loads(sparse_path.read_text())
    sparse_path.write_text(json.dumps({**sparse, "selected_model": "1", "selection_mode": "explicit"}))
    if problem == "conflicting pose selection":
        poses = json.loads(poses_path.read_text())
        poses_path.write_text(json.dumps({**poses, "selected_model": "0"}))
    elif problem == "conflicting run selection":
        run_path = run / "run.json"
        data = json.loads(run_path.read_text())
        data["sparse"]["selected_model"] = "0"
        run_path.write_text(json.dumps(data))
    else:
        (run / "colmap/sparse/1/points3D.txt").write_text("malformed\n")
    before = {path: path.read_bytes() for path in [sparse_path, poses_path, run / "run.json", run / "state/stages.json"]}
    with pytest.raises(SparseModelError):
        reconstruct_sparse(run_directory=run, resume=True)
    assert all(path.read_bytes() == data for path, data in before.items())


def test_interrupted_atomic_promotion_is_recovered_without_mapper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _run(tmp_path / "run")
    _installation(monkeypatch)
    _write_model(run / "colmap/sparse/0", [(1, "one.jpg", [0, 0, 0]), (2, "two.jpg", [0, 0, 0])])
    state_path = run / "state/stages.json"
    state = json.loads(state_path.read_text())
    state["stages"]["sparse_reconstruction"] = {"status": "failed", "attempt": 1, "error": "interrupted after promotion"}
    state_path.write_text(json.dumps(state), encoding="utf-8")
    (run / "state/sparse-promotion.json").write_text(json.dumps({"schema_version": 1, "attempt": 1, "status": "ready"}), encoding="utf-8")
    class ForbiddenRunner:
        def __init__(self, _root: Path): raise AssertionError("promotion recovery must not rerun mapper")
    monkeypatch.setattr(sparse_module, "CommandRunner", ForbiddenRunner)
    result = reconstruct_sparse(run_directory=run, resume=True)
    assert result["status"] == "sparse_complete"
    assert result["sparse"]["selected_model"] == "0"
    assert json.loads((run / "state/sparse-promotion.json").read_text())["status"] == "complete"


def test_sparse_model_validation_rejects_bad_camera_and_unknown_image(tmp_path: Path) -> None:
    _write_model(tmp_path / "bad-camera", [(1, "one.jpg", [0, 0, 0])], bad_camera=True)
    with pytest.raises(SparseModelError, match="missing camera"):
        analyze_model("0", tmp_path / "bad-camera", {"one.jpg"})
    _write_model(tmp_path / "unknown", [(1, "unexpected.jpg", [0, 0, 0])])
    with pytest.raises(SparseModelError, match="outside the run"):
        analyze_model("0", tmp_path / "unknown", {"one.jpg"})
