from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

import reconframe.dense as dense_module
from reconframe.colmap import ColmapInstallation
from reconframe.config import ReconstructionConfig
from reconframe.dense import prepare_dense_workspace, validate_dense_workspace
from reconframe.errors import SparseModelError, VerificationError, WorkspaceError
from reconframe.sparse_model import analyze_sparse_root
from reconframe.util.hashing import sha256_file


def _write_model(path: Path, images: list[tuple[int, str]], *, dimensions: tuple[int, int]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    width, height = dimensions
    (path / "cameras.txt").write_text(f"1 SIMPLE_RADIAL {width} {height} 50 40 30 0.01\n", encoding="utf-8")
    image_lines, tracks = [], []
    for image_id, name in images:
        image_lines.extend([f"{image_id} 1 0 0 0 0 0 0 1 {name}", "10 20 7"])
        tracks.extend([str(image_id), "0"])
    (path / "images.txt").write_text("\n".join(image_lines) + "\n", encoding="utf-8")
    (path / "points3D.txt").write_text("7 0 0 1 255 0 0 0.5 " + " ".join(tracks) + "\n", encoding="utf-8")


def _workspace(path: Path, names: list[str], *, omit_image: str | None = None, corrupt_sparse: bool = False) -> None:
    for relative in ("images", "sparse", "stereo/depth_maps", "stereo/normal_maps", "stereo/consistency_graphs"):
        (path / relative).mkdir(parents=True, exist_ok=True)
    for name in names:
        if name != omit_image:
            target = path / "images" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (80, 64), (10, 20, 30)).save(target)
    _write_model(path / "sparse", [(index + 1, name) for index, name in enumerate(names)], dimensions=(80, 64))
    if corrupt_sparse:
        (path / "sparse/points3D.txt").write_text("broken\n", encoding="utf-8")
    (path / "stereo/patch-match.cfg").write_text("\n".join(names), encoding="utf-8")
    (path / "stereo/fusion.cfg").write_text("\n".join(names), encoding="utf-8")


def _run(root: Path, *, models: list[list[str]] | None = None, selected: str | None = "0", sparse_complete: bool = True) -> Path:
    models = models or [["one.jpg", "two.jpg"]]
    source = root / "source"
    source.mkdir(parents=True)
    for name in {name for model in models for name in model}:
        Image.new("RGB", (100, 80), (1, 2, 3)).save(source / name)
    for relative in ("config", "input", "state", "logs", "colmap/sparse", "diagnostics"):
        (root / relative).mkdir(parents=True, exist_ok=True)
    artifacts = {"requested_config": "config/requested.json", "resolved_config": "config/resolved.json", "input_manifest": "input/manifest.json", "stage_state": "state/stages.json", "database": "colmap/database.db", "sparse": "colmap/sparse", "sparse_diagnostics": "diagnostics/sparse.json", "camera_poses": "diagnostics/camera_poses.json"}
    (root / "run.json").write_text(json.dumps({"schema_version": 1, "status": "sparse_complete", "artifacts": artifacts}), encoding="utf-8")
    (root / "config/requested.json").write_text(json.dumps(ReconstructionConfig().to_dict()), encoding="utf-8")
    all_names = sorted({name for model in models for name in model})
    photos = [{"relative_path": name, "width": 100, "height": 80, "camera_group": "a",
               "file_size_bytes": (source / name).stat().st_size, "sha256": sha256_file(source / name)}
              for name in all_names]
    manifest = {"schema_version": 1, "source_root": str(source), "images": photos,
                "camera_groups": [{"group_id": "a", "images": all_names}]}
    (root / "input/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for index, names in enumerate(models):
        _write_model(root / "colmap/sparse" / str(index), [(all_names.index(name) + 1, name) for name in names], dimensions=(100, 80))
    sparse, poses = analyze_sparse_root(root / "colmap/sparse", set(all_names))
    sparse["selected_model"] = selected
    sparse["selection_mode"] = "explicit" if len(models) > 1 else "automatic_single_model"
    poses["selected_model"] = selected
    (root / "diagnostics/sparse.json").write_text(json.dumps(sparse), encoding="utf-8")
    (root / "diagnostics/camera_poses.json").write_text(json.dumps(poses), encoding="utf-8")
    stages = {"schema_version": 1, "stages": {"sparse_reconstruction": {"status": "completed" if sparse_complete else "failed", "attempt": 1}}}
    (root / "state/stages.json").write_text(json.dumps(stages), encoding="utf-8")
    return root


def _installation(monkeypatch: pytest.MonkeyPatch) -> None:
    install = ColmapInstallation("/fake/colmap", "4.2.0", "COLMAP 4.2.0", "hash", "configured")
    monkeypatch.setattr(dense_module, "discover_colmap", lambda _explicit: install)


def test_dense_requires_completed_and_selected_sparse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    incomplete = _run(tmp_path / "incomplete", sparse_complete=False)
    with pytest.raises(WorkspaceError, match="completed sparse"):
        prepare_dense_workspace(run_directory=incomplete)
    unresolved = _run(tmp_path / "unresolved", models=[["one.jpg"], ["two.jpg"]], selected=None)
    with pytest.raises(SparseModelError, match="select-model"):
        prepare_dense_workspace(run_directory=unresolved)


def test_dense_attempt_promotion_validation_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _run(tmp_path / "run")
    _installation(monkeypatch)
    calls = 0
    class Runner:
        def __init__(self, _root: Path): pass
        def run(self, command: list[str], _name: str) -> Path:
            nonlocal calls
            calls += 1
            output = Path(command[command.index("--output_path") + 1])
            _workspace(output, ["one.jpg", "two.jpg"])
            return output
    monkeypatch.setattr(dense_module, "CommandRunner", Runner)
    result = prepare_dense_workspace(run_directory=run)
    assert result["status"] == "dense_workspace_ready"
    assert result["dense_workspace"]["undistorted_image_count"] == 2
    assert result["dense_workspace"]["patch_match_ready"] is True
    assert (run / "colmap/dense-attempt-01/images/one.jpg").is_file()
    assert (run / "colmap/dense/images/two.jpg").is_file()
    class ForbiddenRunner:
        def __init__(self, _root: Path): raise AssertionError("resume must not rerun undistorter")
    monkeypatch.setattr(dense_module, "CommandRunner", ForbiddenRunner)
    (run / "source/one.jpg").unlink()
    assert prepare_dense_workspace(run_directory=run, resume=True)["status"] == "dense_workspace_ready"
    assert calls == 1


@pytest.mark.parametrize("change", ["replace", "missing"])
def test_fresh_dense_attempt_verifies_selected_originals_before_colmap(tmp_path, monkeypatch, change) -> None:
    run = _run(tmp_path / "run")
    original = run / "source/one.jpg"
    manifest = run / "input/manifest.json"
    manifest_before = manifest.read_bytes()

    def forbidden_discovery(_explicit):
        pytest.fail("A changed photo must be detected before invoking COLMAP")

    monkeypatch.setattr(dense_module, "discover_colmap", forbidden_discovery)
    if change == "replace":
        old_size = original.stat().st_size
        Image.new("RGB", (100, 80), (4, 5, 6)).save(original)
        assert original.stat().st_size == old_size
        message = "SHA-256 changed for selected photo: one.jpg"
    else:
        original.unlink()
        message = "Could not verify selected photo one.jpg"

    with pytest.raises(VerificationError, match=message):
        prepare_dense_workspace(run_directory=run)
    assert manifest.read_bytes() == manifest_before
    assert not list((run / "colmap").glob("dense-attempt-*"))


def test_dense_validation_rejects_missing_image_and_corrupt_model(tmp_path: Path) -> None:
    run = _run(tmp_path / "run")
    manifest = json.loads((run / "input/manifest.json").read_text())
    selected = json.loads((run / "diagnostics/sparse.json").read_text())["models"][0]
    missing = tmp_path / "missing"
    _workspace(missing, ["one.jpg", "two.jpg"], omit_image="two.jpg")
    with pytest.raises(WorkspaceError, match="Undistorted image set"):
        validate_dense_workspace(missing, selected_model="0", selected_sparse=selected, input_manifest=manifest, dense_config=ReconstructionConfig().dense)
    corrupt = tmp_path / "corrupt"
    _workspace(corrupt, ["one.jpg", "two.jpg"], corrupt_sparse=True)
    with pytest.raises(SparseModelError, match="Malformed 3D point"):
        validate_dense_workspace(corrupt, selected_model="0", selected_sparse=selected, input_manifest=manifest, dense_config=ReconstructionConfig().dense)


def test_failed_dense_attempt_is_preserved_without_canonical_promotion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _run(tmp_path / "run")
    _installation(monkeypatch)
    class MissingRunner:
        def __init__(self, _root: Path): pass
        def run(self, command: list[str], _name: str) -> Path:
            output = Path(command[command.index("--output_path") + 1])
            _workspace(output, ["one.jpg", "two.jpg"], omit_image="two.jpg")
            return output
    monkeypatch.setattr(dense_module, "CommandRunner", MissingRunner)
    with pytest.raises(WorkspaceError, match="Undistorted image set"):
        prepare_dense_workspace(run_directory=run)
    assert (run / "colmap/dense-attempt-01").is_dir()
    assert not (run / "colmap/dense").exists()


def test_interrupted_dense_promotion_recovers_without_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _run(tmp_path / "run")
    _installation(monkeypatch)
    _workspace(run / "colmap/dense", ["one.jpg", "two.jpg"])
    state_path = run / "state/stages.json"
    state = json.loads(state_path.read_text())
    state["stages"]["dense_preparation"] = {"status": "failed", "attempt": 1}
    state_path.write_text(json.dumps(state), encoding="utf-8")
    (run / "state/dense-promotion.json").write_text(json.dumps({"schema_version": 1, "attempt": 1, "status": "ready", "selected_sparse_model": "0"}), encoding="utf-8")
    class ForbiddenRunner:
        def __init__(self, _root: Path): raise AssertionError("recovery must not run command")
    monkeypatch.setattr(dense_module, "CommandRunner", ForbiddenRunner)
    (run / "source/one.jpg").unlink()
    result = prepare_dense_workspace(run_directory=run, resume=True)
    assert result["status"] == "dense_workspace_ready"
    assert json.loads((run / "state/dense-promotion.json").read_text())["status"] == "complete"


def test_dense_resume_refuses_sparse_selection_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _run(tmp_path / "run", models=[["one.jpg"], ["two.jpg"]], selected="0")
    _installation(monkeypatch)
    class Runner:
        def __init__(self, _root: Path): pass
        def run(self, command: list[str], _name: str) -> Path:
            output = Path(command[command.index("--output_path") + 1])
            _workspace(output, ["one.jpg"])
            return output
    monkeypatch.setattr(dense_module, "CommandRunner", Runner)
    (run / "source/two.jpg").unlink()  # Only model 0 will supply originals to COLMAP.
    prepare_dense_workspace(run_directory=run)
    sparse_path, poses_path = run / "diagnostics/sparse.json", run / "diagnostics/camera_poses.json"
    sparse, poses = json.loads(sparse_path.read_text()), json.loads(poses_path.read_text())
    sparse["selected_model"] = poses["selected_model"] = "1"
    sparse_path.write_text(json.dumps(sparse), encoding="utf-8")
    poses_path.write_text(json.dumps(poses), encoding="utf-8")
    with pytest.raises(WorkspaceError, match="was prepared from sparse model"):
        prepare_dense_workspace(run_directory=run, resume=True)
