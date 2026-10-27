from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import reconframe.patchmatch as patchmatch_module
from reconframe.colmap import ColmapInstallation
from reconframe.config import ReconstructionConfig, config_from_dict
from reconframe.dense import validate_dense_workspace
from reconframe.errors import GpuPreflightError, WorkspaceError
from reconframe.patchmatch import gpu_preflight, run_patchmatch, validate_patchmatch_workspace
from reconframe.sparse_model import analyze_sparse_root
from reconframe.util.hashing import sha256_file
from test_dense import _run as sparse_run, _workspace


def _ready_run(root: Path, *, models: list[list[str]] | None = None, selected: str | None = "0", dense_complete: bool = True) -> Path:
    run = sparse_run(root, models=models, selected=selected)
    names = (models or [["one.jpg", "two.jpg"]])[int(selected or 0)]
    _workspace(run / "colmap/dense", names)
    artifacts = json.loads((run / "run.json").read_text())["artifacts"]
    artifacts.update({"dense": "colmap/dense", "dense_workspace_diagnostics": "diagnostics/dense_workspace.json"})
    run_data = json.loads((run / "run.json").read_text())
    run_data["artifacts"] = artifacts
    (run / "run.json").write_text(json.dumps(run_data), encoding="utf-8")
    manifest = json.loads((run / "input/manifest.json").read_text())
    sparse, _poses = analyze_sparse_root(run / "colmap/sparse", {item["relative_path"] for item in manifest["images"]})
    selected_sparse = next(model for model in sparse["models"] if model["model_id"] == str(selected or 0))
    dense = validate_dense_workspace(run / "colmap/dense", selected_model=str(selected or 0), selected_sparse=selected_sparse, input_manifest=manifest, dense_config=ReconstructionConfig().dense)
    (run / "diagnostics/dense_workspace.json").write_text(json.dumps(dense), encoding="utf-8")
    state_path = run / "state/stages.json"
    state = json.loads(state_path.read_text())
    state["stages"]["dense_preparation"] = {"status": "completed" if dense_complete else "failed", "attempt": 1}
    state_path.write_text(json.dumps(state), encoding="utf-8")
    return run


def _maps(workspace: Path, names: list[str], *, mode: str = "geometric", missing_depth: str | None = None, missing_normal: str | None = None, malformed: str | None = None) -> None:
    for name in names:
        for kind, channels, missing in (("depth_maps", 1, missing_depth), ("normal_maps", 3, missing_normal)):
            if name == missing:
                continue
            path = workspace / "stereo" / kind / f"{name}.{mode}.bin"
            path.parent.mkdir(parents=True, exist_ok=True)
            if name == malformed:
                path.write_bytes(b"not-a-map")
            else:
                header = f"4&3&{channels}&".encode("ascii")
                path.write_bytes(header + bytes(4 * 3 * channels * 4))


def _installation(monkeypatch: pytest.MonkeyPatch) -> None:
    install = ColmapInstallation("/fake/colmap", "4.2.0", "COLMAP 4.2.0 with CUDA", "hash", "configured")
    monkeypatch.setattr(patchmatch_module, "discover_colmap", lambda _explicit: install)
    monkeypatch.setattr(patchmatch_module, "gpu_preflight", lambda *_args: {"status": "passed", "selected_device": {"logical_index": 0, "name": "Test GPU"}})


def test_gpu_preflight_success_and_unavailable_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(patchmatch_module.shutil, "which", lambda _name: "/usr/bin/nvidia-smi")
    output = "0, GPU-aaa, Test GPU, 555.1, 8192, 6144\n"
    monkeypatch.setattr(patchmatch_module.subprocess, "run", lambda *_args, **_kwargs: subprocess.CompletedProcess([], 0, output, ""))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    result = gpu_preflight("0", "COLMAP 4.2.0 with CUDA")
    assert result["selected_device"]["name"] == "Test GPU"
    assert result["selected_device"]["memory_free_mib"] == 6144
    with pytest.raises(GpuPreflightError, match="unavailable"):
        gpu_preflight("1", "COLMAP 4.2.0 with CUDA")
    with pytest.raises(GpuPreflightError, match="does not report CUDA"):
        gpu_preflight("0", "COLMAP 4.2.0")


def test_patchmatch_requires_dense_and_resolved_selection(tmp_path: Path) -> None:
    incomplete = _ready_run(tmp_path / "incomplete", dense_complete=False)
    with pytest.raises(WorkspaceError, match="completed dense"):
        run_patchmatch(run_directory=incomplete)
    unresolved = sparse_run(tmp_path / "unresolved", models=[["one.jpg"], ["two.jpg"]], selected=None)
    with pytest.raises(WorkspaceError, match="selected sparse"):
        run_patchmatch(run_directory=unresolved)


def test_patchmatch_refuses_changed_sparse_selection(tmp_path: Path) -> None:
    run = _ready_run(tmp_path / "run", models=[["one.jpg"], ["two.jpg"]], selected="0")
    sparse_path, poses_path = run / "diagnostics/sparse.json", run / "diagnostics/camera_poses.json"
    sparse, poses = json.loads(sparse_path.read_text()), json.loads(poses_path.read_text())
    sparse["selected_model"] = poses["selected_model"] = "1"
    sparse_path.write_text(json.dumps(sparse), encoding="utf-8")
    poses_path.write_text(json.dumps(poses), encoding="utf-8")
    with pytest.raises(WorkspaceError, match="was prepared from sparse model"):
        run_patchmatch(run_directory=run)


def test_patchmatch_isolated_atomic_promotion_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _ready_run(tmp_path / "run")
    _installation(monkeypatch)
    calls = 0
    class Runner:
        def __init__(self, _root: Path): pass
        def run(self, command: list[str], _name: str) -> Path:
            nonlocal calls
            calls += 1
            workspace = Path(command[command.index("--workspace_path") + 1])
            assert workspace != run / "colmap/dense"
            _maps(workspace, ["one.jpg", "two.jpg"])
            return workspace
    monkeypatch.setattr(patchmatch_module, "CommandRunner", Runner)
    result = run_patchmatch(run_directory=run)
    assert result["status"] == "patchmatch_complete"
    assert result["patchmatch"]["depth_map_count"] == 2
    assert result["patchmatch"]["disk_preflight"]["map_pass_count"] == 2
    assert result["patchmatch"]["disk_preflight"]["uncompressed_map_payload_lower_bound_bytes"] == 2 * 80 * 64 * 4 * 4 * 2
    assert not (run / "colmap/patchmatch-attempt-01").exists()
    assert (run / "colmap/dense-stereo/stereo/depth_maps/one.jpg.geometric.bin").is_file()
    assert list((run / "colmap/dense/stereo/depth_maps").iterdir()) == []
    class ForbiddenRunner:
        def __init__(self, _root: Path): raise AssertionError("resume must skip PatchMatch")
    monkeypatch.setattr(patchmatch_module, "CommandRunner", ForbiddenRunner)
    assert run_patchmatch(run_directory=run, resume=True)["status"] == "patchmatch_complete"
    assert calls == 1
    resolved_path = run / "config/resolved.json"
    resolved_before = resolved_path.read_bytes()
    requested_path = run / "config/requested.json"
    requested = json.loads(requested_path.read_text())
    requested["patch_match"]["max_image_size"] = 1600
    requested_path.write_text(json.dumps(requested), encoding="utf-8")
    with pytest.raises(WorkspaceError, match="resolved configuration differs"):
        run_patchmatch(run_directory=run, resume=True)
    assert resolved_path.read_bytes() == resolved_before


def test_patchmatch_validation_missing_and_malformed_maps(tmp_path: Path) -> None:
    run = _ready_run(tmp_path / "run")
    manifest = json.loads((run / "input/manifest.json").read_text())
    sparse = json.loads((run / "diagnostics/sparse.json").read_text())["models"][0]
    dense = json.loads((run / "diagnostics/dense_workspace.json").read_text())
    config = ReconstructionConfig()
    missing_depth = tmp_path / "missing-depth"
    _workspace(missing_depth, ["one.jpg", "two.jpg"])
    _maps(missing_depth, ["one.jpg", "two.jpg"], missing_depth="two.jpg")
    with pytest.raises(WorkspaceError, match="missing depth"):
        validate_patchmatch_workspace(missing_depth, selected_model="0", selected_sparse=sparse, manifest=manifest, config=config, dense_diagnostics=dense)
    missing_normal = tmp_path / "missing-normal"
    _workspace(missing_normal, ["one.jpg", "two.jpg"])
    _maps(missing_normal, ["one.jpg", "two.jpg"], missing_normal="one.jpg")
    with pytest.raises(WorkspaceError, match="missing normal"):
        validate_patchmatch_workspace(missing_normal, selected_model="0", selected_sparse=sparse, manifest=manifest, config=config, dense_diagnostics=dense)
    malformed = tmp_path / "malformed"
    _workspace(malformed, ["one.jpg", "two.jpg"])
    _maps(malformed, ["one.jpg", "two.jpg"], malformed="one.jpg")
    with pytest.raises(WorkspaceError, match="Malformed COLMAP map header"):
        validate_patchmatch_workspace(malformed, selected_model="0", selected_sparse=sparse, manifest=manifest, config=config, dense_diagnostics=dense)


def test_patchmatch_validation_supports_photometric_mode(tmp_path: Path) -> None:
    run = _ready_run(tmp_path / "run")
    manifest = json.loads((run / "input/manifest.json").read_text())
    sparse = json.loads((run / "diagnostics/sparse.json").read_text())["models"][0]
    dense = json.loads((run / "diagnostics/dense_workspace.json").read_text())
    workspace = tmp_path / "photometric"
    _workspace(workspace, ["one.jpg", "two.jpg"])
    _maps(workspace, ["one.jpg", "two.jpg"], mode="photometric")
    config = config_from_dict({"patch_match": {"consistency_mode": "photometric"}})
    result = validate_patchmatch_workspace(
        workspace,
        selected_model="0",
        selected_sparse=sparse,
        manifest=manifest,
        config=config,
        dense_diagnostics=dense,
    )
    assert result["consistency_mode"] == "photometric"
    assert result["depth_map_count"] == result["normal_map_count"] == 2


def test_failed_patchmatch_attempt_is_preserved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _ready_run(tmp_path / "run")
    _installation(monkeypatch)
    class PartialRunner:
        def __init__(self, _root: Path): pass
        def run(self, command: list[str], _name: str) -> Path:
            workspace = Path(command[command.index("--workspace_path") + 1])
            _maps(workspace, ["one.jpg", "two.jpg"], missing_normal="two.jpg")
            return workspace
    monkeypatch.setattr(patchmatch_module, "CommandRunner", PartialRunner)
    with pytest.raises(WorkspaceError, match="missing normal"):
        run_patchmatch(run_directory=run)
    assert (run / "colmap/patchmatch-attempt-01").is_dir()
    assert not (run / "colmap/dense-stereo").exists()


def test_interrupted_patchmatch_promotion_recovers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _ready_run(tmp_path / "run")
    _installation(monkeypatch)
    canonical = run / "colmap/dense-stereo"
    _workspace(canonical, ["one.jpg", "two.jpg"])
    _maps(canonical, ["one.jpg", "two.jpg"])
    manifest = json.loads((run / "input/manifest.json").read_text())
    sparse = json.loads((run / "diagnostics/sparse.json").read_text())["models"][0]
    dense = json.loads((run / "diagnostics/dense_workspace.json").read_text())
    structural = validate_patchmatch_workspace(canonical, selected_model="0", selected_sparse=sparse, manifest=manifest, config=ReconstructionConfig(), dense_diagnostics=dense)
    diagnostics = {"schema_version": 1, **structural, "dense_diagnostics_sha256": sha256_file(run / "diagnostics/dense_workspace.json"), "resolved_configuration": ReconstructionConfig().patch_match.__dict__}
    state_path = run / "state/stages.json"
    state = json.loads(state_path.read_text())
    state["stages"]["patchmatch_stereo"] = {"status": "failed", "attempt": 1}
    state_path.write_text(json.dumps(state), encoding="utf-8")
    (run / "state/patchmatch-promotion.json").write_text(json.dumps({"schema_version": 1, "attempt": 1, "status": "ready", "diagnostics": diagnostics}), encoding="utf-8")
    class ForbiddenRunner:
        def __init__(self, _root: Path): raise AssertionError("recovery must not rerun PatchMatch")
    monkeypatch.setattr(patchmatch_module, "CommandRunner", ForbiddenRunner)
    assert run_patchmatch(run_directory=run, resume=True)["status"] == "patchmatch_complete"


def test_patchmatch_resume_detects_corruption_and_diagnostic_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _ready_run(tmp_path / "run")
    _installation(monkeypatch)
    class Runner:
        def __init__(self, _root: Path): pass
        def run(self, command: list[str], _name: str) -> Path:
            workspace = Path(command[command.index("--workspace_path") + 1])
            _maps(workspace, ["one.jpg", "two.jpg"])
            return workspace
    monkeypatch.setattr(patchmatch_module, "CommandRunner", Runner)
    run_patchmatch(run_directory=run)
    diagnostics_path = run / "diagnostics/patchmatch.json"
    diagnostics = json.loads(diagnostics_path.read_text())
    diagnostics["depth_map_count"] = 999
    diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
    with pytest.raises(WorkspaceError, match="diagnostics are inconsistent"):
        run_patchmatch(run_directory=run, resume=True)
    diagnostics["depth_map_count"] = 2
    diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
    (run / "colmap/dense-stereo/stereo/depth_maps/one.jpg.geometric.bin").write_bytes(b"broken")
    with pytest.raises(WorkspaceError, match="Malformed COLMAP map header"):
        run_patchmatch(run_directory=run, resume=True)
