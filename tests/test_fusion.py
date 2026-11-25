from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

import pytest

import reconframe.fusion as fusion_module
from reconframe.colmap import ColmapInstallation
from reconframe.config import ReconstructionConfig
from reconframe.errors import PlyValidationError, WorkspaceError
from reconframe.fusion import run_fusion, validate_fusion_maps
from reconframe.patchmatch import validate_patchmatch_workspace
from reconframe.ply import validate_ply
from reconframe.sparse_model import analyze_sparse_root
from reconframe.util.hashing import sha256_file
from test_patchmatch import _maps, _ready_run


def _write_ply(
    path: Path,
    points: list[tuple[float, float, float]],
    *,
    rgb: bool = True,
    normals: bool = True,
    truncate: bool = False,
) -> None:
    properties = ["property float x", "property float y", "property float z"]
    record = "<fff"
    if rgb:
        properties.extend(["property uchar red", "property uchar green", "property uchar blue"])
        record += "BBB"
    if normals:
        properties.extend(["property float nx", "property float ny", "property float nz"])
        record += "fff"
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        + "\n".join(properties)
        + "\nend_header\n"
    ).encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(header)
        for xyz in points:
            values: tuple[object, ...] = xyz
            if rgb:
                values += (10, 20, 30)
            if normals:
                values += (0.0, 0.0, 1.0)
            stream.write(struct.pack(record, *values))
    if truncate:
        path.write_bytes(path.read_bytes()[:-1])


def _patch_ready(root: Path, *, add_photometric: bool = False) -> Path:
    run = _ready_run(root)
    workspace = run / "colmap/dense-stereo"
    shutil.copytree(run / "colmap/dense", workspace)
    _maps(workspace, ["one.jpg", "two.jpg"])
    if add_photometric:
        _maps(workspace, ["one.jpg", "two.jpg"], mode="photometric")
    manifest = json.loads((run / "input/manifest.json").read_text())
    sparse, _poses = analyze_sparse_root(
        run / "colmap/sparse", {item["relative_path"] for item in manifest["images"]}
    )
    selected = sparse["models"][0]
    dense = json.loads((run / "diagnostics/dense_workspace.json").read_text())
    config = ReconstructionConfig()
    structural = validate_patchmatch_workspace(
        workspace,
        selected_model="0",
        selected_sparse=selected,
        manifest=manifest,
        config=config,
        dense_diagnostics=dense,
    )
    patch = {
        "schema_version": 1,
        **structural,
        "runtime_seconds": 1.0,
        "resolved_configuration": config.patch_match.__dict__,
        "dense_diagnostics_sha256": sha256_file(run / "diagnostics/dense_workspace.json"),
    }
    (run / "diagnostics/patchmatch.json").write_text(json.dumps(patch), encoding="utf-8")
    run_data = json.loads((run / "run.json").read_text())
    run_data["status"] = "patchmatch_complete"
    run_data["artifacts"].update({
        "dense_stereo": "colmap/dense-stereo",
        "patchmatch_diagnostics": "diagnostics/patchmatch.json",
    })
    (run / "run.json").write_text(json.dumps(run_data), encoding="utf-8")
    state_path = run / "state/stages.json"
    state = json.loads(state_path.read_text())
    state["stages"]["patchmatch_stereo"] = {"status": "completed", "attempt": 1}
    state_path.write_text(json.dumps(state), encoding="utf-8")
    return run


def _installation(monkeypatch: pytest.MonkeyPatch) -> None:
    install = ColmapInstallation("/fake/colmap", "4.2.0", "COLMAP 4.2.0 with CUDA", "hash", "configured")
    monkeypatch.setattr(fusion_module, "discover_colmap", lambda _explicit: install)


def test_ply_validation_binary_metadata_and_bounds(tmp_path: Path) -> None:
    path = tmp_path / "cloud.ply"
    _write_ply(path, [(-1.0, 2.0, 3.0), (4.0, -5.0, 6.0)])
    result = validate_ply(path)
    assert result["point_count"] == 2
    assert result["format"] == "binary_little_endian"
    assert result["bounds"] == {"min": [-1.0, -5.0, 3.0], "max": [4.0, 2.0, 6.0]}
    assert result["rgb_available"] is True
    assert result["normals_available"] is True
    assert result["expected_file_size_bytes"] == result["file_size_bytes"]
    assert len(result["sha256"]) == 64


def test_ply_validation_rejects_bad_header_zero_vertices_and_missing_xyz(tmp_path: Path) -> None:
    bad = tmp_path / "bad.ply"
    bad.write_bytes(b"not ply")
    with pytest.raises(PlyValidationError, match="Not a PLY"):
        validate_ply(bad)
    zero = tmp_path / "zero.ply"
    zero.write_text("ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
    with pytest.raises(PlyValidationError, match="greater than zero"):
        validate_ply(zero)
    missing = tmp_path / "missing.ply"
    missing.write_text("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nend_header\n1 2\n")
    with pytest.raises(PlyValidationError, match="x/y/z"):
        validate_ply(missing)


def test_ply_validation_rejects_truncated_and_nonfinite_binary(tmp_path: Path) -> None:
    truncated = tmp_path / "truncated.ply"
    _write_ply(truncated, [(1.0, 2.0, 3.0)], truncate=True)
    with pytest.raises(PlyValidationError, match="truncated"):
        validate_ply(truncated)
    nonfinite = tmp_path / "nonfinite.ply"
    _write_ply(nonfinite, [(float("nan"), 2.0, 3.0)])
    with pytest.raises(PlyValidationError, match="non-finite"):
        validate_ply(nonfinite)


def test_fusion_requires_patchmatch_and_selected_mode_maps(tmp_path: Path) -> None:
    incomplete = _ready_run(tmp_path / "incomplete")
    with pytest.raises(WorkspaceError, match="completed PatchMatch"):
        run_fusion(run_directory=incomplete)
    run = _patch_ready(tmp_path / "missing-photo")
    patch = json.loads((run / "diagnostics/patchmatch.json").read_text())
    with pytest.raises(WorkspaceError, match="incomplete for photometric"):
        validate_fusion_maps(run / "colmap/dense-stereo", patch, "photometric")


@pytest.mark.parametrize("requested_input", [None, "photometric"])
def test_fusion_isolated_promotion_diagnostics_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, requested_input: str | None,
) -> None:
    run = _patch_ready(tmp_path / "run", add_photometric=requested_input == "photometric")
    if requested_input is not None:
        config_path = run / "config/requested.json"
        configuration = json.loads(config_path.read_text())
        configuration["fusion"]["input_type"] = requested_input
        config_path.write_text(json.dumps(configuration))
    input_type = requested_input or "geometric"
    _installation(monkeypatch)
    calls = 0

    class Runner:
        def __init__(self, _root: Path): pass
        def run(self, command: list[str], name: str) -> Path:
            nonlocal calls
            calls += 1
            assert name == "stereo_fusion"
            assert command[command.index("--input_type") + 1] == input_type
            workspace = Path(command[command.index("--workspace_path") + 1])
            output = Path(command[command.index("--output_path") + 1])
            assert workspace == run / "colmap/dense-stereo"
            assert output == run / "fusion-attempt-01/cloud.ply"
            _write_ply(output, [(-1.0, 2.0, 3.0), (4.0, 5.0, 6.0)])
            Path(str(output) + ".vis").write_bytes(b"visibility")
            return run / "logs/fake.log"

    monkeypatch.setattr(fusion_module, "CommandRunner", Runner)
    result = run_fusion(run_directory=run)
    dense = result["dense"]
    assert result["status"] == "complete"
    assert dense["point_count"] == 2
    assert dense["fusion_input_type"] == input_type
    assert dense["input_image_count"] == 2
    assert dense["output_artifact"] == "outputs/cloud.ply"
    assert (run / "outputs/cloud.ply").is_file()
    assert not (run / "fusion-attempt-01").exists()
    assert dense["transient_visibility_file_size_bytes"] == len(b"visibility")
    assert (run / "colmap/dense-stereo/stereo/depth_maps/one.jpg.geometric.bin").is_file()

    class ForbiddenRunner:
        def __init__(self, _root: Path): raise AssertionError("resume must skip fusion")

    monkeypatch.setattr(fusion_module, "CommandRunner", ForbiddenRunner)
    assert run_fusion(run_directory=run, resume=True)["status"] == "complete"
    assert calls == 1


def test_failed_fusion_attempt_is_preserved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _patch_ready(tmp_path / "run")
    _installation(monkeypatch)

    class Runner:
        def __init__(self, _root: Path): pass
        def run(self, command: list[str], _name: str) -> Path:
            output = Path(command[command.index("--output_path") + 1])
            output.write_bytes(b"bad ply")
            return run / "logs/fake.log"

    monkeypatch.setattr(fusion_module, "CommandRunner", Runner)
    with pytest.raises(PlyValidationError):
        run_fusion(run_directory=run)
    assert (run / "fusion-attempt-01/cloud.ply").is_file()
    assert not (run / "outputs/cloud.ply").exists()


def test_interrupted_fusion_promotion_recovers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _patch_ready(tmp_path / "run")
    _installation(monkeypatch)
    cloud = run / "outputs/cloud.ply"
    _write_ply(cloud, [(1.0, 2.0, 3.0)])
    interrupted_attempt = run / "fusion-attempt-01"
    interrupted_attempt.mkdir()
    (interrupted_attempt / "cloud.ply.vis").write_bytes(b"visibility")
    ply = validate_ply(cloud)
    patch_digest = sha256_file(run / "diagnostics/patchmatch.json")
    settings = fusion_module.resolve_fusion_settings(ReconstructionConfig(), "geometric")
    diagnostics = {
        "schema_version": 1,
        **ply,
        "patchmatch_diagnostics_sha256": patch_digest,
        "resolved_configuration": settings,
    }
    state_path = run / "state/stages.json"
    state = json.loads(state_path.read_text())
    state["stages"]["stereo_fusion"] = {"status": "failed", "attempt": 1}
    state_path.write_text(json.dumps(state), encoding="utf-8")
    (run / "state/fusion-promotion.json").write_text(json.dumps({
        "schema_version": 1, "attempt": 1, "status": "promoted", "diagnostics": diagnostics,
    }), encoding="utf-8")

    class ForbiddenRunner:
        def __init__(self, _root: Path): raise AssertionError("recovery must not rerun fusion")

    monkeypatch.setattr(fusion_module, "CommandRunner", ForbiddenRunner)
    assert run_fusion(run_directory=run, resume=True)["status"] == "complete"
    assert not interrupted_attempt.exists()


def test_resume_rejects_corrupt_cloud_and_changed_dependency_or_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _patch_ready(tmp_path / "run")
    _installation(monkeypatch)

    class Runner:
        def __init__(self, _root: Path): pass
        def run(self, command: list[str], _name: str) -> Path:
            _write_ply(Path(command[command.index("--output_path") + 1]), [(1.0, 2.0, 3.0)])
            return run / "logs/fake.log"

    monkeypatch.setattr(fusion_module, "CommandRunner", Runner)
    run_fusion(run_directory=run)
    cloud = run / "outputs/cloud.ply"
    original = cloud.read_bytes()
    cloud.write_bytes(original[:-1])
    with pytest.raises(PlyValidationError, match="truncated"):
        run_fusion(run_directory=run, resume=True)
    cloud.write_bytes(original)
    patch_path = run / "diagnostics/patchmatch.json"
    patch = json.loads(patch_path.read_text())
    patch["extra_note"] = "changed"
    patch_path.write_text(json.dumps(patch), encoding="utf-8")
    with pytest.raises(WorkspaceError, match="dependency identity differs"):
        run_fusion(run_directory=run, resume=True)
    patch.pop("extra_note")
    patch_path.write_text(json.dumps(patch), encoding="utf-8")
    requested_path = run / "config/requested.json"
    requested = json.loads(requested_path.read_text())
    requested["patch_match"]["max_image_size"] = 1600
    requested_path.write_text(json.dumps(requested), encoding="utf-8")
    with pytest.raises(WorkspaceError, match="PatchMatch resolved configuration has changed"):
        run_fusion(run_directory=run, resume=True)
    requested["patch_match"]["max_image_size"] = 3200
    requested["fusion"] = {"max_depth_error": 0.02}
    requested_path.write_text(json.dumps(requested), encoding="utf-8")
    with pytest.raises(WorkspaceError, match="configuration differs"):
        run_fusion(run_directory=run, resume=True)
