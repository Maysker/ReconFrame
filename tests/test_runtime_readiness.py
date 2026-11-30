from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import reconframe.application.service as service_module
import reconframe.setup as setup_support
from reconframe.application import ReconFrameService
from reconframe.colmap import ColmapInstallation
from reconframe.errors import ColmapError, WorkspaceError
from reconframe.presets import resolve_preset
from reconframe.server import WEB_ROOT
from reconframe.setup import colmap_preflight, evaluate_runtime_preflight, gpu_device_preflight, gpu_inventory
from reconframe.workspace import prepare_workspace
from test_presets_setup import _audit


def _inventory() -> dict[str, object]:
    return {
        "available": True, "status": "detected", "message": None,
        "gpus": [
            {"index": "0", "uuid": "GPU-aaa", "name": "First GPU", "free_vram_mib": 4096},
            {"index": "1", "uuid": "GPU-bbb", "name": "Second GPU", "free_vram_mib": 8192},
            {"index": "2", "uuid": "GPU-ccc", "name": "Third GPU", "free_vram_mib": 6144},
        ],
    }


def _colmap(version: str = "4.2.0", *, cuda: bool = True) -> dict[str, object]:
    return {
        "available": True, "message": None, "cuda": cuda, "executable": "/tools/colmap",
        "version": version, "version_major": int(version.split(".")[0]),
        "version_status": "supported" if version.startswith("4.") else "unsupported",
        "banner": f"COLMAP {version}" + (" with CUDA" if cuda else ""),
        "sha256": "identity", "source": "configured",
    }


def _run(tmp_path: Path) -> tuple[Path, ReconFrameService]:
    source = tmp_path / "images"
    source.mkdir()
    audit = _audit(source, image_count=2)
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit))
    choice = resolve_preset("Fast")
    root, _run_data, _manifest = prepare_workspace(
        tmp_path / "run", audit_path=audit_path, audit=audit,
        config=choice["configuration"], resume=False, preset_metadata=choice["preset"],
    )
    service = ReconFrameService()
    service.open_run(root)
    return root, service


@pytest.mark.parametrize(
    ("version", "status", "major"),
    [("4.2.0", "supported", 4), ("3.12.6", "unsupported", 3), ("5.0.0", "unsupported", 5)],
)
def test_colmap_supported_major_is_reported_without_changing_selection(monkeypatch, version, status, major) -> None:
    installation = ColmapInstallation("/chosen/colmap", version, f"COLMAP {version} with CUDA", "hash", "configured")
    monkeypatch.setattr(setup_support, "discover_colmap", lambda explicit: installation)
    result = colmap_preflight("/chosen/colmap")
    assert result["executable"] == "/chosen/colmap"
    assert result["version_major"] == major and result["version_status"] == status


def test_missing_and_cuda_disabled_colmap_are_blocking(monkeypatch) -> None:
    monkeypatch.setattr(setup_support, "discover_colmap", lambda _explicit: (_ for _ in ()).throw(ColmapError("missing")))
    missing = evaluate_runtime_preflight(colmap_preflight(None), _inventory(), {"patchmatch": "0"})
    assert missing["status"] == "blocked" and "missing" in missing["blocking_reasons"][0]
    disabled = evaluate_runtime_preflight(_colmap(cuda=False), _inventory(), {"patchmatch": "0"})
    assert disabled["status"] == "blocked" and "without CUDA" in disabled["blocking_reasons"][0]


def test_gpu_inventory_distinguishes_no_hardware_from_unverified_query(monkeypatch) -> None:
    monkeypatch.setattr(setup_support.shutil, "which", lambda _name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(setup_support.subprocess, "run", lambda *_args, **_kwargs: subprocess.CompletedProcess(
        [], 1, "", "No devices were found",
    ))
    missing = gpu_inventory()
    assert missing["available"] is False and missing["status"] == "unavailable"

    monkeypatch.setattr(setup_support.subprocess, "run", lambda *_args, **_kwargs: subprocess.CompletedProcess(
        [], 1, "", "driver communication failed",
    ))
    uncertain = gpu_inventory()
    assert uncertain["available"] is None and uncertain["status"] == "uncertain"


def test_gpu_inventory_parses_detected_hardware_without_claiming_dataset_capacity(monkeypatch) -> None:
    monkeypatch.setattr(setup_support.shutil, "which", lambda _name: "/usr/bin/nvidia-smi")
    output = "0, GPU-aaa, Test GPU, 8192, 6144, 555.1\n"
    monkeypatch.setattr(setup_support.subprocess, "run", lambda *_args, **_kwargs: subprocess.CompletedProcess(
        [], 0, output, "",
    ))
    result = gpu_inventory()
    assert result["available"] is True and result["status"] == "detected"
    assert result["gpus"][0] == {
        "index": "0", "uuid": "GPU-aaa", "name": "Test GPU", "total_vram_mib": 8192,
        "free_vram_mib": 6144, "driver_version": "555.1",
    }


def test_no_gpu_and_invalid_logical_index_are_blocking(monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    missing = gpu_device_preflight(
        {"available": False, "status": "unavailable", "gpus": [], "message": "No NVIDIA GPU detected"},
        {"patchmatch": "0"},
    )
    assert missing["status"] == "unavailable"
    invalid = gpu_device_preflight(_inventory(), {"feature_extraction": "0", "patchmatch": "3"})
    assert invalid["status"] == "unavailable" and "patchmatch=3" in invalid["message"]


def test_masked_and_reordered_cuda_devices_use_logical_indices(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    result = gpu_device_preflight(_inventory(), {"feature_extraction": "0", "patchmatch": "1"})
    assert result["status"] == "verified" and result["visible_device_count"] == 2
    assert result["selected_devices"]["feature_extraction"]["cuda_identifier"] == "2"
    assert result["selected_devices"]["patchmatch"]["cuda_identifier"] == "0"
    assert all(item["physical_device"] == "not asserted" for item in result["selected_devices"].values())


def test_unmappable_visibility_is_uncertain_not_falsely_rejected(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-GPU-unknown/1/0")
    result = gpu_device_preflight(_inventory(), {"patchmatch": "0"})
    assert result["status"] == "uncertain" and "could not be mapped" in result["message"]
    runtime = evaluate_runtime_preflight(_colmap(), _inventory(), {"patchmatch": "0"})
    assert runtime["status"] == "uncertain" and runtime["blocking_reasons"] == []

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,GPU-bbb")
    mixed = gpu_device_preflight(_inventory(), {"patchmatch": "0"})
    assert mixed["status"] == "uncertain" and "mixes numeric and UUID" in mixed["message"]


def test_supported_runtime_is_ready_but_resource_sufficiency_remains_unknown(monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    runtime = evaluate_runtime_preflight(_colmap(), _inventory(), {"patchmatch": "0"})
    assert runtime["status"] == "ready" and runtime["checks_completed"] is True
    assert runtime["requested_cuda_device"]["status"] == "verified"
    assert runtime["resource_sufficiency"] == "unknown"
    assert "do not prove" in runtime["resource_message"]


def test_unparseable_colmap_version_is_uncertain_instead_of_inventing_compatibility(monkeypatch) -> None:
    installation = ColmapInstallation("/chosen/colmap", "dev", "COLMAP dev with CUDA", "hash", "configured")
    monkeypatch.setattr(setup_support, "discover_colmap", lambda _explicit: installation)
    result = evaluate_runtime_preflight(colmap_preflight("/chosen/colmap"), _inventory(), {"patchmatch": "0"})
    assert result["status"] == "uncertain" and result["blocking_reasons"] == []
    assert "major version could not be verified" in result["warnings"][0]


@pytest.mark.parametrize(
    ("colmap", "gpu", "message"),
    [(_colmap("5.0.0"), _inventory(), "COLMAP 5.0.0 is unsupported"),
     (_colmap(), {"available": False, "gpus": [], "message": "No NVIDIA GPU detected"}, "No NVIDIA GPU detected")],
)
def test_new_full_run_rejects_known_runtime_incompatibility(tmp_path, monkeypatch, colmap, gpu, message) -> None:
    _root, service = _run(tmp_path)
    monkeypatch.setattr(service_module, "runtime_preflight", lambda *_args: {
        "colmap": colmap, "gpu": gpu,
        "runtime": evaluate_runtime_preflight(colmap, gpu, {"patchmatch": "0"}),
    })
    with pytest.raises(WorkspaceError, match=message):
        service.start_reconstruction(resume=False)
    assert service.jobs.snapshot()["active_job"] is None


def test_valid_supported_runtime_starts_and_existing_frozen_run_stays_readable(tmp_path, monkeypatch) -> None:
    root, service = _run(tmp_path)
    runtime = evaluate_runtime_preflight(_colmap(), _inventory(), {"patchmatch": "0"})
    monkeypatch.setattr(service_module, "runtime_preflight", lambda *_args: {
        "colmap": _colmap(), "gpu": _inventory(), "runtime": runtime,
    })
    calls: list[bool] = []

    class ImmediateOrchestrator:
        def __init__(self, _root: Path):
            pass

        def run(self, *, resume: bool) -> None:
            calls.append(resume)

    monkeypatch.setattr(service_module, "ReconstructionOrchestrator", ImmediateOrchestrator)
    service.start_reconstruction(resume=False)
    service.jobs.wait(2)
    assert calls == [False]

    monkeypatch.setattr(service_module, "runtime_preflight", lambda *_args: pytest.fail("opening must not probe runtime"))
    reopened = ReconFrameService().open_run(root)
    assert reopened["run_directory"] == str(root)


def test_new_run_does_not_silently_change_recorded_colmap_identity(tmp_path, monkeypatch) -> None:
    root, service = _run(tmp_path)
    run = json.loads((root / "run.json").read_text())
    resolved = root / run["artifacts"]["resolved_runtime"]
    resolved.write_text(json.dumps({"schema_version": 1, "colmap": {
        "executable": "/original/colmap", "sha256": "original", "version": "4.2.0",
    }}))
    current = {**_colmap(), "executable": "/replacement/colmap", "sha256": "replacement"}
    monkeypatch.setattr(service_module, "runtime_preflight", lambda *_args: {
        "colmap": current, "gpu": _inventory(),
        "runtime": evaluate_runtime_preflight(current, _inventory(), {"patchmatch": "0"}),
    })
    with pytest.raises(WorkspaceError, match="differs from the identity recorded"):
        service.start_reconstruction(resume=False)
    assert service.jobs.snapshot()["active_job"] is None


def test_setup_ui_describes_runtime_checks_without_promising_resources() -> None:
    script = (WEB_ROOT / "app.js").read_text(encoding="utf-8")
    assert "Runtime checks passed" in script and "requested CUDA device verified" in script
    assert "Runtime checks completed with uncertainty" in script
    assert "Dataset-specific resource sufficiency is unknown" in script
    assert "Ready to start" not in script
