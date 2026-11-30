from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import reconframe.setup as setup_support
import reconframe.application.service as service_module
from reconframe.application import ReconFrameService
from reconframe.benchmark import summarize_run
from reconframe.colmap import ColmapInstallation
from reconframe.config import ReconstructionConfig, RuntimeConfiguration, load_run_config
from reconframe.errors import ColmapError, ConfigurationError, WorkspaceError
from reconframe.presets import PRESET_DEFINITION_VERSION, list_presets, resolve_preset, resolve_preset_for_new_run
from reconframe.server import LocalApiServer, WEB_ROOT
from reconframe.workspace import prepare_workspace


def _audit(source: Path, *, image_count: int = 1) -> dict[str, object]:
    image = {
        "relative_path": "one.jpg", "decode_success": True, "sha256": "a" * 64,
        "file_size_bytes": 1200, "width": 4000, "height": 3000,
        "orientation_corrected_width": 4000, "orientation_corrected_height": 3000,
        "proposed_camera_group": "camera-1",
        "exif": {"camera_make": "Example", "camera_model": "Camera", "lens_model": "Prime"},
    }
    images = [image, {**image, "relative_path": "two.jpg"}][:image_count]
    return {
        "schema_version": 1, "source_root": str(source), "images": images,
        "camera_groups": [{"group_id": "camera-1", "images": [item["relative_path"] for item in images]}] if images else [],
    }


def _request(url: str, path: str, body: dict[str, object] | None = None) -> tuple[int, dict[str, object]]:
    request = urllib.request.Request(
        url + path, data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


@pytest.mark.parametrize("mode, bytes_per_pixel", [("photometric", 16), ("geometric", 32)])
@pytest.mark.parametrize("dense_limit, patch_limit", [(800, 1600), (1600, 800)])
def test_custom_map_storage_uses_both_limits(tmp_path, mode, bytes_per_pixel, dense_limit, patch_limit) -> None:
    custom = {"dense": {"max_image_size": dense_limit},
              "patch_match": {"max_image_size": patch_limit, "consistency_mode": mode}}
    preview = setup_support.setup_preview(
        _audit(tmp_path / "images"), "Custom", custom, tmp_path,
        runtime_resources={"colmap": {"available": False}, "gpu": {}},
    )
    assert preview["resources"]["raw_depth_normal_data_scale_bytes"] == 800 * 600 * bytes_per_pixel
    assert "Approximate map payload" in preview["resources"]["storage_note"]


@pytest.mark.parametrize("image_count", [0, 1])
def test_create_full_run_rejects_insufficient_audited_photos(tmp_path, monkeypatch, image_count) -> None:
    source = tmp_path / "images"
    source.mkdir()
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(_audit(source, image_count=image_count)))
    monkeypatch.setattr(service_module, "verify_audit", lambda _path: None)
    output = tmp_path / "run"
    with pytest.raises(WorkspaceError, match=f"at least two usable photographs. Found {image_count}"):
        ReconFrameService().create_run(image_directory=source, audit_path=audit_path, run_directory=output)
    assert not output.exists()


def test_incompatible_fusion_is_refused_for_new_runs_but_frozen_config_is_readable(tmp_path: Path) -> None:
    requested = {"patch_match": {"consistency_mode": "photometric"}, "fusion": {"input_type": "geometric"}}
    with pytest.raises(ConfigurationError, match="Geometric fusion requires geometric PatchMatch"):
        ReconFrameService().validate_custom(requested)
    assert ReconFrameService().validate_custom({"patch_match": {"consistency_mode": "geometric"},
                                                "fusion": {"input_type": "photometric"}})["valid"]

    audit = _audit(tmp_path / "images", image_count=2)
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit))
    config = resolve_preset("Custom", requested)["configuration"]
    with pytest.raises(ConfigurationError, match="Geometric fusion requires geometric PatchMatch"):
        prepare_workspace(tmp_path / "new", audit_path=audit_path, audit=audit, config=config, resume=False)
    assert not (tmp_path / "new").exists()

    root, run, _manifest = prepare_workspace(tmp_path / "old", audit_path=audit_path, audit=audit,
                                              config=ReconstructionConfig(), resume=False)
    config_path = root / run["artifacts"]["requested_config"]
    config_path.write_text(json.dumps(requested))
    before = config_path.read_bytes()
    assert load_run_config(root, run["artifacts"]).fusion.input_type == "geometric"
    assert ReconFrameService().open_run(root)["requested_configuration"] == requested
    assert config_path.read_bytes() == before


def test_versioned_presets_and_balanced_exact_validated_definition() -> None:
    listed = list_presets()
    assert listed["default"] == "Balanced"
    assert [item["name"] for item in listed["presets"]] == ["Fast", "Balanced", "Custom"]
    balanced = resolve_preset("Balanced")
    assert balanced["preset"]["version"] == PRESET_DEFINITION_VERSION
    assert balanced["preset"]["validation_status"] == "verified"
    resolved = balanced["resolved_configuration"]
    assert resolved["feature_extraction"] == {
        "method": "SIFT", "use_gpu": True, "gpu_index": "0",
        "max_image_size": 3200, "max_num_features": 8192,
    }
    assert resolved["matching"]["strategy"] == "exhaustive"
    assert resolved["dense"]["max_image_size"] == 3200
    assert resolved["patch_match"]["consistency_mode"] == "geometric"
    assert resolved["fusion"] == {
        "input_type": "geometric", "min_num_pixels": 5, "max_reprojection_error": 2.0,
        "max_depth_error": 0.01, "max_normal_error": 10.0,
    }


def test_fast_and_high_are_explicit_unvalidated_candidates() -> None:
    fast, high = resolve_preset("Fast"), resolve_preset("High")
    assert fast["preset"]["validation_status"] == "candidate_unvalidated"
    assert high["preset"]["validation_status"] == "candidate_unvalidated"
    assert fast["resolved_configuration"]["dense"]["max_image_size"] == 2400
    assert fast["resolved_configuration"]["patch_match"]["consistency_mode"] == "photometric"
    assert high["preset"]["version"] == 2
    assert high["resolved_configuration"]["feature_extraction"]["max_image_size"] == 3200
    assert high["resolved_configuration"]["feature_extraction"]["max_num_features"] == 8192
    assert high["resolved_configuration"]["dense"]["max_image_size"] == 4096


def test_custom_requires_complete_valid_configuration() -> None:
    custom = ReconstructionConfig().to_dict()
    custom["matching"]["strategy"] = "sequential"
    assert resolve_preset("Custom", custom)["resolved_configuration"]["matching"]["strategy"] == "sequential"
    with pytest.raises(ConfigurationError, match="requires a complete"):
        resolve_preset("Custom")
    custom["dense"]["max_image_size"] = 0
    with pytest.raises(ConfigurationError, match="positive"):
        resolve_preset("Custom", custom)


def test_run_freezes_preset_requested_and_resolved_configuration(tmp_path: Path) -> None:
    source = tmp_path / "images"
    source.mkdir()
    audit = _audit(source)
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit))
    choice = resolve_preset("Balanced")
    root, run, _manifest = prepare_workspace(
        tmp_path / "run", audit_path=audit_path, audit=audit,
        config=choice["configuration"], resume=False, preset_metadata=choice["preset"],
    )
    assert run["preset"]["name"] == "Balanced"
    assert json.loads((root / "config/preset.json").read_text())["version"] == PRESET_DEFINITION_VERSION
    requested = json.loads((root / run["artifacts"]["requested_config"]).read_text())
    resolved = json.loads((root / run["artifacts"]["resolved_config"]).read_text())
    requested_runtime = json.loads((root / run["artifacts"]["requested_runtime"]).read_text())
    assert requested["fusion"]["input_type"] == "geometric"
    assert resolved["fusion"]["input_type"] == "geometric"
    assert "colmap" not in requested and "colmap" not in resolved
    assert requested_runtime["colmap"]["executable"] is None


def test_legacy_run_is_custom_and_never_reinterpreted(tmp_path: Path) -> None:
    root = tmp_path / "legacy"
    (root / "config").mkdir(parents=True)
    (root / "state").mkdir()
    custom = ReconstructionConfig().to_dict()
    custom["dense"]["max_image_size"] = 1777
    (root / "config/requested.json").write_text(json.dumps(custom))
    (root / "state/stages.json").write_text(json.dumps({"stages": {}}))
    (root / "run.json").write_text(json.dumps({
        "status": "created", "source_root": "/images",
        "artifacts": {"requested_config": "config/requested.json", "stage_state": "state/stages.json"},
    }))
    status = ReconFrameService().open_run(root)
    assert status["preset"]["name"] == "Custom" and status["preset"]["legacy"] is True
    assert status["resolved_configuration"]["dense"]["max_image_size"] == 1777
    assert status["requested_runtime_configuration"]["colmap"]["executable"] is None
    assert load_run_config(root, json.loads((root / "run.json").read_text())["artifacts"]).dense.max_image_size == 1777
    assert "preset" not in json.loads((root / "run.json").read_text())


def test_setup_preview_reports_dataset_effective_resources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(setup_support, "gpu_inventory", lambda: {"available": True, "gpus": [{
        "index": "0", "name": "Test GPU", "total_vram_mib": 8192, "free_vram_mib": 6144,
        "driver_version": "1",
    }], "message": None})
    installation = ColmapInstallation("/tools/colmap", "4.2.0", "COLMAP 4.2.0 (with CUDA)", "hash", "configured")
    monkeypatch.setattr(setup_support, "discover_colmap", lambda explicit: installation)
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(_audit(tmp_path / "images")))
    preview = ReconFrameService().preview_setup(
        audit_path=audit_path, run_directory=tmp_path / "run", preset_name="Balanced",
        runtime_configuration={"colmap": {"executable": "/tools/colmap"}},
    )
    assert preview["dataset"]["image_count"] == 1
    assert preview["dataset"]["resolutions"] == [[4000, 3000]]
    assert preview["dataset"]["camera_group_count"] == 1
    assert preview["dataset"]["detected_cameras"] == ["Example / Camera / Prime"]
    assert preview["effective"] == {
        "dense_working_resolution": 3200, "matching_strategy": "exhaustive",
        "patchmatch_consistency_mode": "geometric",
    }
    assert preview["resources"]["raw_depth_normal_data_scale_bytes"] == 3200 * 2400 * 32
    assert preview["resources"]["colmap"] == {
        "available": True, "message": None, "cuda": True, "executable": "/tools/colmap", "version": "4.2.0",
        "banner": "COLMAP 4.2.0 (with CUDA)", "sha256": "hash", "source": "configured",
        "version_major": 4, "version_status": "supported",
    }
    assert preview["resources"]["runtime"]["status"] == "ready"
    assert preview["resources"]["runtime"]["requested_cuda_device"]["status"] == "verified"
    assert preview["resources"]["runtime"]["resource_sufficiency"] == "unknown"
    assert preview["requested_runtime_configuration"]["colmap"]["executable"] == "/tools/colmap"
    assert preview["resolved_runtime"]["colmap"]["version"] == "4.2.0"


def test_setup_preview_reports_unavailable_colmap_without_rejecting_null_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(_explicit: str | None) -> ColmapInstallation:
        raise ColmapError("COLMAP was not configured and no 'colmap' executable was found on PATH")

    monkeypatch.setattr(setup_support, "discover_colmap", unavailable)
    preview = setup_support.setup_preview(_audit(tmp_path / "images"), "Fast", None, tmp_path / "run")
    assert "colmap" not in preview["requested_configuration"]
    assert preview["requested_runtime_configuration"]["colmap"]["executable"] is None
    assert preview["resources"]["colmap"] == {
        "available": False, "executable": None, "version": None, "source": "PATH",
        "message": "COLMAP was not configured and no 'colmap' executable was found on PATH", "cuda": None,
        "version_major": None, "version_status": "unverified",
    }


def test_setup_preview_reuses_runtime_preflight_until_executable_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"colmap": 0, "gpu": 0}

    def discover(explicit: str | None) -> ColmapInstallation:
        calls["colmap"] += 1
        return ColmapInstallation(explicit or "/path/colmap", "4.2.0", "COLMAP 4.2.0 (with CUDA)", "hash", "configured")

    def gpu() -> dict[str, object]:
        calls["gpu"] += 1
        return {"available": True, "gpus": [{"index": "0", "name": "GPU", "free_vram_mib": 8192}], "message": None}

    monkeypatch.setattr(setup_support, "discover_colmap", discover)
    monkeypatch.setattr(setup_support, "gpu_inventory", gpu)
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(_audit(tmp_path / "images")))
    service = ReconFrameService()
    for preset in ("Fast", "Balanced", "Fast"):
        service.preview_setup(audit_path=audit_path, run_directory=tmp_path / "run", preset_name=preset)
    assert calls == {"colmap": 1, "gpu": 1}

    service.preview_setup(
        audit_path=audit_path, run_directory=tmp_path / "run", preset_name="Fast",
        runtime_configuration={"colmap": {"executable": "/other/colmap"}},
    )
    assert calls == {"colmap": 2, "gpu": 2}


def test_reconstruction_start_refuses_unavailable_colmap_before_job_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "images"; source.mkdir()
    audit = _audit(source, image_count=2)
    audit_path = tmp_path / "audit.json"; audit_path.write_text(json.dumps(audit))
    choice = resolve_preset("Fast")
    root, _run, _manifest = prepare_workspace(
        tmp_path / "run", audit_path=audit_path, audit=audit,
        config=choice["configuration"], resume=False, preset_metadata=choice["preset"],
    )

    def unavailable(_explicit: str | None) -> ColmapInstallation:
        raise ColmapError("COLMAP was not configured and no 'colmap' executable was found on PATH")

    monkeypatch.setattr(setup_support, "discover_colmap", unavailable)
    service = ReconFrameService(); service.open_run(root)
    with pytest.raises(WorkspaceError, match="Cannot start reconstruction.*Configure a COLMAP executable"):
        service.start_reconstruction(resume=False)
    assert service.jobs.snapshot()["active_job"] is None
    assert not (root / "state/pipeline.json").exists()


def test_reconstruction_start_refuses_colmap_without_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "images"; source.mkdir()
    audit = _audit(source, image_count=2)
    audit_path = tmp_path / "audit.json"; audit_path.write_text(json.dumps(audit))
    choice = resolve_preset("Fast")
    root, _run, _manifest = prepare_workspace(
        tmp_path / "run", audit_path=audit_path, audit=audit,
        config=choice["configuration"], resume=False, preset_metadata=choice["preset"],
    )
    monkeypatch.setattr(setup_support, "discover_colmap", lambda _explicit: ColmapInstallation(
        "/cpu/colmap", "4.2.0", "COLMAP 4.2.0 (Commit abc without CUDA)", "hash", "PATH"))
    service = ReconFrameService(); service.open_run(root)
    with pytest.raises(WorkspaceError, match="built without CUDA"):
        service.start_reconstruction(resume=False)
    assert service.jobs.snapshot()["active_job"] is None
    assert not (root / "state/pipeline.json").exists()


def test_reconstruction_start_accepts_successful_explicit_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "images"; source.mkdir()
    audit = _audit(source, image_count=2)
    audit_path = tmp_path / "audit.json"; audit_path.write_text(json.dumps(audit))
    configuration = ReconstructionConfig().to_dict(); configuration["colmap"]["executable"] = "/configured/colmap"
    choice = resolve_preset("Custom", configuration)
    root, _run, _manifest = prepare_workspace(
        tmp_path / "run", audit_path=audit_path, audit=audit,
        config=choice["configuration"], resume=False, preset_metadata=choice["preset"],
    )
    seen: list[str | None] = []
    monkeypatch.setattr(setup_support, "discover_colmap", lambda explicit: (
        seen.append(explicit) or ColmapInstallation(str(explicit), "4.2.0", "COLMAP 4.2.0 (with CUDA)", "hash", "configured")
    ))
    calls: list[bool] = []
    class ImmediateOrchestrator:
        def __init__(self, _root: Path): pass
        def run(self, *, resume: bool) -> None: calls.append(resume)
    monkeypatch.setattr(service_module, "ReconstructionOrchestrator", ImmediateOrchestrator)
    service = ReconFrameService(); service.open_run(root)
    service.start_reconstruction(resume=False); service.jobs.wait(2)
    assert seen == ["/configured/colmap"] and calls == [False]


@pytest.mark.parametrize(
    ("preset_name", "explicit", "source"),
    [("Fast", None, "PATH"), ("Fast", "/tools/colmap", "configured"),
     ("Balanced", "/tools/colmap", "configured")],
)
def test_named_preset_runtime_selection_is_independent_and_persisted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    preset_name: str, explicit: str | None, source: str,
) -> None:
    image_root = tmp_path / "images"; image_root.mkdir()
    audit_path = tmp_path / "audit.json"; audit_path.write_text(json.dumps(_audit(image_root, image_count=2)))
    monkeypatch.setattr(service_module, "verify_audit", lambda _path: None)
    seen: list[str | None] = []
    monkeypatch.setattr(service_module, "colmap_preflight", lambda requested: (
        seen.append(requested) or {
            "available": True, "message": None, "executable": "/resolved/colmap",
            "version": "4.2.0", "banner": "COLMAP 4.2.0", "sha256": "identity", "source": source,
        }
    ))
    service = ReconFrameService()
    status = service.create_run(
        image_directory=image_root, audit_path=audit_path, run_directory=tmp_path / "run",
        preset_name=preset_name, runtime_configuration={"colmap": {"executable": explicit}},
    )
    root = Path(status["run_directory"]); run = json.loads((root / "run.json").read_text())
    requested = json.loads((root / run["artifacts"]["requested_config"]).read_text())
    requested_runtime = json.loads((root / run["artifacts"]["requested_runtime"]).read_text())
    resolved_runtime = json.loads((root / run["artifacts"]["resolved_runtime"]).read_text())
    assert status["preset"]["name"] == preset_name
    assert seen == [explicit]
    assert "colmap" not in requested
    assert requested_runtime["colmap"]["executable"] == explicit
    assert resolved_runtime["colmap"] == {
        "executable": "/resolved/colmap", "version": "4.2.0", "banner": "COLMAP 4.2.0",
        "sha256": "identity", "source": source,
    }
    assert load_run_config(root, run["artifacts"]).colmap.executable == explicit


def test_high_is_kept_but_not_offered_for_new_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    high = resolve_preset("High")                       # definition and versioned configuration are preserved
    assert high["preset"]["version"] == 2 and high["preset"]["validation_status"] == "candidate_unvalidated"
    assert "offered" not in high["preset"]               # frozen run metadata contract is unchanged
    for name in ("Fast", "Balanced"):
        assert resolve_preset_for_new_run(name)["preset"]["name"] == name
    with pytest.raises(ConfigurationError, match="not offered for new reconstructions"):
        resolve_preset_for_new_run("High")
    image_root = tmp_path / "images"; image_root.mkdir()
    audit_path = tmp_path / "audit.json"; audit_path.write_text(json.dumps(_audit(image_root)))
    monkeypatch.setattr(service_module, "verify_audit", lambda _path: None)
    with pytest.raises(ConfigurationError, match="not offered"):
        ReconFrameService().create_run(image_directory=image_root, audit_path=audit_path,
                                       run_directory=tmp_path / "run", preset_name="High")
    assert not (tmp_path / "run").exists()


def test_custom_can_express_high_v2_settings_exactly() -> None:
    high = resolve_preset("High")
    custom = resolve_preset_for_new_run("Custom", high["requested_configuration"])
    assert custom["preset"]["name"] == "Custom"
    assert custom["resolved_configuration"] == high["resolved_configuration"]


def test_existing_high_run_opens_with_its_frozen_preset(tmp_path: Path) -> None:
    source = tmp_path / "images"; source.mkdir()
    audit = _audit(source); audit_path = tmp_path / "audit.json"; audit_path.write_text(json.dumps(audit))
    choice = resolve_preset("High")                     # as created before High was withdrawn from the selection
    root, run, _manifest = prepare_workspace(
        tmp_path / "run", audit_path=audit_path, audit=audit,
        config=choice["configuration"], resume=False, preset_metadata=choice["preset"],
    )
    status = ReconFrameService().open_run(root)
    assert status["preset"]["name"] == "High" and status["preset"]["version"] == 2
    assert status["preset"]["validation_status"] == "candidate_unvalidated"
    assert status["requested_configuration"]["feature_extraction"]["max_image_size"] == 3200
    assert status["requested_configuration"]["dense"]["max_image_size"] == 4096
    config = load_run_config(root, run["artifacts"])   # resume path reads the frozen configuration, not the presets
    assert config.dense.max_image_size == 4096 and config.patch_match.consistency_mode == "geometric"
    assert summarize_run(root)["preset"]["name"] == "High"


def test_quality_change_requires_custom_but_runtime_change_does_not() -> None:
    fast = resolve_preset("Fast")
    fast_before = fast["resolved_configuration"]
    changed = dict(fast["requested_configuration"])
    changed["dense"] = {**changed["dense"], "max_image_size": 1234}
    custom = resolve_preset("Custom", changed)
    assert fast["preset"]["name"] == "Fast"
    assert custom["preset"]["name"] == "Custom"
    assert custom["resolved_configuration"]["dense"]["max_image_size"] == 1234
    assert resolve_preset("Fast")["resolved_configuration"] == fast_before
    assert RuntimeConfiguration().colmap.executable is None


def test_setup_api_presets_preview_validation_and_ui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(setup_support, "gpu_inventory", lambda: {"available": False, "gpus": [], "message": "none"})
    audit_path = tmp_path / "audit.json"
    image_root = tmp_path / "images"; image_root.mkdir()
    audit_path.write_text(json.dumps(_audit(image_root, image_count=2)))
    monkeypatch.setattr(service_module, "verify_audit", lambda _path: None)
    monkeypatch.setattr(service_module, "colmap_preflight", lambda requested: {
        "available": True, "message": None, "executable": requested or "/path/colmap",
        "version": "4.2.0", "banner": "COLMAP 4.2.0", "sha256": "identity",
        "source": "configured" if requested else "PATH",
    })
    server = LocalApiServer().start()
    try:
        status, value = _request(server.url, "/api/presets")
        assert status == 200 and value["default"] == "Balanced"
        assert [item["name"] for item in value["presets"]] == ["Fast", "Balanced", "Custom"]
        status, value = _request(server.url, "/api/setup/preview", {
            "audit_path": str(audit_path), "run_directory": str(tmp_path / "run"), "preset": "High",
        })
        assert status >= 400 and "not offered for new reconstructions" in json.dumps(value)
        status, value = _request(server.url, "/api/setup/preview", {
            "audit_path": str(audit_path), "run_directory": str(tmp_path / "run"), "preset": "Fast",
        })
        assert status == 200 and value["effective"]["dense_working_resolution"] == 2400
        status, value = _request(server.url, "/api/run/create", {
            "image_directory": str(image_root), "audit_path": str(audit_path),
            "run_directory": str(tmp_path / "api-run"), "preset": "Fast",
            "runtime_configuration": {"colmap": {"executable": "/explicit/colmap"}},
        })
        assert status == 200 and value["preset"]["name"] == "Fast"
        assert value["requested_runtime_configuration"]["colmap"]["executable"] == "/explicit/colmap"
        status, value = _request(server.url, "/api/config/validate", {"configuration": {"dense": {"max_image_size": 0}}})
        assert status == 400 and "positive" in value["error"]
    finally:
        server.close()
    html = (WEB_ROOT / "index.html").read_text()
    javascript = (WEB_ROOT / "app.js").read_text()
    assert "Reconstruction setup" in html and "effective settings (read-only)" in html and "Start reconstruction" in html
    assert "colmapSummary" in html and "colmapExecutable" in html and "Not checked" in html
    assert 'data-config="colmap.executable"' not in html
    assert "runtime_configuration:runtimeConfiguration()" in javascript
    assert 'id="customizeSettings"' in html and 'id="resetSettings"' in html and 'id="configurationHelp"' in html
    assert "fieldset.disabled=frozen || !custom" in javascript
    assert "selectedPreset==='Custom' ? value.requested_configuration : value.resolved_configuration" in javascript
    assert "customWorkingConfiguration" in javascript
    assert "customBasePreset" in javascript and "customBaseConfiguration" in javascript
    assert "customWorkingConfiguration=structuredClone(customBaseConfiguration)" in javascript
    assert "$('resetSettings').disabled=frozen || !custom || !customBaseConfiguration" in javascript
    assert "if (mode!=='new' || selectedPreset!=='Custom' || !customBaseConfiguration) return" in javascript
    assert "populateSettings(customWorkingConfiguration); renderPresets();" in javascript
    assert "if (selectedPreset!=='Custom' || mode!=='new') return" in javascript
    assert all(name in html for name in ("Input / Features", "Matching", "Sparse reconstruction", "Dense reconstruction", "PatchMatch", "Fusion"))


def test_benchmark_summary_extracts_recorded_results(tmp_path: Path) -> None:
    root = tmp_path / "run"
    (root / "config").mkdir(parents=True)
    (root / "state").mkdir()
    (root / "diagnostics").mkdir()
    (root / "output.bin").write_bytes(b"1234")
    run = {"preset": {"name": "Balanced", "version": 1}, "artifacts": {
        "resolved_config": "config/resolved.json", "stage_state": "state/stages.json",
        "sparse_diagnostics": "diagnostics/sparse.json", "dense_diagnostics": "diagnostics/dense.json",
    }}
    (root / "run.json").write_text(json.dumps(run))
    (root / "config/resolved.json").write_text(json.dumps({"dense": {"max_image_size": 3200}, "patch_match": {"consistency_mode": "geometric"}}))
    (root / "state/stages.json").write_text(json.dumps({"stages": {"feature_extraction": {
        "started_at": "2026-01-01T00:00:00+00:00", "finished_at": "2026-01-01T00:00:02+00:00",
    }}}))
    (root / "diagnostics/sparse.json").write_text(json.dumps({"selected_model": "0", "models": {"0": {
        "registered_image_count": 47, "unregistered_image_count": 1, "mean_reprojection_error": 0.45,
    }}}))
    (root / "diagnostics/dense.json").write_text(json.dumps({"vertex_count": 12345, "file_size_bytes": 999}))
    value = summarize_run(root)
    assert value["total_stage_runtime_seconds"] == 2
    assert value["working_resolution"] == 3200 and value["patchmatch_mode"] == "geometric"
    assert value["fused_point_count"] == 12345 and value["output_ply_size_bytes"] == 999
    assert value["sparse_registered_images"] == 47 and value["sparse_mean_reprojection_error"] == 0.45
