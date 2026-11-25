from __future__ import annotations

import json
import shutil
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from PIL import Image

import reconframe.application.service as service_module
from reconframe.application import ReconFrameService
from reconframe.audit_result import audit_image_detail, load_audit_result
from reconframe.errors import AuditError, WorkspaceError
from reconframe.inputs.audit import AuditSettings, run_audit
from reconframe.server import LocalApiServer, WEB_ROOT


def _photo(path: Path, color: tuple[int, int, int], size: tuple[int, int], *, exif: Image.Exif | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, exif=exif)


def _mixed_audit(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "images"
    exif = Image.Exif()
    exif[274] = 1
    exif[271] = "Example"
    exif[272] = "Camera"
    exif[36867] = "2026:02:03 04:05:06"
    exif[37386] = 35
    _photo(source / "a.jpg", (20, 40, 60), (20, 10), exif=exif)
    (source / "b.jpg").write_bytes((source / "a.jpg").read_bytes())
    _photo(source / "nested/c.png", (250, 240, 230), (12, 18))
    (source / "nested/c-alias.png").hardlink_to(source / "nested/c.png")
    (source / "broken.jpg").write_bytes(b"not jpeg data")
    output = tmp_path / "audit"
    run_audit(source, output, AuditSettings(thumbnail_max_dimension=16))
    return source, output / "audit.json"


def _run_with_audit(root: Path, audit_path: Path) -> Path:
    (root / "input").mkdir(parents=True)
    shutil.copytree(audit_path.parent, root / "input/audit")
    (root / "state").mkdir()
    (root / "state/stages.json").write_text(json.dumps({"schema_version": 1, "stages": {}}), encoding="utf-8")
    (root / "run.json").write_text(json.dumps({
        "status": "created", "source_root": json.loads(audit_path.read_text())["source_root"],
        "artifacts": {"audit": "input/audit/audit.json", "stage_state": "state/stages.json"},
    }), encoding="utf-8")
    return root


def _request(url: str, path: str, body: dict[str, object] | None = None) -> tuple[int, bytes, str]:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, response.read(), response.headers.get_content_type()
    except urllib.error.HTTPError as error:
        return error.code, error.read(), error.headers.get_content_type()


def test_audit_summary_represents_problems_groups_and_mixed_metadata(tmp_path: Path) -> None:
    _source, audit_path = _mixed_audit(tmp_path)
    result = load_audit_result(audit_path, verify_source=True)
    assert result["counts"] == {
        "discovered_images": 4, "decoded_images": 3, "decode_failures": 1,
        "exact_duplicate_groups": 1, "proposed_camera_groups": 3, "physical_aliases": 1,
    }
    assert result["verification"] == {"status": "verified", "verified_images": 4, "error": None}
    assert {(item["width"], item["height"]) for item in result["summary"]["resolutions"]} == {(20, 10), (12, 18)}
    assert result["summary"]["cameras"] == [{"name": "Example / Camera", "image_count": 2}]
    assert result["summary"]["focal_lengths_mm"] == [35.0]
    assert result["summary"]["timestamp_coverage"] == {"images": 2, "decoded_images": 3}
    assert result["summary"]["gps_coverage"] == {"images": 0, "decoded_images": 3}
    warning_kinds = {warning["kind"] for warning in result["warnings"]}
    assert {"decode_failures", "duplicates", "physical_aliases", "multiple_camera_groups", "mixed_resolutions", "missing_camera_metadata"}.issubset(warning_kinds)
    assert len(result["exact_duplicate_groups"][0]["images"]) == 2
    assert sorted(group["image_count"] for group in result["camera_groups"]) == [1, 1, 2]


def test_audit_gallery_and_image_detail_preserve_backend_diagnostics(tmp_path: Path) -> None:
    source, audit_path = _mixed_audit(tmp_path)
    result = load_audit_result(audit_path)
    decoded = next(image for image in result["images"] if image["relative_path"] == "a.jpg")
    failed = next(image for image in result["images"] if image["relative_path"] == "broken.jpg")
    detail = audit_image_detail(audit_path, decoded["index"])["image"]
    assert decoded["thumbnail_url"] == f"/api/audit/thumbnail/{decoded['index']}"
    assert decoded["diagnostics"]["focus_variance_of_laplacian"] >= 0
    assert decoded["diagnostics"]["dark_clipped_percent"] >= 0
    assert detail["exif"]["camera_make"] == "Example" and detail["exif"]["focal_length_mm"] == 35
    assert detail["sha256"] and detail["camera_group"] and detail["exact_duplicate_group"]
    assert failed["thumbnail_url"] is None and failed["decode_success"] is False and failed["decode_error"]
    assert str(source) not in failed["decode_error"]


def test_source_verification_failure_is_visible(tmp_path: Path) -> None:
    source, audit_path = _mixed_audit(tmp_path)
    (source / "a.jpg").unlink()
    result = load_audit_result(audit_path, verify_source=True)
    assert result["status"] == "source_changed"
    assert result["verification"]["status"] == "failed"
    assert result["warnings"][0]["kind"] == "verification_failure"


def test_existing_run_loads_preserved_audit_and_reports_missing_or_corrupt(tmp_path: Path) -> None:
    _source, audit_path = _mixed_audit(tmp_path)
    run = _run_with_audit(tmp_path / "run", audit_path)
    service = ReconFrameService()
    status = service.open_run(run)
    assert status["audit"]["available"] is True
    assert service.audit_result()["counts"]["discovered_images"] == 4

    missing = tmp_path / "missing"
    (missing / "state").mkdir(parents=True)
    (missing / "state/stages.json").write_text(json.dumps({"schema_version": 1, "stages": {}}))
    (missing / "run.json").write_text(json.dumps({"source_root": str(tmp_path), "artifacts": {"audit": "input/audit.json", "stage_state": "state/stages.json"}}))
    assert ReconFrameService().open_run(missing)["audit"]["status"] == "missing"

    corrupt = _run_with_audit(tmp_path / "corrupt", audit_path)
    (corrupt / "input/audit/audit.json").write_text("{bad json", encoding="utf-8")
    corrupt_service = ReconFrameService(); corrupt_status = corrupt_service.open_run(corrupt)
    assert corrupt_status["audit"]["status"] == "invalid"
    with pytest.raises(AuditError, match="Could not read"):
        corrupt_service.audit_result()


def test_audit_api_thumbnail_detail_and_ui_flow(tmp_path: Path) -> None:
    _source, audit_path = _mixed_audit(tmp_path)
    service = ReconFrameService(); service.open_audit(audit_path)
    server = LocalApiServer(service=service).start()
    try:
        status, raw, content_type = _request(server.url, "/api/audit")
        audit = json.loads(raw)
        assert status == 200 and content_type == "application/json" and audit["counts"]["discovered_images"] == 4
        image = next(item for item in audit["images"] if item["thumbnail_url"])
        status, raw, content_type = _request(server.url, image["thumbnail_url"])
        assert status == 200 and content_type == "image/jpeg" and raw.startswith(b"\xff\xd8")
        status, raw, _ = _request(server.url, f"/api/audit/image/{image['index']}")
        assert status == 200 and json.loads(raw)["image"]["relative_path"] == image["relative_path"]
    finally:
        server.close()

    html = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
    script = (WEB_ROOT / "app.js").read_text(encoding="utf-8")
    css = (WEB_ROOT / "styles.css").read_text(encoding="utf-8")
    assert "Photo Audit Results" in html and '>Continue</button>' in html
    assert "Advisory diagnostics" in html and "Proposed camera groups" in html
    assert "/api/audit/image/" in script and "/api/audit/open" in script
    assert "setupUnlocked=true" in script
    assert 'id="startAudit" class="primary" hidden>Retry audit' in html
    assert "queueAutomaticAudit();" in script and "continueAutomaticAudit(status)" in script
    assert "state:'locating'" in script and "automaticAudit.state='waiting'" in script
    assert html.count('id="continueSetup"') == 1 and 'class="primary workflow-primary" disabled' in html
    assert "audit-action-footer" not in html + css and "audit-results-scroll" not in html + css
    assert "body { display: grid; grid-template-rows: auto minmax(0, 1fr)" in css
    assert "main { width: 100%; max-width: 1320px; min-height: 0" in css and "overflow-y: auto" in css
    assert ".workflow-navigation { position: sticky" in css and "top: 0" in css
    assert "height: calc(100vh" not in css and "$('auditResults').scrollIntoView" not in script
    assert "document.querySelector('main').scrollTo({top:0})" in script
    assert "@media (max-width: 620px)" in css


def test_continue_to_setup_uses_current_reviewed_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _source, audit_path = _mixed_audit(tmp_path)
    captured: dict[str, object] = {}

    def fake_preview(
        audit: dict[str, object], preset: str, custom: object, run_directory: Path,
        runtime: object = None, runtime_resources: object = None,
    ) -> dict[str, object]:
        captured.update(audit=audit, preset=preset, custom=custom, run_directory=run_directory)
        return {"preset": {"name": preset}}

    monkeypatch.setattr(service_module, "setup_preview", fake_preview)
    service = ReconFrameService(); service.open_audit(audit_path)
    result = service.preview_setup(audit_path=None, run_directory=tmp_path / "run", preset_name="Balanced")
    assert result == {"preset": {"name": "Balanced"}}
    assert captured["audit"]["counts"]["discovered_images"] == 4
    assert captured["run_directory"] == tmp_path / "run"


def test_run_creation_preserves_portable_audit_and_only_referenced_thumbnails(tmp_path: Path) -> None:
    source = tmp_path / "images"
    _photo(source / "one.png", (10, 20, 30), (24, 16))
    _photo(source / "nested/two.png", (40, 50, 60), (16, 24))
    audit_output = tmp_path / "reviewed-audit"
    run_audit(source, audit_output, AuditSettings(thumbnail_max_dimension=12))
    source_audit = json.loads((audit_output / "audit.json").read_text(encoding="utf-8"))

    run = tmp_path / "run"
    service = ReconFrameService()
    status = service.create_run(
        image_directory=source, audit_path=audit_output / "audit.json",
        run_directory=run, preset_name="Balanced",
    )
    artifact = json.loads((run / "run.json").read_text(encoding="utf-8"))["artifacts"]["audit"]
    assert artifact == "input/audit/audit.json"
    preserved_path = run / artifact
    preserved = json.loads(preserved_path.read_text(encoding="utf-8"))
    assert status["audit"]["available"] is True and status["audit"]["status"] == "complete"
    assert preserved["images"] == source_audit["images"]
    assert not (run / "input/audit/report.html").exists()
    assert not (run / "input/audit/images.csv").exists()
    for image in preserved["images"]:
        reference = Path(image["thumbnail"])
        assert not reference.is_absolute() and ".." not in reference.parts
        assert (preserved_path.parent / reference).is_file()
        assert preserved_path.parent.resolve() in (preserved_path.parent / reference).resolve().parents

    shutil.rmtree(audit_output)
    reopened = ReconFrameService(); reopened_status = reopened.open_run(run)
    assert reopened_status["audit"]["status"] == "complete"
    assert reopened.audit_thumbnail(0).read_bytes().startswith(b"\xff\xd8")

    moved = tmp_path / "moved-run"
    shutil.move(run, moved)
    moved_service = ReconFrameService(); moved_status = moved_service.open_run(moved)
    assert moved_status["audit"]["status"] == "complete"
    assert moved_service.audit_result()["counts"]["decoded_images"] == 2
    assert moved_service.audit_thumbnail(1).is_file()


def test_run_creation_rejects_external_thumbnail_dependency(tmp_path: Path) -> None:
    source = tmp_path / "images"
    _photo(source / "one.png", (10, 20, 30), (16, 16))
    _photo(source / "two.png", (20, 30, 40), (16, 16))
    audit_output = tmp_path / "audit"
    run_audit(source, audit_output, AuditSettings(thumbnail_max_dimension=8))
    audit_path = audit_output / "audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["images"][0]["thumbnail"] = str(audit_output / audit["images"][0]["thumbnail"])
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    with pytest.raises(WorkspaceError, match="thumbnail path must be relative"):
        ReconFrameService().create_run(
            image_directory=source, audit_path=audit_path,
            run_directory=tmp_path / "run", preset_name="Balanced",
        )
