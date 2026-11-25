from __future__ import annotations

import csv
import errno
import json
import os
from pathlib import Path

import pytest
from PIL import Image

from reconframe.errors import AuditError, VerificationError
from reconframe.inputs.audit import AuditSettings, run_audit
from reconframe.inputs.discovery import discover_images
from reconframe.inputs.verification import verify_audit


def _image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (32, 24)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def test_audit_writes_generic_self_contained_outputs(tmp_path: Path) -> None:
    source = tmp_path / "images"
    _image(source / "one.jpg", (20, 40, 60))
    _image(source / "nested" / "two.png", (250, 240, 230), (16, 30))
    (source / "ignore.txt").write_text("not an image", encoding="utf-8")

    output = tmp_path / "audit"
    result = run_audit(source, output, AuditSettings(analysis_max_dimension=20, thumbnail_max_dimension=12))

    assert result["counts"]["discovered_images"] == 2
    assert result["counts"]["decoded_images"] == 2
    assert {path.name for path in output.iterdir()} == {"audit.json", "images.csv", "report.html", "thumbnails"}
    saved = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    assert saved["application"]["name"] == "ReconFrame"
    assert [image["relative_path"] for image in saved["images"]] == ["nested/two.png", "one.jpg"]
    assert all((output / image["thumbnail"]).is_file() for image in saved["images"])
    with (output / "images.csv").open(encoding="utf-8", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 2
    assert "ReconFrame image audit" in (output / "report.html").read_text(encoding="utf-8")


def test_exif_orientation_and_diagnostics_are_recorded(tmp_path: Path) -> None:
    source = tmp_path / "images"
    source.mkdir()
    image = Image.new("RGB", (10, 20), (0, 0, 0))
    exif = Image.Exif()
    exif[274] = 6
    exif[271] = "Example Make"
    exif[272] = "Example Model"
    exif[36867] = "2026:01:02 03:04:05"
    exif[37386] = 35
    image.save(source / "oriented.jpg", exif=exif)

    result = run_audit(source, tmp_path / "audit")
    record = result["images"][0]
    assert (record["width"], record["height"]) == (10, 20)
    assert (record["orientation_corrected_width"], record["orientation_corrected_height"]) == (20, 10)
    assert record["exif"]["camera_make"] == "Example Make"
    assert record["exif"]["capture_datetime"] == "2026:01:02 03:04:05"
    assert record["exif"]["focal_length_mm"] == 35
    assert record["diagnostics"]["dark_clipped_percent"] > 99
    assert record["diagnostics"]["focus_variance_of_laplacian"] == 0


def test_exact_duplicates_and_physical_aliases(tmp_path: Path) -> None:
    source = tmp_path / "images"
    _image(source / "a.png", (1, 2, 3))
    (source / "b.png").write_bytes((source / "a.png").read_bytes())
    (source / "hardlink.png").hardlink_to(source / "a.png")
    result = run_audit(source, tmp_path / "audit")
    assert result["counts"]["discovered_images"] == 2
    assert result["counts"]["physical_aliases"] == 1
    assert result["counts"]["exact_duplicate_groups"] == 1


def test_decode_failure_is_reported(tmp_path: Path) -> None:
    source = tmp_path / "images"
    source.mkdir()
    (source / "broken.jpg").write_bytes(b"not jpeg data")
    result = run_audit(source, tmp_path / "audit")
    assert result["counts"]["decode_failures"] == 1
    assert result["images"][0]["decode_success"] is False
    assert result["images"][0]["decode_error"]


def test_nonempty_output_is_rejected(tmp_path: Path) -> None:
    source, output = tmp_path / "images", tmp_path / "audit"
    _image(source / "one.jpg", (1, 2, 3))
    output.mkdir()
    (output / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(AuditError, match="new or empty"):
        run_audit(source, output)


def test_verification_detects_changed_source(tmp_path: Path) -> None:
    source = tmp_path / "images"
    image = source / "one.png"
    _image(image, (1, 2, 3))
    output = tmp_path / "audit"
    run_audit(source, output)
    assert verify_audit(output / "audit.json")["verified_images"] == 1
    _image(image, (4, 5, 6))
    with pytest.raises(VerificationError, match="changed"):
        verify_audit(output / "audit.json")


@pytest.mark.parametrize("error_type, error_number", [(PermissionError, errno.EACCES), (OSError, errno.EIO)])
def test_traversal_errors_block_audit_and_verification(tmp_path, monkeypatch, error_type, error_number) -> None:
    source = tmp_path / "images"
    blocked = source / "nested"
    _image(source / "visible.png", (1, 2, 3))
    _image(blocked / "hidden.png", (1, 2, 3))
    run_audit(source, tmp_path / "before")
    scandir = os.scandir

    def failing_scandir(path):
        if path == str(blocked):
            raise error_type(error_number, os.strerror(error_number), path)
        return scandir(path)

    monkeypatch.setattr(os, "scandir", failing_scandir)
    with pytest.raises(AuditError, match="Could not scan photo directory.*nested"):
        run_audit(source, tmp_path / "failed")
    assert not (tmp_path / "failed/audit.json").exists()
    with pytest.raises(VerificationError, match="Could not scan photo directory.*nested"):
        verify_audit(tmp_path / "before/audit.json")


def test_discovery_reports_an_unreadable_directory(tmp_path: Path) -> None:
    source = tmp_path / "images"
    blocked = source / "private"
    _image(blocked / "hidden.png", (1, 2, 3))
    original_mode = blocked.stat().st_mode & 0o777
    blocked.chmod(0)
    try:
        if os.access(blocked, os.R_OK):
            pytest.skip("The test process can read directories regardless of their mode")
        with pytest.raises(AuditError, match="Could not scan photo directory.*private"):
            discover_images(source)
    finally:
        blocked.chmod(original_mode)


def test_fifo_is_rejected_before_opening_or_hashing(tmp_path: Path) -> None:
    source = tmp_path / "images"
    photo = source / "one.png"
    _image(photo, (1, 2, 3))
    _image(source / "two.png", (4, 5, 6))
    run_audit(source, tmp_path / "before")
    photo.unlink()
    os.mkfifo(photo)
    candidate, valid = discover_images(source)
    assert candidate.path is None
    assert "not a regular file" in candidate.discovery_error
    assert valid.relative_path == "two.png" and valid.path is not None
    audit = run_audit(source, tmp_path / "after")
    assert audit["counts"]["decode_failures"] == 1
    assert audit["counts"]["decoded_images"] == 1
    assert "not a regular file" in audit["images"][0]["decode_error"]
    with pytest.raises(VerificationError, match="one.png.*not a regular file"):
        verify_audit(tmp_path / "before/audit.json")
