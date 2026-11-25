import json

import pytest

from reconframe.config import ReconstructionConfig
from reconframe.errors import WorkspaceError
from reconframe.inputs.camera_groups import propose_camera_groups
from reconframe.workspace import prepare_workspace


def _record(path: str, focal: float | None, width: int = 4000) -> dict:
    return {
        "relative_path": path,
        "decode_success": True,
        "width": width,
        "height": 3000,
        "exif": {
            "camera_make": "Example",
            "camera_model": "Camera",
            "camera_serial_number": "123",
            "lens_make": "Example",
            "lens_model": "Prime",
            "lens_serial": "456",
            "orientation": 1,
            "focal_length_mm": focal,
        },
    }


def test_grouping_supports_multiple_cameras_resolutions_and_focals() -> None:
    images = [_record("a.jpg", 24), _record("b.jpg", 24), _record("c.jpg", 50), _record("d.jpg", 24, 2000)]
    groups = propose_camera_groups(images)
    assert sorted(group["image_count"] for group in groups) == [1, 1, 2]
    assert len({image["proposed_camera_group"] for image in images}) == 3


@pytest.mark.parametrize("focal_count", [4, 5])
def test_zoom_keeps_focal_bins_and_unknowns_separate_and_stable(focal_count: int) -> None:
    focals = [24, 28, 35, 50, 85][:focal_count]
    images = [_record(f"{focal}.jpg", focal) for focal in focals]
    images += [_record("near.jpg", 24.02), _record("unknown-a.jpg", None), _record("unknown-b.jpg", None)]

    groups = propose_camera_groups(images)
    assert groups == propose_camera_groups(list(reversed(images)))
    assert len(groups) == focal_count + 2
    assert groups[0]["images"] == ["24.jpg", "near.jpg"]
    assert groups[0]["evidence"]["focal_lengths_mm"] == [24, 24.02]
    assert [group["images"] for group in groups[-2:]] == [["unknown-a.jpg"], ["unknown-b.jpg"]]
    assert all(group["confidence"] == "low" for group in groups[-2:])
    assert all(any("uncertain zoom" in warning for warning in group["warnings"]) == (focal_count == 5)
               for group in groups)
    assert groups[0]["group_id"] == propose_camera_groups([_record("24.jpg", 24)])[0]["group_id"]


def test_sub_millimetre_tolerance_keeps_distinct_bins() -> None:
    images = [_record("a.jpg", 24.0), _record("b.jpg", 24.0002)]
    assert len(propose_camera_groups(images, focal_tolerance_mm=0.0001)) == 2


def test_legacy_collapsed_audit_requires_fresh_audit_only_for_new_runs(tmp_path) -> None:
    images = [_record(f"{focal}.jpg", focal) for focal in (24, 28, 35, 50, 85)]
    for image in images:
        image.update(proposed_camera_group="old-zoom", sha256="recorded-digest", file_size_bytes=42)
    group = {"group_id": "old-zoom", "images": [image["relative_path"] for image in images], "confidence": "review_required"}
    legacy_group = {**group, "warnings": ["Many focal values suggest continuous or uncertain zoom; review grouping manually."]}
    audit = {"source_root": str(tmp_path / "photos"), "images": images, "camera_groups": [legacy_group]}
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit))
    config = ReconstructionConfig()

    new_root = tmp_path / "new"
    with pytest.raises(WorkspaceError, match="fresh photo audit"):
        prepare_workspace(new_root, audit_path=audit_path, audit=audit, config=config, resume=False)
    assert not new_root.exists()

    # Recreate the workspace v1.0.0 would have accepted, including the original audit bytes.
    old_root, run, _ = prepare_workspace(tmp_path / "old", audit_path=audit_path,
                                         audit={**audit, "camera_groups": [group]}, config=config, resume=False)
    preserved_paths = [old_root / run["artifacts"][key] for key in ("input_manifest", "audit", "requested_config")]
    before = [path.read_bytes() for path in preserved_paths]
    _, _, resumed = prepare_workspace(old_root, audit_path=preserved_paths[1], audit=audit, config=config, resume=True)
    assert [group["group_id"] for group in resumed["camera_groups"]] == ["old-zoom"]
    assert [path.read_bytes() for path in preserved_paths] == before
