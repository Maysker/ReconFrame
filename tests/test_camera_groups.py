from reconframe.inputs.camera_groups import propose_camera_groups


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
