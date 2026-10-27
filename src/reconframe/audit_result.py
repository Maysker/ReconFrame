from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from .errors import AuditError, VerificationError
from .inputs.verification import verify_audit


def _read_audit(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AuditError(f"Could not read audit results: {error}") from error
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise AuditError("Audit results have an unsupported or missing schema version")
    if not isinstance(value.get("images"), list) or not isinstance(value.get("counts"), dict):
        raise AuditError("Audit results are missing image or count data")
    if not isinstance(value.get("camera_groups"), list) or not isinstance(value.get("exact_duplicate_groups"), list):
        raise AuditError("Audit results are missing camera or duplicate groups")
    return value


def _distribution(images: list[dict[str, Any]], key: str) -> dict[str, float | None]:
    values = [
        float(image["diagnostics"][key]) for image in images
        if isinstance(image.get("diagnostics"), dict) and image["diagnostics"].get(key) is not None
    ]
    return {
        "minimum": min(values) if values else None,
        "median": statistics.median(values) if values else None,
        "maximum": max(values) if values else None,
    }


def _camera_name(exif: dict[str, Any]) -> str | None:
    values = [str(exif[key]).strip() for key in ("camera_make", "camera_model") if exif.get(key) not in (None, "")]
    return " / ".join(values) or None


def _image_value(
    image: dict[str, Any],
    index: int,
    audit_root: Path,
    source_root: str | None,
) -> tuple[dict[str, Any], list[str]]:
    exif = image.get("exif") if isinstance(image.get("exif"), dict) else {}
    diagnostics = image.get("diagnostics") if isinstance(image.get("diagnostics"), dict) else None
    issues: list[str] = []
    thumbnail_url = None
    thumbnail = image.get("thumbnail")
    if image.get("decode_success"):
        if not isinstance(thumbnail, str):
            issues.append(f"Thumbnail is missing for {image.get('relative_path', f'image {index}')}")
        else:
            candidate = (audit_root / thumbnail).resolve()
            if audit_root != candidate and audit_root not in candidate.parents:
                issues.append(f"Thumbnail path is unsafe for {image.get('relative_path', f'image {index}')}")
            elif not candidate.is_file():
                issues.append(f"Thumbnail artifact is missing for {image.get('relative_path', f'image {index}')}")
            else:
                thumbnail_url = f"/api/audit/thumbnail/{index}"
    warnings = [str(value) for value in image.get("metadata_warnings", [])]
    warnings.extend(str(value) for value in image.get("camera_group_warnings", []))
    decode_error = str(image["decode_error"]) if image.get("decode_error") else None
    if decode_error and source_root:
        source_path = str(Path(source_root) / str(image.get("relative_path", "")))
        decode_error = decode_error.replace(source_path, str(image.get("relative_path", "image")))
        decode_error = decode_error.replace(source_root, "[image folder]")
    if decode_error:
        warnings.append(decode_error)
    return {
        "index": index,
        "relative_path": image.get("relative_path"),
        "filename": image.get("filename"),
        "file_size_bytes": image.get("file_size_bytes"),
        "sha256": image.get("sha256"),
        "decode_success": bool(image.get("decode_success")),
        "decode_error": decode_error,
        "image_format": image.get("image_format"),
        "stored_dimensions": [image.get("width"), image.get("height")],
        "display_dimensions": [image.get("orientation_corrected_width"), image.get("orientation_corrected_height")],
        "mode": image.get("mode"),
        "channels": image.get("channels"),
        "thumbnail_url": thumbnail_url,
        "camera_group": image.get("proposed_camera_group"),
        "camera_group_confidence": image.get("camera_group_confidence"),
        "exact_duplicate_group": image.get("exact_duplicate_group"),
        "physical_aliases": list(image.get("physical_aliases") or []),
        "camera": _camera_name(exif),
        "exif": {
            key: exif.get(key) for key in (
                "orientation", "capture_datetime", "digitized_datetime", "offset_time", "offset_time_original",
                "camera_make", "camera_model", "camera_serial_number", "lens_make", "lens_model", "lens_serial",
                "focal_length_mm", "focal_length_35mm_equivalent_mm", "exposure_time_seconds", "f_number", "iso",
                "exposure_bias_ev", "gps_latitude", "gps_longitude", "gps_altitude_m",
            )
        },
        "diagnostics": diagnostics,
        "warnings": warnings,
    }, issues


def load_audit_result(audit_path: Path, *, verify_source: bool = False) -> dict[str, Any]:
    path = audit_path.expanduser().resolve(strict=True)
    audit = _read_audit(path)
    audit_root = path.parent
    raw_images = audit["images"]
    images: list[dict[str, Any]] = []
    artifact_issues: list[str] = []
    for index, image in enumerate(raw_images):
        if not isinstance(image, dict) or not image.get("relative_path"):
            raise AuditError(f"Audit image record {index} is malformed")
        value, issues = _image_value(image, index, audit_root, audit.get("source_root"))
        images.append(value)
        artifact_issues.extend(issues)

    decoded = [image for image in images if image["decode_success"]]
    computed_counts = {
        "discovered_images": len(images),
        "decoded_images": len(decoded),
        "decode_failures": len(images) - len(decoded),
        "exact_duplicate_groups": len(audit["exact_duplicate_groups"]),
        "proposed_camera_groups": len(audit["camera_groups"]),
        "physical_aliases": sum(len(image["physical_aliases"]) for image in images),
    }
    for key, value in computed_counts.items():
        if audit["counts"].get(key) != value:
            raise AuditError(f"Audit count {key!r} is inconsistent with its records")

    image_paths = {image["relative_path"] for image in images}
    duplicate_groups = []
    duplicate_memberships: dict[str, str] = {}
    for group in audit["exact_duplicate_groups"]:
        if not isinstance(group, dict):
            raise AuditError("Audit duplicate group is malformed")
        members = list(group.get("images") or [])
        if not members or group.get("image_count") != len(members) or not set(members).issubset(image_paths):
            raise AuditError("Audit duplicate group references unknown images")
        for member in members:
            if member in duplicate_memberships:
                raise AuditError("Audit image appears in more than one duplicate group")
            duplicate_memberships[member] = str(group.get("group_id"))
        duplicate_groups.append({
            "group_id": group.get("group_id"), "image_count": group.get("image_count"),
            "images": members, "sha256": group.get("sha256"),
        })

    camera_groups = []
    grouped_paths: set[str] = set()
    camera_memberships: dict[str, str] = {}
    for group in audit["camera_groups"]:
        if not isinstance(group, dict):
            raise AuditError("Audit camera group is malformed")
        members = list(group.get("images") or [])
        if not members or group.get("image_count") != len(members) or not set(members).issubset(image_paths):
            raise AuditError("Audit camera group references unknown images")
        if any(member in camera_memberships for member in members):
            raise AuditError("Audit image appears in more than one camera group")
        camera_memberships.update({member: str(group.get("group_id")) for member in members})
        grouped_paths.update(members)
        evidence = group.get("evidence") if isinstance(group.get("evidence"), dict) else {}
        camera_groups.append({
            "group_id": group.get("group_id"), "image_count": group.get("image_count"),
            "images": members, "confidence": group.get("confidence"),
            "warnings": list(group.get("warnings") or []), "evidence": evidence,
        })
    if grouped_paths != image_paths:
        raise AuditError("Audit camera groups do not cover the discovered images")
    for image in images:
        path_name = image["relative_path"]
        if image.get("camera_group") != camera_memberships.get(path_name):
            raise AuditError("Audit image camera-group assignment is inconsistent")
        if image.get("exact_duplicate_group") != duplicate_memberships.get(path_name):
            raise AuditError("Audit image duplicate-group assignment is inconsistent")

    resolutions = Counter(
        tuple(image["display_dimensions"]) for image in decoded
        if all(value is not None for value in image["display_dimensions"])
    )
    cameras = Counter(image["camera"] for image in decoded if image["camera"])
    focal_lengths = sorted({
        float(image["exif"]["focal_length_mm"]) for image in decoded
        if image["exif"].get("focal_length_mm") is not None
    })
    gps_count = sum(
        image["exif"].get("gps_latitude") is not None and image["exif"].get("gps_longitude") is not None
        for image in decoded
    )
    timestamp_count = sum(bool(image["exif"].get("capture_datetime")) for image in decoded)
    orientation_count = sum(image["exif"].get("orientation") is not None for image in decoded)
    missing_camera_count = sum(not image["camera"] for image in decoded)

    warnings: list[dict[str, Any]] = []
    def add_warning(kind: str, title: str, detail: str, count: int) -> None:
        if count:
            warnings.append({"kind": kind, "title": title, "detail": detail, "count": count})
    add_warning("decode_failures", "Unreadable images", "These files could not be decoded and need review.", computed_counts["decode_failures"])
    add_warning("duplicates", "Exact duplicate groups", "Exact byte-identical images are present; source files were not changed.", computed_counts["exact_duplicate_groups"])
    add_warning("physical_aliases", "Physical file aliases", "Multiple paths refer to the same physical file.", computed_counts["physical_aliases"])
    add_warning("multiple_camera_groups", "Multiple proposed camera groups", audit.get("camera_group_policy", "Review the proposed groups."), max(0, len(camera_groups) - 1))
    add_warning("mixed_resolutions", "Mixed source resolutions", "Decoded images contain more than one orientation-corrected resolution.", max(0, len(resolutions) - 1))
    add_warning("missing_camera_metadata", "Missing camera identity", "Camera make/model metadata is unavailable for these decoded images.", missing_camera_count)
    backend_warning_count = sum(len(image["warnings"]) for image in images)
    add_warning("backend_warnings", "Image and grouping metadata warnings", "Review the warnings attached to affected images and camera groups.", backend_warning_count)
    if artifact_issues:
        warnings.append({"kind": "artifact_issues", "title": "Audit artifact issues", "detail": "; ".join(artifact_issues), "count": len(artifact_issues)})

    result = {
        "available": True,
        "source_root": str(Path(audit.get("source_root", "")).resolve()),
        "status": "inconsistent" if artifact_issues else "complete",
        "message": "Audit results contain missing thumbnail artifacts." if artifact_issues else "Photo audit complete",
        "finished_at": audit.get("finished_at"),
        "counts": computed_counts,
        "summary": {
            "resolutions": [{"width": key[0], "height": key[1], "image_count": count} for key, count in sorted(resolutions.items())],
            "cameras": [{"name": key, "image_count": count} for key, count in sorted(cameras.items())],
            "focal_lengths_mm": focal_lengths,
            "gps_coverage": {"images": gps_count, "decoded_images": len(decoded)},
            "timestamp_coverage": {"images": timestamp_count, "decoded_images": len(decoded)},
            "orientation_metadata": {"images": orientation_count, "decoded_images": len(decoded)},
            "diagnostics": {
                "focus_variance_of_laplacian": _distribution(images, "focus_variance_of_laplacian"),
                "dark_clipped_percent": _distribution(images, "dark_clipped_percent"),
                "highlight_clipped_percent": _distribution(images, "highlight_clipped_percent"),
                "mean_luminance": _distribution(images, "mean_luminance"),
            },
        },
        "advisory_note": "Focus and exposure diagnostics are advisory; ReconFrame does not automatically exclude images.",
        "camera_group_policy": audit.get("camera_group_policy"),
        "camera_groups": camera_groups,
        "exact_duplicate_groups": duplicate_groups,
        "warnings": warnings,
        "images": images,
    }
    if verify_source:
        try:
            verification = verify_audit(path)
            result["verification"] = {
                "status": "verified", "verified_images": verification["verified_images"], "error": None,
            }
        except VerificationError as error:
            result["verification"] = {"status": "failed", "verified_images": None, "error": str(error)}
            result["status"] = "source_changed"
            result["message"] = "Audit results are available, but source verification failed."
            result["warnings"].insert(0, {
                "kind": "verification_failure", "title": "Source verification failed",
                "detail": str(error), "count": 1,
            })
    else:
        result["verification"] = {"status": "not_checked", "verified_images": None, "error": None}
    return result


def audit_image_detail(audit_path: Path, index: int) -> dict[str, Any]:
    result = load_audit_result(audit_path)
    if index < 0 or index >= len(result["images"]):
        raise AuditError("Unknown audit image")
    return {"available": True, "image": result["images"][index], "advisory_note": result["advisory_note"]}


def audit_thumbnail_path(audit_path: Path, index: int) -> Path:
    path = audit_path.expanduser().resolve(strict=True)
    audit = _read_audit(path)
    if index < 0 or index >= len(audit["images"]):
        raise AuditError("Unknown audit image")
    relative = audit["images"][index].get("thumbnail")
    if not isinstance(relative, str):
        raise AuditError("This audit image has no thumbnail")
    candidate = (path.parent / relative).resolve()
    if path.parent != candidate and path.parent not in candidate.parents:
        raise AuditError("Audit thumbnail path is unsafe")
    if not candidate.is_file():
        raise AuditError("Audit thumbnail is missing")
    return candidate
