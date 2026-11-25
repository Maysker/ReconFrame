from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any


POLICY = (
    "Conservative proposal for human review only. Camera identity, lens evidence, stored resolution, "
    "orientation, and focal configuration are kept distinct when evidence differs."
)
LEGACY_ZOOM_WARNING = "Many focal values suggest continuous or uncertain zoom; review grouping manually."


def _text(value: Any) -> str:
    return str(value).strip().casefold() if value not in (None, "") else "unknown"


def _group_id(parts: tuple[Any, ...]) -> str:
    token = "|".join(str(part) for part in parts)
    return "camera-" + hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]


def propose_camera_groups(
    images: list[dict[str, Any]], *, focal_tolerance_mm: float = 0.1, max_distinct_focal_groups: int = 4
) -> list[dict[str, Any]]:
    if focal_tolerance_mm <= 0:
        raise ValueError("focal_tolerance_mm must be positive")
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    undecodable: list[dict[str, Any]] = []

    for image in images:
        if not image.get("decode_success"):
            undecodable.append(image)
            continue
        exif = image["exif"]
        make, model = _text(exif.get("camera_make")), _text(exif.get("camera_model"))
        serial = _text(exif.get("camera_serial_number"))
        if make == "unknown" or model == "unknown":
            base = ("unknown-camera", image["relative_path"])
        else:
            lens = (_text(exif.get("lens_make")), _text(exif.get("lens_model")), _text(exif.get("lens_serial")))
            physical = (make, model, serial if serial != "unknown" else "serial-unavailable")
            base = (physical, lens, (image["width"], image["height"]), exif.get("orientation", "missing"))
        buckets[base].append(image)

    groups: list[dict[str, Any]] = []
    for base, members in sorted(buckets.items(), key=lambda item: str(item[0])):
        assignments: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for member in members:
            focal = member["exif"].get("focal_length_mm")
            if focal is None:
                key = f"missing-{member['relative_path']}"
            else:
                bin_index = round(float(focal) / focal_tolerance_mm)
                key = (f"focal-{bin_index * focal_tolerance_mm:.3f}" if focal_tolerance_mm >= 0.001
                       else f"focal-bin-{bin_index}")
            assignments[key].append(member)
        continuous_zoom = sum(key.startswith("focal-") for key in assignments) > max_distinct_focal_groups

        for focal_key, assigned in sorted(assignments.items()):
            first = min(assigned, key=lambda image: image["relative_path"])
            exif = first["exif"]
            warnings: list[str] = []
            confidence = "high"
            if exif.get("camera_serial_number") is None:
                warnings.append("Camera serial unavailable; make/model alone does not prove one physical camera.")
                confidence = "review_required"
            if _text(exif.get("camera_make")) == "unknown" or _text(exif.get("camera_model")) == "unknown":
                warnings.append("Camera make/model missing; image is conservatively isolated.")
                confidence = "low"
            if focal_key.startswith("missing-"):
                warnings.append("Focal length missing; image is conservatively isolated.")
                confidence = "low"
            if continuous_zoom:
                warnings.append("Many focal values suggest continuous or uncertain zoom. Review the separate focal groups.")
                if confidence == "high":
                    confidence = "review_required"
            paths = sorted(member["relative_path"] for member in assigned)
            focal_values = {member["exif"].get("focal_length_mm") for member in assigned}
            group_id = _group_id((base, focal_key))
            group = {
                "group_id": group_id,
                "image_count": len(paths),
                "images": paths,
                "confidence": confidence,
                "warnings": warnings,
                "evidence": {
                    "camera_make": exif.get("camera_make"),
                    "camera_model": exif.get("camera_model"),
                    "camera_serial_number": exif.get("camera_serial_number"),
                    "lens_make": exif.get("lens_make"),
                    "lens_model": exif.get("lens_model"),
                    "lens_serial": exif.get("lens_serial"),
                    "stored_resolution": [first["width"], first["height"]],
                    "exif_orientation": exif.get("orientation"),
                    "focal_lengths_mm": sorted(value for value in focal_values if value is not None),
                },
            }
            groups.append(group)
            for member in assigned:
                member["proposed_camera_group"] = group_id
                member["camera_group_confidence"] = confidence
                member["camera_group_warnings"] = list(warnings)

    for image in undecodable:
        group_id = _group_id(("decode-failure", image["relative_path"]))
        warning = "Image could not be decoded; intrinsic evidence is unavailable."
        image["proposed_camera_group"] = group_id
        image["camera_group_confidence"] = "low"
        image["camera_group_warnings"] = [warning]
        groups.append(
            {
                "group_id": group_id,
                "image_count": 1,
                "images": [image["relative_path"]],
                "confidence": "low",
                "warnings": [warning],
                "evidence": {},
            }
        )
    return groups
