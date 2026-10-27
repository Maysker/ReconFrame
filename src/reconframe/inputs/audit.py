from __future__ import annotations

import warnings as python_warnings
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

from reconframe import __version__
from reconframe.errors import AuditError
from reconframe.execution import check_cancelled, emit_event
from reconframe.util.hashing import sha256_file
from reconframe.util.json_io import write_json

from .camera_groups import POLICY, propose_camera_groups
from .discovery import SUPPORTED_EXTENSIONS, ImageCandidate, discover_images
from .reporting import write_csv, write_html


EXIF_FIELDS = {
    "orientation": 274,
    "capture_datetime": 36867,
    "digitized_datetime": 36868,
    "offset_time": 36880,
    "offset_time_original": 36881,
    "camera_make": 271,
    "camera_model": 272,
    "camera_serial_number": 42033,
    "lens_make": 42035,
    "lens_model": 42036,
    "lens_serial": 42037,
    "focal_length_mm": 37386,
    "focal_length_35mm_equivalent_mm": 41989,
    "exposure_time_seconds": 33434,
    "f_number": 33437,
    "iso": 34855,
    "exposure_bias_ev": 37380,
}


@dataclass(frozen=True)
class AuditSettings:
    analysis_max_dimension: int = 1600
    thumbnail_max_dimension: int = 360
    thumbnail_jpeg_quality: int = 85
    dark_threshold: int = 5
    highlight_threshold: int = 250
    focal_tolerance_mm: float = 0.1
    max_distinct_focal_groups: int = 4

    def validate(self) -> None:
        if self.analysis_max_dimension < 1 or self.thumbnail_max_dimension < 1:
            raise AuditError("Analysis and thumbnail dimensions must be positive")
        if not 1 <= self.thumbnail_jpeg_quality <= 100:
            raise AuditError("Thumbnail JPEG quality must be between 1 and 100")
        if not 0 <= self.dark_threshold < self.highlight_threshold <= 255:
            raise AuditError("Exposure thresholds must satisfy 0 <= dark < highlight <= 255")
        if self.focal_tolerance_mm <= 0 or self.max_distinct_focal_groups < 1:
            raise AuditError("Camera grouping settings must be positive")


def _clean(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip() or None
    if isinstance(value, str):
        return value.strip().strip("\x00") or None
    try:
        return float(value) if hasattr(value, "numerator") else value
    except (TypeError, ValueError, ZeroDivisionError):
        return str(value)


def _gps_coordinate(values: Any, reference: Any) -> float | None:
    try:
        degrees, minutes, seconds = (float(value) for value in values)
        coordinate = degrees + minutes / 60 + seconds / 3600
        if str(_clean(reference)).upper() in {"S", "W"}:
            coordinate = -coordinate
        return coordinate
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _parse_exif(image: Image.Image) -> tuple[dict[str, Any], list[str]]:
    values = {name: None for name in EXIF_FIELDS}
    values.update({"gps_latitude": None, "gps_longitude": None, "gps_altitude_m": None})
    warnings: list[str] = []
    try:
        with python_warnings.catch_warnings(record=True) as caught:
            python_warnings.simplefilter("always")
            exif = image.getexif()
        warnings.extend(f"EXIF parser warning: {item.message}" for item in caught)
    except Exception as error:
        return values, [f"EXIF read failure: {type(error).__name__}: {error}"]
    if not exif:
        return values, warnings

    try:
        nested = exif.get_ifd(ExifTags.IFD.Exif)
    except Exception as error:
        nested = {}
        warnings.append(f"EXIF sub-IFD warning: {type(error).__name__}: {error}")
    for name, tag in EXIF_FIELDS.items():
        values[name] = _clean(exif.get(tag, nested.get(tag)))

    try:
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
        values["gps_latitude"] = _gps_coordinate(gps.get(2), gps.get(1))
        values["gps_longitude"] = _gps_coordinate(gps.get(4), gps.get(3))
        altitude = gps.get(6)
        if altitude is not None:
            altitude_reference = gps.get(5)
            below_sea_level = altitude_reference == 1 or altitude_reference == b"\x01"
            values["gps_altitude_m"] = float(altitude) * (-1 if below_sea_level else 1)
    except Exception as error:
        warnings.append(f"GPS metadata warning: {type(error).__name__}: {error}")
    return values, warnings


def _diagnostics(rgb: np.ndarray, settings: AuditSettings) -> dict[str, Any]:
    height, width = rgb.shape[:2]
    scale = min(1.0, settings.analysis_max_dimension / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    analysis = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA) if size != (width, height) else rgb
    luminance = (
        0.2126 * analysis[:, :, 0].astype(np.float64)
        + 0.7152 * analysis[:, :, 1].astype(np.float64)
        + 0.0722 * analysis[:, :, 2].astype(np.float64)
    )
    grayscale = np.clip(np.rint(luminance), 0, 255).astype(np.uint8)
    return {
        "analysis_width": size[0],
        "analysis_height": size[1],
        "focus_variance_of_laplacian": float(cv2.Laplacian(grayscale, cv2.CV_64F, ksize=3).var()),
        "dark_clipped_percent": float(np.count_nonzero(luminance <= settings.dark_threshold) / luminance.size * 100),
        "highlight_clipped_percent": float(
            np.count_nonzero(luminance >= settings.highlight_threshold) / luminance.size * 100
        ),
        "mean_luminance": float(luminance.mean()),
        "luminance_standard_deviation": float(luminance.std()),
    }


def _empty_record(candidate: ImageCandidate) -> dict[str, Any]:
    return {
        "relative_path": candidate.relative_path,
        "source_path": candidate.source_path,
        "physical_aliases": list(candidate.physical_aliases),
        "filename": Path(candidate.relative_path).name,
        "extension": Path(candidate.relative_path).suffix.casefold(),
        "file_size_bytes": candidate.file_size_bytes,
        "sha256": None,
        "exact_duplicate_group": None,
        "decode_success": False,
        "decode_error": candidate.discovery_error,
        "image_format": None,
        "width": None,
        "height": None,
        "orientation_corrected_width": None,
        "orientation_corrected_height": None,
        "mode": None,
        "channels": None,
        "exif": {name: None for name in (*EXIF_FIELDS, "gps_latitude", "gps_longitude", "gps_altitude_m")},
        "metadata_warnings": [],
        "diagnostics": None,
        "thumbnail": None,
        "proposed_camera_group": None,
        "camera_group_confidence": None,
        "camera_group_warnings": [],
    }


def _audit_one(candidate: ImageCandidate, index: int, output: Path, settings: AuditSettings) -> dict[str, Any]:
    record = _empty_record(candidate)
    if candidate.path is None:
        return record
    try:
        record["sha256"] = sha256_file(candidate.path)
        with Image.open(candidate.path) as image:
            exif, metadata_warnings = _parse_exif(image)
            image.load()
            corrected = ImageOps.exif_transpose(image).convert("RGB")
            record.update(
                {
                    "decode_success": True,
                    "decode_error": None,
                    "image_format": image.format,
                    "width": image.width,
                    "height": image.height,
                    "orientation_corrected_width": corrected.width,
                    "orientation_corrected_height": corrected.height,
                    "mode": image.mode,
                    "channels": len(image.getbands()),
                    "exif": exif,
                    "metadata_warnings": metadata_warnings,
                    "diagnostics": _diagnostics(np.asarray(corrected), settings),
                }
            )
            thumbnail_name = f"{index:06d}-{record['sha256'][:12]}.jpg"
            preview = corrected.copy()
            preview.thumbnail(
                (settings.thumbnail_max_dimension, settings.thumbnail_max_dimension), Image.Resampling.LANCZOS
            )
            thumbnail_path = output / "thumbnails" / thumbnail_name
            thumbnail_path.parent.mkdir(parents=True, exist_ok=True)
            preview.save(
                thumbnail_path,
                format="JPEG",
                quality=settings.thumbnail_jpeg_quality,
                optimize=False,
                progressive=False,
            )
            record["thumbnail"] = f"thumbnails/{thumbnail_name}"
    except Exception as error:
        record["decode_success"] = False
        record["decode_error"] = f"{type(error).__name__}: {error}"
        record["diagnostics"] = None
        record["thumbnail"] = None
    return record


def _assign_duplicates(images: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for image in images:
        if image.get("sha256"):
            by_hash[image["sha256"]].append(image)
    duplicates = []
    for number, (digest, members) in enumerate(
        ((digest, members) for digest, members in sorted(by_hash.items()) if len(members) > 1), start=1
    ):
        group_id = f"duplicate-{number:04d}"
        paths = sorted(member["relative_path"] for member in members)
        for member in members:
            member["exact_duplicate_group"] = group_id
        duplicates.append({"group_id": group_id, "sha256": digest, "image_count": len(paths), "images": paths})
    return duplicates


def run_audit(source_root: Path, output_dir: Path, settings: AuditSettings | None = None) -> dict[str, Any]:
    settings = settings or AuditSettings()
    settings.validate()
    source = source_root.expanduser().resolve(strict=True)
    output = output_dir.expanduser().resolve()
    if not source.is_dir():
        raise AuditError(f"Image source is not a directory: {source}")
    if output == source or source in output.parents:
        raise AuditError("Audit output must not be inside the source image directory")
    if output.exists() and any(output.iterdir()):
        raise AuditError(f"Audit output must be new or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    started_at = datetime.now(UTC).isoformat()
    candidates = discover_images(source)
    images = []
    for index, candidate in enumerate(candidates, start=1):
        check_cancelled()
        images.append(_audit_one(candidate, index, output, settings))
        emit_event(
            kind="progress",
            phase="Photo audit",
            current=index,
            total=len(candidates),
            message=f"Photo audit: {index} / {len(candidates)} images",
        )
    check_cancelled()
    duplicates = _assign_duplicates(images)
    camera_groups = propose_camera_groups(
        images,
        focal_tolerance_mm=settings.focal_tolerance_mm,
        max_distinct_focal_groups=settings.max_distinct_focal_groups,
    )
    decoded = [image for image in images if image["decode_success"]]
    audit = {
        "schema_version": 1,
        "application": {"name": "ReconFrame", "version": __version__},
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(),
        "source_root": str(source),
        "settings": asdict(settings),
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "counts": {
            "discovered_images": len(images),
            "decoded_images": len(decoded),
            "decode_failures": len(images) - len(decoded),
            "exact_duplicate_groups": len(duplicates),
            "proposed_camera_groups": len(camera_groups),
            "physical_aliases": sum(len(image["physical_aliases"]) for image in images),
        },
        "exact_duplicate_groups": duplicates,
        "camera_group_policy": POLICY,
        "camera_groups": camera_groups,
        "images": images,
    }
    write_json(output / "audit.json", audit)
    write_csv(output / "images.csv", images)
    write_html(output / "report.html", audit)
    return audit
