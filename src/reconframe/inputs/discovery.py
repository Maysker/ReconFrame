from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from stat import S_ISREG

from reconframe.errors import AuditError


SUPPORTED_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"})


@dataclass(frozen=True)
class ImageCandidate:
    path: Path | None
    relative_path: str
    source_path: str | None
    file_size_bytes: int | None
    physical_aliases: tuple[str, ...] = field(default_factory=tuple)
    discovery_error: str | None = None


def _raise_scan_error(error: OSError) -> None:
    raise AuditError(f"Could not scan photo directory {error.filename!r}: {error.strerror or error}") from error


def discover_images(source_root: Path) -> list[ImageCandidate]:
    """Discover supported images deterministically without following directories through symlinks."""
    root = source_root.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(f"Image source is not a directory: {root}")

    records: list[dict[str, object]] = []
    physical_files: dict[tuple[int, int], dict[str, object]] = {}
    for directory, subdirectories, filenames in os.walk(root, onerror=_raise_scan_error, followlinks=False):
        subdirectories.sort(key=str.casefold)
        for filename in sorted(filenames, key=str.casefold):
            path = Path(directory) / filename
            if path.suffix.casefold() not in SUPPORTED_EXTENSIONS:
                continue
            relative = path.relative_to(root).as_posix()
            try:
                resolved = path.resolve(strict=True)
                if resolved != root and root not in resolved.parents:
                    records.append(
                        {
                            "path": None,
                            "relative_path": relative,
                            "source_path": str(resolved),
                            "file_size_bytes": None,
                            "physical_aliases": [],
                            "discovery_error": "Symlink target is outside the selected image directory",
                        }
                    )
                    continue
                stat = path.stat()
                if not S_ISREG(stat.st_mode):
                    raise OSError("Photo candidate is not a regular file")
                identity = (stat.st_dev, stat.st_ino)
            except OSError as error:
                records.append(
                    {
                        "path": None,
                        "relative_path": relative,
                        "source_path": None,
                        "file_size_bytes": None,
                        "physical_aliases": [],
                        "discovery_error": f"{type(error).__name__}: {error}",
                    }
                )
                continue
            if identity in physical_files:
                aliases = physical_files[identity]["physical_aliases"]
                assert isinstance(aliases, list)
                aliases.append(relative)
                continue
            record: dict[str, object] = {
                "path": path,
                "relative_path": relative,
                "source_path": str(resolved),
                "file_size_bytes": stat.st_size,
                "physical_aliases": [],
                "discovery_error": None,
            }
            physical_files[identity] = record
            records.append(record)

    records.sort(key=lambda item: str(item["relative_path"]).casefold())
    return [
        ImageCandidate(
            path=item["path"] if isinstance(item["path"], Path) else None,
            relative_path=str(item["relative_path"]),
            source_path=str(item["source_path"]) if item["source_path"] is not None else None,
            file_size_bytes=int(item["file_size_bytes"]) if item["file_size_bytes"] is not None else None,
            physical_aliases=tuple(sorted(str(alias) for alias in item["physical_aliases"])),
            discovery_error=str(item["discovery_error"]) if item["discovery_error"] else None,
        )
        for item in records
    ]
