from __future__ import annotations

import json
from pathlib import Path
from stat import S_ISREG
from typing import Any

from reconframe.errors import AuditError, VerificationError
from reconframe.execution import check_cancelled
from reconframe.util.hashing import sha256_file

from .discovery import discover_images


def verify_audit(audit_path: Path) -> dict[str, Any]:
    """Verify that audited source files still match their recorded paths, sizes, and hashes."""
    try:
        audit = json.loads(audit_path.expanduser().resolve(strict=True).read_text(encoding="utf-8"))
        source = Path(audit["source_root"]).resolve(strict=True)
        records = audit["images"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise VerificationError(f"Could not read audit: {error}") from error

    try:
        current = {candidate.relative_path: candidate for candidate in discover_images(source)}
    except AuditError as error:
        raise VerificationError(str(error)) from error
    failures: list[str] = []
    verified = 0
    audited_paths = {record["relative_path"] for record in records}
    for record in records:
        relative = record["relative_path"]
        candidate = current.get(relative)
        if candidate is None:
            failures.append(f"Missing audited image: {relative}")
            continue
        if candidate.path is None:
            failures.append(f"Cannot verify audited image {relative}: {candidate.discovery_error}")
            continue
        if candidate.file_size_bytes != record.get("file_size_bytes"):
            failures.append(f"File size changed: {relative}")
            continue
        if record.get("sha256") and sha256_file(candidate.path) != record["sha256"]:
            failures.append(f"SHA-256 changed: {relative}")
            continue
        verified += 1
    extras = sorted(set(current) - audited_paths)
    if extras:
        failures.append("New supported images appeared: " + ", ".join(extras))
    result = {"source_root": str(source), "verified_images": verified, "failures": failures}
    if failures:
        raise VerificationError("Audit verification failed:\n- " + "\n- ".join(failures))
    return result


def verify_selected_originals(manifest: dict[str, Any], selected_names: list[str]) -> None:
    """Verify the frozen identities of photos that dense preparation will read."""
    source = Path(manifest["source_root"]).resolve()
    records = {record["relative_path"]: record for record in manifest["images"]}
    for name in sorted(selected_names):
        check_cancelled()
        record = records.get(name, {})
        digest = record.get("sha256")
        if not digest:
            raise VerificationError(f"Missing frozen SHA-256 for selected photo: {name}")
        try:
            resolved = (source / name).resolve(strict=True)
            if source not in resolved.parents:
                raise VerificationError(f"Selected photo is outside the original photo folder: {name}")
            stat = resolved.stat()
            if not S_ISREG(stat.st_mode):
                raise VerificationError(f"Selected photo is not a regular file: {name}")
            if stat.st_size != record.get("file_size_bytes"):
                raise VerificationError(f"File size changed for selected photo: {name}")
            if sha256_file(resolved) != digest:
                raise VerificationError(f"SHA-256 changed for selected photo: {name}")
        except VerificationError:
            raise
        except (OSError, RuntimeError) as error:
            raise VerificationError(f"Could not verify selected photo {name}: {error}") from error
