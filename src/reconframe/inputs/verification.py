from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from reconframe.errors import VerificationError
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

    current = {candidate.relative_path: candidate for candidate in discover_images(source)}
    failures: list[str] = []
    verified = 0
    audited_paths = {record["relative_path"] for record in records}
    for record in records:
        relative = record["relative_path"]
        candidate = current.get(relative)
        if candidate is None or candidate.path is None:
            failures.append(f"Missing audited image: {relative}")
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
