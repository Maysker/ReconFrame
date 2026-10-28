from __future__ import annotations

import io
import shutil
import stat
import subprocess
import tarfile
from pathlib import Path

import pytest

from reconframe import __version__

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "packaging/debian/build-deb.sh"
needs_dpkg = pytest.mark.skipif(shutil.which("dpkg-deb") is None or shutil.which("git") is None,
                                reason="dpkg-deb and git are required to build the Debian package")


def _build(output: Path, *arguments: str, umask: str | None = None) -> Path:
    command = [str(BUILD), "--output", str(output), *arguments]
    if umask is not None:
        command = ["bash", "-c", 'umask "$1"; shift; exec "$@"', "reconframe-build", umask, *command]
    subprocess.run(command, check=True, capture_output=True, text=True)
    packages = list(output.glob("*.deb"))
    assert len(packages) == 1
    return packages[0]


def _contents(deb: Path) -> list[str]:
    listing = subprocess.run(["dpkg-deb", "--fsys-tarfile", str(deb)], check=True, capture_output=True).stdout
    names = subprocess.run(["tar", "-t"], input=listing, check=True, capture_output=True).stdout.decode().split()
    return [name.removeprefix("./") for name in names]


def _field(deb: Path, name: str) -> str:
    return subprocess.run(["dpkg-deb", "-f", str(deb), name], check=True, capture_output=True, text=True).stdout.strip()


def _members(deb: Path, *, control: bool = False) -> dict[str, tarfile.TarInfo]:
    option = "--ctrl-tarfile" if control else "--fsys-tarfile"
    archive = subprocess.run(["dpkg-deb", option, str(deb)], check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:*") as value:
        return {member.name.removeprefix("./"): member for member in value.getmembers() if member.name != "."}


@needs_dpkg
def test_public_package_contains_the_application_and_no_colmap(tmp_path: Path) -> None:
    deb = _build(tmp_path)
    assert deb.name == f"reconframe_{__version__}_amd64.deb"
    names = _contents(deb)
    for required in ("usr/bin/reconframe", "usr/bin/reconframe-desktop", "usr/share/applications/reconframe.desktop",
                     "usr/share/icons/hicolor/scalable/apps/reconframe.svg", "usr/lib/reconframe/reconframe_entry.py",
                     "usr/lib/reconframe/reconframe/cli.py", "usr/lib/reconframe/reconframe/web/inspector.js",
                     "usr/lib/reconframe/reconframe/sparse_diagnostics.py", "usr/share/doc/reconframe/copyright",
                     "usr/share/doc/reconframe/LICENSE"):
        assert required in names, required
    assert not [name for name in names if "colmap/" in name or name.startswith("usr/lib/reconframe/tests")
                or name.endswith((".pyc", ".db", ".ply", ".so"))]
    assert _field(deb, "Package") == "reconframe" and _field(deb, "Version") == __version__
    depends = _field(deb, "Depends")
    for dependency in ("python3-numpy", "python3-opencv", "python3-pil", "python3-webview", "python3-gi",
                       "gir1.2-webkit2-4.1"):
        assert dependency in depends
    assert _field(deb, "Conflicts") == "reconframe-full" and _field(deb, "Replaces") == "reconframe-full"
    assert _field(deb, "Provides") == ""
    assert "COLMAP is not included" in _field(deb, "Description")


@needs_dpkg
def test_variant_with_an_added_tree_replaces_the_public_package(tmp_path: Path) -> None:
    tree = tmp_path / "colmap/bin"
    tree.mkdir(parents=True)
    (tree / "colmap").write_text("#!/bin/sh\n", encoding="utf-8")
    deb = _build(tmp_path / "out", "--package", "reconframe-full", "--conflicts", "reconframe",
                 "--add-tree", f"{tmp_path / 'colmap'}:usr/lib/reconframe/colmap", "--depends", "libgl1")
    assert "usr/lib/reconframe/colmap/bin/colmap" in _contents(deb)
    assert _field(deb, "Conflicts") == "reconframe" and _field(deb, "Replaces") == "reconframe"
    assert _field(deb, "Provides") == f"reconframe (= {__version__})" and _field(deb, "Depends").endswith("libgl1")


@needs_dpkg
def test_package_permissions_are_normalized_under_permissive_umask(tmp_path: Path) -> None:
    added = tmp_path / "added"
    added.mkdir()
    ordinary = added / "ordinary.txt"
    ordinary.write_text("ordinary\n", encoding="utf-8")
    ordinary.chmod(0o664)
    executable = added / "executable"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o775)

    deb = _build(tmp_path / "out", "--add-tree", f"{added}:usr/share/reconframe-permission-test", umask="0002")
    payload = _members(deb)
    executable_payload = {
        "usr/bin/reconframe", "usr/bin/reconframe-desktop",
        "usr/share/reconframe-permission-test/executable",
    }
    for name, member in payload.items():
        assert not member.mode & (stat.S_IWGRP | stat.S_IWOTH), (name, oct(member.mode))
        if member.isdir():
            assert member.mode == 0o755, (name, oct(member.mode))
        elif member.isfile():
            expected = 0o755 if name in executable_payload else 0o644
            assert member.mode == expected, (name, oct(member.mode))

    control = _members(deb, control=True)
    for name, member in control.items():
        assert not member.mode & (stat.S_IWGRP | stat.S_IWOTH), (name, oct(member.mode))
        if member.isdir():
            assert member.mode == 0o755, (name, oct(member.mode))
        elif member.isfile():
            expected = 0o755 if name in {"postinst", "prerm"} else 0o644
            assert member.mode == expected, (name, oct(member.mode))


def test_launcher_offers_a_packaged_colmap_without_overriding_the_caller() -> None:
    launcher = (ROOT / "packaging/debian/launcher.in").read_text(encoding="utf-8")
    assert 'if [ -z "${RECONFRAME_COLMAP:-}" ] && [ -x /usr/lib/reconframe/colmap/bin/colmap ]' in launcher
    assert "RECONFRAME_COLMAP_SOURCE=bundled" in launcher
    assert "exec /usr/bin/python3 -s /usr/lib/reconframe/reconframe_entry.py @COMMAND@" in launcher
    desktop = (ROOT / "packaging/linux/reconframe.desktop.in").read_text(encoding="utf-8")
    assert "Exec=@EXEC@" in desktop and "Icon=@ICON@" in desktop


def test_public_license_metadata_sources() -> None:
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("MIT License\n")
    assert "Copyright (c) 2026 Adam Gazdiev" in license_text
    build = BUILD.read_text(encoding="utf-8")
    assert 'install -m 644 "$ROOT_DIR/LICENSE" "$DOC/LICENSE"' in build
    assert "License: MIT" in build
    assert "does not contain COLMAP, CUDA, SiftGPU" in build
