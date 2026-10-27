from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from reconframe.cli import main as cli_main
from reconframe.colmap import ColmapInstallation, cuda_self_test, discover_colmap
from reconframe.errors import ColmapError

FAKE_COLMAP = """#!{python}
import sqlite3, sys
command = sys.argv[1] if len(sys.argv) > 1 else "-h"
if command in ("-h", "help"):
    print("COLMAP 4.2.0 ({banner})"); sys.exit(0)
database = sys.argv[sys.argv.index("--database_path") + 1]
if "{fail}" == command:
    print("E20261025 feature_extraction.cc:419] Check failed: num_cuda_devices > 0 (0 vs. 0)", file=sys.stderr)
    sys.exit(134)
connection = sqlite3.connect(database)
if command == "feature_extractor":
    connection.execute("CREATE TABLE keypoints (image_id INTEGER, rows INTEGER)")
    connection.executemany("INSERT INTO keypoints VALUES (?, ?)", [(1, {keypoints}), (2, {keypoints})])
else:
    connection.execute("CREATE TABLE matches (pair_id INTEGER, rows INTEGER)")
    connection.execute("INSERT INTO matches VALUES (1, 900)")
connection.commit()
"""


def _fake(directory: Path, *, banner: str = "Commit test with CUDA", fail: str = "", keypoints: int = 1000) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    executable = directory / "colmap"
    executable.write_text(FAKE_COLMAP.format(python=sys.executable, banner=banner, fail=fail, keypoints=keypoints))
    executable.chmod(0o755)
    return executable


@pytest.fixture(autouse=True)
def _no_installer_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RECONFRAME_COLMAP", raising=False)
    monkeypatch.delenv("RECONFRAME_COLMAP_SOURCE", raising=False)


def test_discovery_order_configured_then_installer_choice_then_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    configured, bundled, on_path = (_fake(tmp_path / name) for name in ("configured", "bundled", "path"))
    monkeypatch.setattr("reconframe.colmap.shutil.which", lambda _name: str(on_path))
    assert discover_colmap().source == "PATH"
    monkeypatch.setenv("RECONFRAME_COLMAP", str(bundled))
    monkeypatch.setenv("RECONFRAME_COLMAP_SOURCE", "bundled")
    found = discover_colmap()
    assert (found.executable, found.source) == (str(bundled.resolve()), "bundled")
    found = discover_colmap(str(configured))
    assert (found.executable, found.source) == (str(configured.resolve()), "configured")
    monkeypatch.setenv("RECONFRAME_COLMAP_SOURCE", "anything-else")
    assert discover_colmap().source == "environment"


def test_missing_installer_choice_is_an_error_not_a_silent_path_lookup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("reconframe.colmap.shutil.which", lambda _name: str(_fake(tmp_path / "path")))
    monkeypatch.setenv("RECONFRAME_COLMAP", str(tmp_path / "removed" / "colmap"))
    monkeypatch.setenv("RECONFRAME_COLMAP_SOURCE", "bundled")
    with pytest.raises(ColmapError, match=r"RECONFRAME_COLMAP \(bundled\) COLMAP executable does not exist"):
        discover_colmap()


def test_cuda_self_test_passes_only_with_gpu_output(tmp_path: Path) -> None:
    result = cuda_self_test(discover_colmap(str(_fake(tmp_path / "ok"))))
    assert result["ok"] and result["keypoints"] == [1000, 1000] and result["matches"] == 900
    assert [step["command"] for step in result["steps"]] == ["feature_extractor", "exhaustive_matcher"]
    empty = cuda_self_test(discover_colmap(str(_fake(tmp_path / "empty", keypoints=0))))
    assert not empty["ok"] and "no usable GPU output" in empty["message"]


def test_cuda_self_test_reports_the_cuda_failure(tmp_path: Path) -> None:
    result = cuda_self_test(discover_colmap(str(_fake(tmp_path / "nogpu", fail="feature_extractor"))))
    assert not result["ok"]
    assert "feature_extractor failed with CUDA (exit 134)" in result["message"]
    assert "num_cuda_devices > 0" in result["message"]


def test_cuda_self_test_refuses_a_build_without_cuda_without_running_it() -> None:
    installation = ColmapInstallation("/missing/colmap", "4.2.0", "COLMAP 4.2.0 (Commit x without CUDA)", "h", "PATH")
    result = cuda_self_test(installation)
    assert not result["ok"] and result["steps"] == [] and "does not report CUDA" in result["message"]


def test_check_colmap_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["check-colmap", "--colmap", str(_fake(tmp_path / "ok"))]) == 0
    assert json.loads(capsys.readouterr().out)["source"] == "configured"
    assert cli_main(["check-colmap", "--colmap", str(_fake(tmp_path / "bad", fail="exhaustive_matcher"))]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False
    assert cli_main(["check-colmap", "--colmap", str(tmp_path / "none" / "colmap")]) == 2
