from __future__ import annotations

import json
import os
import sys
import types
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import pytest
from PIL import Image

import reconframe.application.service as service_module
from reconframe.application import ReconFrameService
from reconframe.errors import AuditError, WorkspaceError
from reconframe.inputs.audit import run_audit
from reconframe.locations import (
    WORKSPACE_ROOT_ENV, check_run_directory, dataset_name, suggest_locations, validate_new_run_directory,
)
from reconframe.server import LocalApiServer

NOW = datetime(2026, 10, 24, 21, 30, 5)
needs_permissions = pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores directory permissions")


def _photos(folder: Path, count: int = 2) -> Path:
    folder.mkdir(parents=True)
    for index in range(count):
        Image.new("RGB", (24, 16), (10 * index, 20, 30)).save(folder / f"img {index}.jpg")
    return folder


def _no_colmap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service_module, "colmap_preflight", lambda _requested: {"available": False, "message": "not needed", "executable": None})


def test_suggestion_is_unique_predictable_and_creates_nothing(tmp_path: Path) -> None:
    photos = _photos(tmp_path / "Survey photos")
    root = tmp_path / "workspace"
    first = suggest_locations(photos, workspace_root=root, now=NOW)
    assert first["project_directory"] == str(root / "Survey-photos_2026-10-24_213005")
    assert first["audit_output"] == str(root / "Survey-photos_2026-10-24_213005" / "audit")
    assert first["run_directory"] == str(root / "Survey-photos_2026-10-24_213005" / "run")
    assert first["writable"] is True and not root.exists()          # suggestion only, nothing created
    Path(first["project_directory"]).mkdir(parents=True)              # the name is now taken
    second = suggest_locations(photos, workspace_root=root, now=NOW)
    assert second["project_directory"].endswith("_2026-10-24_213005-2")
    Path(second["project_directory"]).mkdir()
    assert suggest_locations(photos, workspace_root=root, now=NOW)["project_directory"].endswith("-3")


def test_names_with_spaces_and_special_characters(tmp_path: Path) -> None:
    assert dataset_name(Path("My Photos (2024) – Häus/")) == "My-Photos-2024-Häus"
    assert dataset_name(Path("...")) == "photos"
    assert dataset_name(Path("a" * 200)) == "a" * 60
    photos = _photos(tmp_path / "Dach & Fassade #1")
    root = tmp_path / "work space with spaces"
    value = suggest_locations(photos, workspace_root=root, now=NOW)
    assert Path(value["project_directory"]).parent == root.resolve()
    assert Path(value["project_directory"]).name == "Dach-Fassade-1_2026-10-24_213005"


def test_suggested_folders_work_end_to_end_without_colmap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    photos = _photos(tmp_path / "photos with spaces")
    value = suggest_locations(photos, workspace_root=tmp_path / "Recon Frame", now=NOW)
    run_audit(photos, Path(value["audit_output"]))
    _no_colmap(monkeypatch)
    service = ReconFrameService()
    status = service.create_run(image_directory=photos, audit_path=Path(value["audit_output"]) / "audit.json",
                                run_directory=Path(value["run_directory"]), preset_name="Fast")
    run = Path(status["run_directory"])
    assert run == Path(value["run_directory"]) and (run / "run.json").is_file()
    assert status["preset"]["name"] == "Fast" and status["pipeline"]["status"] == "idle"
    # Reopen in a new session: the stored run is used unchanged.
    reopened = ReconFrameService().open_run(run)
    assert reopened["run_directory"] == str(run) and reopened["preset"]["name"] == "Fast"
    assert reopened["audit"]["available"] is True
    # The next suggestion for the same photos never points at the used folder.
    again = suggest_locations(photos, workspace_root=tmp_path / "Recon Frame", now=NOW)
    assert again["project_directory"] != value["project_directory"]


def test_existing_data_is_never_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    photos = _photos(tmp_path / "photos")
    occupied = tmp_path / "occupied"; occupied.mkdir()
    keep = occupied / "run.json"; keep.write_text("previous run")
    with pytest.raises(WorkspaceError, match="already contains files"):
        validate_new_run_directory(occupied, photos)
    assert check_run_directory(occupied, photos)["ok"] is False
    run_audit(photos, tmp_path / "audit")
    _no_colmap(monkeypatch)
    with pytest.raises(WorkspaceError, match="already contains files"):
        ReconFrameService().create_run(image_directory=photos, audit_path=tmp_path / "audit/audit.json",
                                       run_directory=occupied, preset_name="Balanced")
    assert keep.read_text() == "previous run" and sorted(p.name for p in occupied.iterdir()) == ["run.json"]
    with pytest.raises(AuditError, match="new or empty"):
        run_audit(photos, occupied)                                   # audits refuse non-empty folders too
    file_path = tmp_path / "a-file"; file_path.write_text("x")
    with pytest.raises(WorkspaceError, match="not a directory"):
        validate_new_run_directory(file_path, photos)
    empty = tmp_path / "empty"; empty.mkdir()
    assert validate_new_run_directory(empty, photos) == empty.resolve()


def test_work_folders_are_never_placed_inside_the_photos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    photos = _photos(tmp_path / "photos")
    with pytest.raises(WorkspaceError, match="inside the photo folder"):
        suggest_locations(photos, workspace_root=photos / "ReconFrame", now=NOW)
    with pytest.raises(WorkspaceError, match="inside the photo folder"):
        validate_new_run_directory(photos / "run", photos)
    run_audit(photos, tmp_path / "audit")
    _no_colmap(monkeypatch)
    with pytest.raises(WorkspaceError, match="inside the photo folder"):
        ReconFrameService().create_run(image_directory=photos, audit_path=tmp_path / "audit/audit.json",
                                       run_directory=photos / "run", preset_name="Balanced")
    assert not (photos / "run").exists()


def test_missing_or_unreadable_photo_folder(tmp_path: Path) -> None:
    with pytest.raises(WorkspaceError, match="Photo folder not found"):
        suggest_locations(tmp_path / "missing", workspace_root=tmp_path / "w")
    not_a_folder = tmp_path / "photo.jpg"; not_a_folder.write_text("x")
    with pytest.raises(WorkspaceError, match="not a directory"):
        suggest_locations(not_a_folder, workspace_root=tmp_path / "w")


@needs_permissions
def test_permission_errors_are_reported(tmp_path: Path) -> None:
    photos = _photos(tmp_path / "photos")
    locked = tmp_path / "locked"; locked.mkdir(); locked.chmod(0o555)
    unreadable = tmp_path / "unreadable"; unreadable.mkdir(); unreadable.chmod(0o000)
    try:
        value = suggest_locations(photos, workspace_root=locked / "ReconFrame", now=NOW)
        assert value["writable"] is False and "permission denied" in value["message"]
        with pytest.raises(WorkspaceError, match="cannot be created"):
            validate_new_run_directory(locked / "run", photos)
        with pytest.raises(WorkspaceError, match="permission denied"):
            suggest_locations(unreadable, workspace_root=tmp_path / "w")
    finally:
        locked.chmod(0o755); unreadable.chmod(0o755)


def test_default_workspace_root_and_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    photos = _photos(tmp_path / "photos")
    monkeypatch.setenv(WORKSPACE_ROOT_ENV, str(tmp_path / "custom root"))
    assert suggest_locations(photos)["workspace_root"] == str((tmp_path / "custom root").resolve())
    monkeypatch.delenv(WORKSPACE_ROOT_ENV)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert suggest_locations(photos)["workspace_root"] == str((tmp_path / "home" / "ReconFrame").resolve())
    server = LocalApiServer().start()

    def post(path: str, body: dict[str, str]) -> tuple[int, dict[str, object]]:
        request = urllib.request.Request(server.url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=3) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())
    try:
        status, value = post("/api/locations/suggest", {"image_directory": str(photos)})
        assert status == 200 and value["run_directory"].endswith("/run") and value["writable"] is True
        status, value = post("/api/locations/suggest", {"image_directory": str(tmp_path / "missing")})
        assert status == 400 and "Photo folder not found" in value["error"]
        status, value = post("/api/locations/check", {"run_directory": str(photos / "run"), "image_directory": str(photos)})
        assert status == 200 and value["ok"] is False and "inside the photo folder" in value["message"]
    finally:
        server.close()


def test_suggesting_locations_keeps_the_open_audit(tmp_path: Path) -> None:
    photos = _photos(tmp_path / "photos")
    run_audit(photos, tmp_path / "audit")
    service = ReconFrameService()
    service.open_audit(tmp_path / "audit/audit.json")
    before = service.status()["audit"]
    service.suggest_locations(photos); service.check_run_directory(tmp_path / "new-run", photos)
    assert service.status()["audit"] == before and before["available"] is True


def test_explicit_run_folders_and_legacy_runs_still_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    photos = _photos(tmp_path / "photos")
    run_audit(photos, tmp_path / "audit")
    _no_colmap(monkeypatch)
    explicit = tmp_path / "chosen by user" / "run 1"                 # API unchanged: any safe folder is accepted
    ReconFrameService().create_run(image_directory=photos, audit_path=tmp_path / "audit/audit.json",
                                   run_directory=explicit, preset_name="Balanced")
    run = json.loads((explicit / "run.json").read_text())
    run.pop("preset", None); (explicit / "run.json").write_text(json.dumps(run))   # legacy: no preset metadata
    status = ReconFrameService().open_run(explicit)
    assert status["preset"]["name"] == "Custom" and status["preset"]["validation_status"] == "legacy"


def test_desktop_bridge_returns_the_native_dialog_path(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}
    fake = types.ModuleType("webview")
    fake.FOLDER_DIALOG = "folder"
    fake.windows = [types.SimpleNamespace(create_file_dialog=lambda kind: ["/home/user/My Photos"] if kind == "folder" else None)]
    fake.create_window = lambda *args, **kwargs: captured.update(kwargs) or types.SimpleNamespace(confirm_close=False)
    fake.start = lambda **kwargs: captured.update(start=kwargs)
    monkeypatch.setitem(sys.modules, "webview", fake)
    from reconframe import desktop
    monkeypatch.setattr(desktop, "desktop_backend_problem", lambda: None)
    assert desktop.main([]) == 0
    assert captured["js_api"].choose_directory() == "/home/user/My Photos"
    fake.windows[0].create_file_dialog = lambda kind: None             # dialog cancelled
    assert captured["js_api"].choose_directory() is None


def test_desktop_asks_before_closing_only_while_a_job_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time

    import reconframe.desktop as desktop
    window = types.SimpleNamespace(confirm_close=False)
    observed: dict[str, object] = {}
    release = threading.Event()
    fake = types.ModuleType("webview")
    fake.FOLDER_DIALOG = "folder"
    fake.windows = [window]
    fake.create_window = lambda *args, **kwargs: window

    def start(**kwargs: object) -> None:
        observed["localization"] = kwargs.get("localization")
        server = desktop_server["value"]
        time.sleep(0.8); observed["idle"] = window.confirm_close
        server.service.jobs.start("reconstruction", lambda: release.wait(5))
        time.sleep(0.8); observed["running"] = window.confirm_close
        release.set(); server.service.jobs.wait(5)
        time.sleep(0.8); observed["finished"] = window.confirm_close

    fake.start = start
    monkeypatch.setitem(sys.modules, "webview", fake)
    desktop_server: dict[str, object] = {}
    original = desktop.LocalApiServer

    def server_factory(*args: object, **kwargs: object):
        desktop_server["value"] = original(*args, **kwargs)
        return desktop_server["value"]

    monkeypatch.setattr(desktop, "LocalApiServer", server_factory)
    monkeypatch.setattr(desktop, "desktop_backend_problem", lambda: None)
    assert desktop.main([]) == 0
    assert observed["idle"] is False and observed["running"] is True and observed["finished"] is False
    assert "still running" in observed["localization"]["global.quitConfirmation"]


@pytest.mark.skipif(sys.platform != "linux", reason="verifies Linux process groups and /proc state")
@pytest.mark.parametrize("leader_exited", [False, True])
def test_desktop_shutdown_cancels_job_and_stops_process_group(tmp_path, monkeypatch, leader_exited) -> None:
    import signal
    import time

    from reconframe import desktop
    from reconframe.errors import JobConflictError
    from reconframe.runner import CommandRunner

    def alive(pid: int) -> bool:
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except FileNotFoundError:
            return False

    def wait_until(condition) -> None:
        deadline = time.monotonic() + 4
        while not condition():
            assert time.monotonic() < deadline
            time.sleep(0.02)

    leader_file, child_file = tmp_path / "leader.pid", tmp_path / "child.pid"
    child = ("import os, signal, time; from pathlib import Path; "
             "signal.signal(signal.SIGTERM, signal.SIG_IGN); Path('child.pid').write_text(str(os.getpid())); time.sleep(30)")
    leader = ("import os, subprocess, sys, time; from pathlib import Path; "
              "Path('leader.pid').write_text(str(os.getpid())); "
              f"subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep({0 if leader_exited else 30})")
    server = LocalApiServer()
    jobs = server.service.jobs

    def start(**_kwargs) -> None:
        jobs.start("reconstruction", lambda: CommandRunner(tmp_path).run([sys.executable, "-c", leader], "test_colmap"))
        wait_until(lambda: leader_file.is_file() and child_file.is_file() and bool(child_file.read_text()))
        if leader_exited:
            wait_until(lambda: not alive(int(leader_file.read_text())))

    fake = types.ModuleType("webview")
    fake.create_window = lambda *_args, **_kwargs: types.SimpleNamespace(confirm_close=False)
    fake.start = start
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr(desktop, "desktop_backend_problem", lambda: None)
    monkeypatch.setattr(desktop, "LocalApiServer", lambda: server)
    try:
        assert desktop.main([]) == 0
        assert jobs.snapshot()["latest_job"]["status"] == "cancelled"
        wait_until(lambda: not any(alive(int(path.read_text())) for path in (leader_file, child_file)))
        command = json.loads((tmp_path / "logs/commands.json").read_text())["commands"][0]
        assert command["finished_at"] and (tmp_path / command["log"]).is_file()
        with pytest.raises(JobConflictError, match="shutting down"):
            jobs.start("matching", lambda: None)
    finally:
        if leader_file.is_file() and (alive(int(leader_file.read_text())) or
                                      (child_file.is_file() and alive(int(child_file.read_text())))):
            os.killpg(int(leader_file.read_text()), signal.SIGKILL)


def test_cli_and_package_versions_agree(capsys: pytest.CaptureFixture[str]) -> None:
    import re
    from reconframe import __version__
    from reconframe.cli import main
    with pytest.raises(SystemExit):
        main(["--version"])
    assert capsys.readouterr().out.strip() == f"ReconFrame {__version__}"
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^version = "([^"]+)"', pyproject, re.M).group(1) == __version__


def test_folder_dialog_type_supports_pywebview_5_and_6() -> None:
    from reconframe.desktop import folder_dialog_type
    # PyWebView 6 (Ubuntu 26.04 python3-webview) deprecates FOLDER_DIALOG in favour of FileDialog.FOLDER.
    assert folder_dialog_type(types.SimpleNamespace(FileDialog=types.SimpleNamespace(FOLDER=20), FOLDER_DIALOG=99)) == 20
    assert folder_dialog_type(types.SimpleNamespace(FOLDER_DIALOG=20)) == 20


def test_desktop_version_and_missing_libraries_message(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from reconframe import __version__, desktop
    assert desktop.main(["--version"]) == 0 and capsys.readouterr().out.strip() == f"ReconFrame {__version__}"
    check = desktop.desktop_backend_problem
    # No GObject bindings and no Qt backend: an explanation instead of a PyWebView traceback.
    monkeypatch.setitem(sys.modules, "gi", None)
    monkeypatch.setattr(desktop.importlib.util, "find_spec", lambda name: None)
    message = check()
    assert message and "sudo apt install python3-gi gir1.2-gtk-3.0 gir1.2-webkit2-4.1" in message
    assert "reconframe serve --open-browser" in message
    monkeypatch.setattr(desktop.importlib.util, "find_spec", lambda name: object() if name == "qtpy" else None)
    assert check() is None                                              # a Qt backend is an accepted alternative
    monkeypatch.setitem(sys.modules, "webview", types.ModuleType("webview"))
    monkeypatch.setattr(desktop, "desktop_backend_problem", lambda: message)
    assert desktop.main([]) == 2 and "gir1.2-webkit2-4.1" in capsys.readouterr().err
