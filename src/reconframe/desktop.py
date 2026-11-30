from __future__ import annotations

import importlib.util
import sys
import threading

from . import __version__
from .server import LocalApiServer

MISSING_DESKTOP_LIBRARIES = (
    "The ReconFrame desktop window needs GTK 3 and WebKitGTK with the Python GObject bindings ({detail}).\n"
    "On Ubuntu: sudo apt install python3-gi gir1.2-gtk-3.0 gir1.2-webkit2-4.1\n"
    "The browser interface works without them: reconframe serve --open-browser"
)


def desktop_backend_problem() -> str | None:
    """Explain why PyWebView cannot open a window, before it fails with a traceback; None when it can.

    Mirrors PyWebView's GTK selection (Gtk 3.0 with WebKit2 4.1/Soup 3.0, else 4.0/Soup 2.4). A Qt backend
    (qtpy) is accepted as an alternative without further checks.
    """
    try:
        import gi  # type: ignore[import-not-found]
        gi.require_version("Gtk", "3.0")
        try:
            gi.require_version("WebKit2", "4.1"); gi.require_version("Soup", "3.0")
        except ValueError:
            gi.require_version("WebKit2", "4.0"); gi.require_version("Soup", "2.4")
        return None
    except (ImportError, ValueError) as error:
        if importlib.util.find_spec("qtpy") is not None:
            return None
        return MISSING_DESKTOP_LIBRARIES.format(detail=error)


def folder_dialog_type(webview: object) -> object:
    """The folder-dialog constant of the installed PyWebView: FileDialog.FOLDER (6.x), else FOLDER_DIALOG (5.x)."""
    file_dialog = getattr(webview, "FileDialog", None)
    return file_dialog.FOLDER if file_dialog is not None else getattr(webview, "FOLDER_DIALOG")


CLOSE_WHILE_RUNNING = (
    "A ReconFrame task is still running. Closing the window stops it: completed stages are kept, and the "
    "interrupted stage starts again from its beginning when you resume the reconstruction. Close ReconFrame anyway?"
)


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if "--version" in arguments:
        print(f"ReconFrame {__version__}")
        return 0
    try:
        import webview  # type: ignore[import-not-found]
    except ImportError:
        print("PyWebView is not installed. Install ReconFrame with the 'desktop' extra or use 'reconframe serve'.")
        return 2
    problem = desktop_backend_problem()
    if problem:
        print(problem, file=sys.stderr)
        return 2

    class DesktopBridge:
        def choose_directory(self) -> str | None:
            selected = webview.windows[0].create_file_dialog(folder_dialog_type(webview))
            return str(selected[0]) if selected else None

    server = LocalApiServer().start()
    stop = threading.Event()
    try:
        window = webview.create_window(
            "ReconFrame", server.url, width=1180, height=780,
            min_size=(860, 600), js_api=DesktopBridge(),
        )

        def guard_close() -> None:
            # PyWebView shows its own native confirmation while confirm_close is set.
            while not stop.wait(0.5):
                window.confirm_close = server.service.jobs.snapshot()["active_job"] is not None

        threading.Thread(target=guard_close, name="reconframe-close-guard", daemon=True).start()
        webview.start(localization={"global.quitConfirmation": CLOSE_WHILE_RUNNING})
    finally:
        stop.set()
        try:
            if not server.service.jobs.shutdown(timeout=12):
                print("ReconFrame stopped waiting for the interrupted job to finish.", file=sys.stderr)
        finally:
            server.close()
    return 0
