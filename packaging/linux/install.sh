#!/usr/bin/env bash
# Install ReconFrame for the current user without root. Re-run to upgrade; uninstall with uninstall.sh.
#
#   ./install.sh [--colmap /path/to/bin/colmap] [--python /usr/bin/python3] [--skip-colmap-check]
#
# Installs into ${XDG_DATA_HOME:-~/.local/share}/reconframe (Python environment and, when the bundle has one, the
# bundled CUDA COLMAP), launchers into ~/.local/bin, a desktop entry and an icon. COLMAP: the path entered in the app
# wins, then --colmap, then the bundled COLMAP, then 'colmap' on PATH. Photos, runs and results are never stored
# here: new reconstructions go to ~/ReconFrame (or $RECONFRAME_WORKSPACE).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
CONFIG_HOME="${XDG_CONFIG_HOME:-$HOME/.config}"
BIN_DIR="${RECONFRAME_BIN_DIR:-$HOME/.local/bin}"
PREFIX="$DATA_HOME/reconframe"
PYTHON="/usr/bin/python3"
COLMAP=""
CHECK_COLMAP=1

while [ $# -gt 0 ]; do
  case "$1" in
    --colmap) COLMAP="$2"; shift 2 ;;
    --python) PYTHON="$2"; shift 2 ;;
    --skip-colmap-check) CHECK_COLMAP=0; shift ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

. "$HERE/BUILD_INFO"
fail() { echo "ReconFrame install: $*" >&2; exit 1; }
note() { echo "  - $*"; }

echo "Installing ReconFrame $version"
command -v "$PYTHON" >/dev/null 2>&1 || fail "Python not found at $PYTHON (use --python)."
TAG="$("$PYTHON" -c 'import sys; print(f"cp{sys.version_info[0]}{sys.version_info[1]}")')"
[ "$TAG" = "$python_tag" ] || fail "this bundle was built for $python_tag, but $PYTHON is $TAG. Build a bundle for this Python (packaging/linux/build.sh)."
"$PYTHON" -c 'import venv, ensurepip' 2>/dev/null || fail "Python venv support is missing. On Ubuntu: sudo apt install python3-venv"

DESKTOP_OK=1
if ! "$PYTHON" -c 'import gi; gi.require_version("Gtk", "3.0"); gi.require_version("WebKit2", "4.1")' 2>/dev/null; then
  DESKTOP_OK=0
  note "Desktop libraries not found: the window needs python3-gi, gir1.2-gtk-3.0 and gir1.2-webkit2-4.1."
  note "  sudo apt install python3-gi gir1.2-gtk-3.0 gir1.2-webkit2-4.1   (the browser interface works without them)"
fi

COLMAP_CHOICE=""
COLMAP_SOURCE=""
BUNDLED="$HERE/colmap/bin/colmap"
if [ -n "$COLMAP" ]; then
  [ -x "$COLMAP" ] || fail "COLMAP executable not found or not executable: $COLMAP"
  [ "$(basename "$COLMAP")" = "colmap" ] || fail "the COLMAP executable must be named 'colmap' (got $(basename "$COLMAP"))."
  BANNER="$("$COLMAP" -h 2>&1 | head -1 || true)"
  case "$BANNER" in *COLMAP*) ;; *) fail "$COLMAP did not identify itself as COLMAP." ;; esac
  case "$BANNER" in *"with CUDA"*) ;; *) note "Warning: '$BANNER' does not report CUDA; dense reconstruction (PatchMatch) needs a CUDA build." ;; esac
  COLMAP_CHOICE="$(cd "$(dirname "$COLMAP")" && pwd)/colmap"
  COLMAP_SOURCE=installer
  note "COLMAP (--colmap): $BANNER"
  [ -x "$BUNDLED" ] && note "The bundled COLMAP is installed too but not used while --colmap is set."
elif [ -x "$BUNDLED" ]; then
  COLMAP_CHOICE="$PREFIX/colmap/bin/colmap"
  COLMAP_SOURCE=bundled
  note "COLMAP: bundled build ($(. "$HERE/colmap/BUILD_INFO" && echo "COLMAP $colmap_version, CUDA $cuda_toolkit"))"
  # The bundle carries its own libraries except the C/C++ runtime and the system OpenGL/X11 client libraries.
  MISSING="$(ldd "$BUNDLED" 2>/dev/null | awk '/not found/ {print $1}' | tr '\n' ' ')"
  if [ -n "$MISSING" ]; then
    note "Warning: the bundled COLMAP needs system libraries that are missing: $MISSING"
    note "  sudo apt install libgl1 libopengl0 libglx0 libx11-6"
  fi
  command -v nvidia-smi >/dev/null 2>&1 || note "Warning: nvidia-smi not found; the bundled COLMAP needs the NVIDIA driver (not included)."
elif command -v colmap >/dev/null 2>&1; then
  note "COLMAP found on PATH: $(command -v colmap)"
else
  note "COLMAP not found. Install a CUDA-enabled COLMAP 4.x and re-run with --colmap /path/to/colmap,"
  note "or enter its path in ReconFrame (Quality > COLMAP executable)."
fi

mkdir -p "$PREFIX" "$BIN_DIR" "$DATA_HOME/applications" "$DATA_HOME/icons/hicolor/scalable/apps" "$CONFIG_HOME/reconframe"
rm -rf "$PREFIX/venv" "$PREFIX/colmap"
if [ -x "$BUNDLED" ]; then cp -a "$HERE/colmap" "$PREFIX/colmap"; fi
# System site packages give access to the distribution's PyGObject (python3-gi), which pip cannot provide here.
"$PYTHON" -m venv --system-site-packages "$PREFIX/venv"
"$PREFIX/venv/bin/python" -m pip install --quiet --no-index --ignore-installed --find-links "$HERE/wheels" "reconframe[desktop]==$version" -r "$HERE/requirements.txt"

ENV_FILE="$CONFIG_HOME/reconframe/environment"
printf '# Written by the ReconFrame installer.\nRECONFRAME_COLMAP="%s"\nRECONFRAME_COLMAP_SOURCE="%s"\n' \
  "$COLMAP_CHOICE" "$COLMAP_SOURCE" > "$ENV_FILE"
for command in reconframe reconframe-desktop; do
  cat > "$BIN_DIR/$command" <<EOF
#!/bin/sh
# ReconFrame launcher (installed by install.sh). Passes the COLMAP chosen at install time (--colmap or the bundled
# build) to ReconFrame; a path entered in the app still takes precedence, and without a choice 'colmap' on PATH is used.
[ -f "$ENV_FILE" ] && . "$ENV_FILE"
if [ -n "\${RECONFRAME_COLMAP:-}" ]; then export RECONFRAME_COLMAP RECONFRAME_COLMAP_SOURCE; else unset RECONFRAME_COLMAP RECONFRAME_COLMAP_SOURCE; fi
exec "$PREFIX/venv/bin/$command" "\$@"
EOF
  chmod 0755 "$BIN_DIR/$command"
done
install -m 0644 "$HERE/reconframe.svg" "$DATA_HOME/icons/hicolor/scalable/apps/reconframe.svg"
sed -e "s|@EXEC@|$BIN_DIR/reconframe-desktop|" -e "s|@ICON@|$DATA_HOME/icons/hicolor/scalable/apps/reconframe.svg|" \
  "$HERE/reconframe.desktop.in" > "$DATA_HOME/applications/reconframe.desktop"
install -m 0755 "$HERE/uninstall.sh" "$PREFIX/uninstall.sh"
printf '%s\n' "$BIN_DIR/reconframe" "$BIN_DIR/reconframe-desktop" "$DATA_HOME/applications/reconframe.desktop" \
  "$DATA_HOME/icons/hicolor/scalable/apps/reconframe.svg" "$ENV_FILE" > "$PREFIX/install-manifest.txt"
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database -q "$DATA_HOME/applications" 2>/dev/null || true

echo "Installed: $("$BIN_DIR/reconframe" --version)"
if [ "$CHECK_COLMAP" = 1 ] && { [ -n "$COLMAP_CHOICE" ] || command -v colmap >/dev/null 2>&1; }; then
  # A short GPU feature extraction and matching on two generated images; it proves CUDA works, not quality.
  if CHECK="$("$BIN_DIR/reconframe" check-colmap 2>&1)"; then
    note "COLMAP CUDA check passed ($(printf '%s' "$CHECK" | sed -n 's/.*"seconds": \([0-9.]*\).*/\1/p') s on GPU 0)."
  else
    note "Warning: the COLMAP CUDA check failed; reconstructions need a working CUDA GPU:"
    printf '%s\n' "$CHECK" | sed -n 's/.*"message": "\(.*\)",*$/      \1/p;/^reconframe: error/p'
    note "  Re-check later with: $BIN_DIR/reconframe check-colmap"
  fi
fi
note "Desktop app: $BIN_DIR/reconframe-desktop (also in the applications menu as ReconFrame)"
note "Browser interface: $BIN_DIR/reconframe serve --open-browser"
[ "$DESKTOP_OK" = 1 ] || note "The desktop window will not open until the desktop libraries above are installed."
case ":$PATH:" in *":$BIN_DIR:"*) ;; *) note "$BIN_DIR is not on PATH; use the full launcher path or add it to PATH." ;; esac
note "Uninstall: $PREFIX/uninstall.sh"
