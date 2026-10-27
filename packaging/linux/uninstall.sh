#!/usr/bin/env bash
# Remove a user installation of ReconFrame made by install.sh.
# Reconstructions, photos and results (e.g. ~/ReconFrame) are never touched.
#   uninstall.sh [--purge-webview-data]   also removes the desktop window's WebKit data (cache, local storage)
set -euo pipefail

DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
PREFIX="$DATA_HOME/reconframe"
MANIFEST="$PREFIX/install-manifest.txt"
PURGE=0
[ "${1:-}" = "--purge-webview-data" ] && PURGE=1

[ -f "$MANIFEST" ] || { echo "No ReconFrame installation found in $PREFIX" >&2; exit 1; }
while IFS= read -r path; do
  [ -n "$path" ] && rm -f -- "$path"
done < "$MANIFEST"
CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/reconframe"
rmdir "$CONFIG_DIR" 2>/dev/null || true
rm -rf -- "$PREFIX"
if [ "$PURGE" = 1 ]; then
  # WebKit data and cache of the ReconFrame window only (the shared ~/.pywebview folder is left alone).
  rm -rf -- "$DATA_HOME/reconframe-desktop" "${XDG_CACHE_HOME:-$HOME/.cache}/reconframe-desktop"
fi
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database -q "$DATA_HOME/applications" 2>/dev/null || true
echo "ReconFrame was removed. Reconstructions and photos were not touched."
