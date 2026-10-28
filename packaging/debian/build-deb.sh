#!/usr/bin/env bash
# Build the ReconFrame Debian package from the tracked sources of this repository.
#
#   packaging/debian/build-deb.sh [options]
#     --package NAME          package name (default: reconframe)
#     --output DIR            output directory (default: dist)
#     --add-tree SRC:DEST     copy directory SRC to DEST inside the package (repeatable), e.g. a COLMAP build to
#                             usr/lib/reconframe/colmap
#     --depends LIST          extra Depends entries, comma-separated
#     --conflicts NAME        package that provides the same files (declared as Conflicts, Replaces and Provides)
#     --summary TEXT          one-line package description
#     --description-file F    extended description (plain text, one paragraph per line)
#     --doc FILE              extra file for /usr/share/doc/<package> (repeatable)
#
# Python dependencies come from the distribution (python3-numpy, python3-opencv, python3-pil, python3-webview,
# python3-gi), so APT resolves everything. The version is taken from pyproject.toml.
set -euo pipefail
umask 022

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
PACKAGE="reconframe"
OUTPUT="$ROOT_DIR/dist"
SUMMARY="Reproducible photogrammetry workflow with stage-level diagnostics, built around COLMAP"
DESCRIPTION_FILE=""
CONFLICTS="reconframe-full"
EXTRA_DEPENDS=""
TREES=()
DOCS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --package) PACKAGE="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --add-tree) TREES+=("$2"); shift 2 ;;
    --depends) EXTRA_DEPENDS="$2"; shift 2 ;;
    --conflicts) CONFLICTS="$2"; shift 2 ;;
    --summary) SUMMARY="$2"; shift 2 ;;
    --description-file) DESCRIPTION_FILE="$2"; shift 2 ;;
    --doc) DOCS+=("$2"); shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

command -v dpkg-deb >/dev/null || { echo "dpkg-deb is required" >&2; exit 1; }
VERSION="$(sed -n 's/^version = "\([^"]*\)"/\1/p' "$ROOT_DIR/pyproject.toml" | head -1)"
[ -n "$VERSION" ] || { echo "No version in pyproject.toml" >&2; exit 1; }
ARCH="amd64"
COMMIT="$(git -C "$ROOT_DIR" rev-parse HEAD)"
DIRTY=""
if [ -n "$(git -C "$ROOT_DIR" status --porcelain --untracked-files=no -- src packaging/debian pyproject.toml)" ]; then
  DIRTY="-dirty"
fi

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
PKG="$STAGE/${PACKAGE}_${VERSION}_${ARCH}"
LIB="$PKG/usr/lib/reconframe"
DOC="$PKG/usr/share/doc/$PACKAGE"
mkdir -p "$PKG/DEBIAN" "$LIB" "$PKG/usr/bin" "$PKG/usr/share/applications" \
  "$PKG/usr/share/icons/hicolor/scalable/apps" "$DOC"

# Application: tracked files of the reconframe package only (no tests, caches or run data).
(cd "$ROOT_DIR/src" && git ls-files -z reconframe | xargs -0 cp --parents -t "$LIB")
install -m 644 "$ROOT_DIR/packaging/debian/reconframe_entry.py" "$LIB/reconframe_entry.py"
for command in reconframe reconframe-desktop; do
  mode="cli"; [ "$command" = "reconframe-desktop" ] && mode="desktop"
  sed "s/@COMMAND@/$mode/" "$ROOT_DIR/packaging/debian/launcher.in" > "$PKG/usr/bin/$command"
  chmod 755 "$PKG/usr/bin/$command"
done
sed -e 's/@EXEC@/reconframe-desktop/' -e 's/@ICON@/reconframe/' "$ROOT_DIR/packaging/linux/reconframe.desktop.in" \
  > "$PKG/usr/share/applications/reconframe.desktop"
install -m 644 "$ROOT_DIR/packaging/linux/reconframe.svg" "$PKG/usr/share/icons/hicolor/scalable/apps/reconframe.svg"

for tree in "${TREES[@]}"; do
  source_dir="${tree%%:*}"; destination="${tree#*:}"
  [ -d "$source_dir" ] || { echo "Not a directory: $source_dir" >&2; exit 1; }
  mkdir -p "$PKG/$destination"
  cp -a "$source_dir/." "$PKG/$destination/"
done

install -m 644 "$ROOT_DIR/README.md" "$DOC/README.md"
install -m 644 "$ROOT_DIR/CHANGELOG.md" "$DOC/CHANGELOG.md"
install -m 644 "$ROOT_DIR/LICENSE" "$DOC/LICENSE"
for file in "${DOCS[@]}"; do install -m 644 "$file" "$DOC/$(basename "$file")"; done
cat > "$DOC/copyright" <<COPYRIGHT
Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: ReconFrame

Files: *
Copyright: 2026 Adam Gazdiev
License: MIT
 The complete MIT license text is installed at
 /usr/share/doc/${PACKAGE}/LICENSE.

Comment:
 This public package does not contain COLMAP, CUDA, SiftGPU or their libraries.
 ReconFrame runs an externally installed COLMAP executable. COLMAP, the Python
 runtime dependencies and other third-party software remain under their
 respective licenses; the ReconFrame MIT license does not apply to them.
COPYRIGHT
printf 'package=%s\nversion=%s\nsource_commit=%s%s\nbuilt=%s\n' "$PACKAGE" "$VERSION" "$COMMIT" "$DIRTY" \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$DOC/BUILD_INFO"

cat > "$PKG/DEBIAN/postinst" <<'POSTINST'
#!/bin/sh
set -e
if [ "$1" = "configure" ]; then
  python3 -m compileall -q -x '/colmap/' /usr/lib/reconframe >/dev/null 2>&1 || true
fi
POSTINST
cat > "$PKG/DEBIAN/prerm" <<'PRERM'
#!/bin/sh
set -e
find /usr/lib/reconframe -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
PRERM
chmod 755 "$PKG/DEBIAN/postinst" "$PKG/DEBIAN/prerm"

DEPENDS="python3 (>= 3.11), python3-numpy, python3-opencv, python3-pil, python3-webview, python3-gi, gir1.2-gtk-3.0, gir1.2-webkit2-4.1"
[ -n "$EXTRA_DEPENDS" ] && DEPENDS="$DEPENDS, $EXTRA_DEPENDS"
SIZE="$(du -sk --exclude=DEBIAN "$PKG" | cut -f1)"
{
  echo "Package: $PACKAGE"
  echo "Version: $VERSION"
  echo "Section: graphics"
  echo "Priority: optional"
  echo "Architecture: $ARCH"
  echo "Maintainer: Adam Gazdiev"
  echo "Installed-Size: $SIZE"
  echo "Depends: $DEPENDS"
  if [ -n "$CONFLICTS" ]; then
    echo "Conflicts: $CONFLICTS"
    echo "Replaces: $CONFLICTS"
    [ "$PACKAGE" != "reconframe" ] && echo "Provides: reconframe (= $VERSION)"
  fi
  echo "Description: $SUMMARY"
  if [ -n "$DESCRIPTION_FILE" ]; then
    sed -e 's/^$/./' -e 's/^/ /' "$DESCRIPTION_FILE"
  else
    echo " ReconFrame takes a folder of photographs through photo audit, COLMAP feature"
    echo " extraction, matching, sparse and dense reconstruction to a standard PLY point"
    echo " cloud, and records what each stage was given, how it ran and what it produced."
    echo " ."
    echo " Reconstruction requires an external COLMAP 4.x built with CUDA and an NVIDIA"
    echo " GPU; COLMAP is not included in this package."
  fi
} > "$PKG/DEBIAN/control"

# Normalize the complete temporary package tree after every payload source has been staged. This makes archive modes
# independent of the checkout, added-tree and caller umask. find does not follow symlinks unless explicitly asked.
find "$PKG" -type d -exec chmod 755 {} +
find "$PKG" -type f -exec sh -c '
  for file do
    if [ -x "$file" ]; then chmod 755 -- "$file"; else chmod 644 -- "$file"; fi
  done
' sh {} +
mkdir -p "$OUTPUT"
DEB="$OUTPUT/${PACKAGE}_${VERSION}_${ARCH}.deb"
dpkg-deb --build --root-owner-group -Zxz "$PKG" "$DEB" >/dev/null
echo "Built $DEB ($(du -h "$DEB" | cut -f1), source ${COMMIT:0:12}${DIRTY})"
