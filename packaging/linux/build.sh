#!/usr/bin/env bash
# Build the ReconFrame Linux user-install bundle: dist/reconframe-<version>-linux-x86_64-<python tag>.tar.gz
#
# The bundle contains the ReconFrame wheel, exact runtime dependency wheels for the target Python, install.sh,
# uninstall.sh, a desktop entry template, the icon and INSTALL.md. Building needs network access (pip); installing
# from the bundle does not. With COLMAP_BUNDLE a portable CUDA COLMAP bundle (built outside this repository, internal use only)
# is included under colmap/ and the name gets a -colmap suffix. The public source build leaves COLMAP_BUNDLE unset;
# any derivative bundle needs a separate dependency and redistribution review.
#
#   packaging/linux/build.sh            # target interpreter: /usr/bin/python3
#   PYTHON=/usr/bin/python3.14 packaging/linux/build.sh
#   COLMAP_BUNDLE=dist/colmap-4.2.0-cuda12.4-linux-x86_64.tar.gz packaging/linux/build.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HERE="$ROOT/packaging/linux"
PYTHON="${PYTHON:-/usr/bin/python3}"
VERSION="$("$PYTHON" -c 'import re, sys; print(re.search(r"^version = \"([^\"]+)\"", open(sys.argv[1]).read(), re.M).group(1))' "$ROOT/pyproject.toml")"
TAG="$("$PYTHON" -c 'import sys; print(f"cp{sys.version_info[0]}{sys.version_info[1]}")')"
NAME="reconframe-$VERSION-linux-x86_64-$TAG"
COLMAP_BUNDLE="${COLMAP_BUNDLE:-}"
if [ -n "$COLMAP_BUNDLE" ]; then
  [ -f "$COLMAP_BUNDLE" ] || { echo "COLMAP_BUNDLE not found: $COLMAP_BUNDLE" >&2; exit 1; }
  NAME="$NAME-colmap"
fi
OUT="$ROOT/dist"
STAGE="$OUT/$NAME"

if [ "$(uname -m)" != "x86_64" ]; then echo "Only x86_64 is supported by this build script." >&2; exit 1; fi

rm -rf "$STAGE" "$OUT/$NAME.tar.gz"
mkdir -p "$STAGE/wheels"
BUILD_ENV="$(mktemp -d)"
trap 'rm -rf "$BUILD_ENV"' EXIT
"$PYTHON" -m venv "$BUILD_ENV/venv"
"$BUILD_ENV/venv/bin/python" -m pip install --quiet --upgrade pip
# ReconFrame itself, built from a clean copy of the source tree: tracked and non-ignored files only (no caches,
# egg-info, virtual environments or run data).
mkdir -p "$BUILD_ENV/source"
(cd "$ROOT" && git ls-files -z --cached --others --exclude-standard | tar --null -T - -cf -) | tar -x -C "$BUILD_ENV/source"
"$BUILD_ENV/venv/bin/python" -m pip wheel --quiet --no-deps --wheel-dir "$STAGE/wheels" "$BUILD_ENV/source"
# Exact runtime dependencies as wheels for the target interpreter: published binary wheels where available;
# pure-Python packages without a wheel (proxy_tools) are built into one here.
"$BUILD_ENV/venv/bin/python" -m pip wheel --quiet --prefer-binary --wheel-dir "$STAGE/wheels" -r "$HERE/requirements.txt"

install -m 0755 "$HERE/install.sh" "$HERE/uninstall.sh" "$STAGE/"
install -m 0644 "$ROOT/LICENSE" "$HERE/reconframe.desktop.in" "$HERE/reconframe.svg" "$HERE/INSTALL.md" \
  "$HERE/requirements.txt" "$STAGE/"
COLMAP_INFO=""
if [ -n "$COLMAP_BUNDLE" ]; then
  mkdir "$BUILD_ENV/colmap"
  tar -xzf "$COLMAP_BUNDLE" -C "$BUILD_ENV/colmap"
  COLMAP_DIR="$(find "$BUILD_ENV/colmap" -mindepth 1 -maxdepth 1 -type d)"
  (cd "$COLMAP_DIR" && sha256sum --quiet -c SHA256SUMS)
  mv "$COLMAP_DIR" "$STAGE/colmap"
  COLMAP_INFO="colmap_bundle=$(basename "$COLMAP_DIR")"
fi
COMMIT="$(git -C "$ROOT" rev-parse HEAD)"
[ -z "$(git -C "$ROOT" status --porcelain)" ] || COMMIT="$COMMIT-dirty"
printf 'version=%s\npython_tag=%s\nsource_commit=%s\n%s\n' "$VERSION" "$TAG" "$COMMIT" "$COLMAP_INFO" > "$STAGE/BUILD_INFO"
(cd "$STAGE" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
tar -C "$OUT" --owner=0 --group=0 --sort=name -czf "$OUT/$NAME.tar.gz" "$NAME"
echo "Built $OUT/$NAME.tar.gz"
du -h "$OUT/$NAME.tar.gz" | cut -f1
