# ReconFrame for Linux — user installation

**Supported target:** Ubuntu 26.04 LTS x86-64 with the system Python 3.14. A bundle name states the Python version it
was built for; other versions need a bundle produced with `packaging/linux/build.sh`.

The public source and public Linux bundle do **not** contain COLMAP, CUDA libraries or SiftGPU. ReconFrame-owned
source is licensed under MIT; separately installed software retains its own license. See
`docs/licensing/COLMAP_REDISTRIBUTION_LICENSING.md` for the unresolved questions that apply to separately distributing
a portable CUDA-enabled COLMAP.

## Requirements installed separately

1. **System packages:**

   ```bash
   sudo apt install python3-venv python3-gi gir1.2-gtk-3.0 gir1.2-webkit2-4.1
   ```

   Without PyGObject and WebKitGTK, the browser interface (`reconframe serve --open-browser`) still works.
2. **NVIDIA GPU and driver.** The driver is never included.
3. **COLMAP 4.x built with CUDA.** Install or build it separately using the upstream COLMAP instructions.

ReconFrame resolves COLMAP in this order:

1. the path entered in the application (Quality → COLMAP executable);
2. `./install.sh --colmap /path/to/colmap`;
3. `RECONFRAME_COLMAP`;
4. `colmap` on `PATH`.

After installing, `install.sh` runs `reconframe check-colmap`, which performs GPU feature extraction and matching on
two generated images. This checks the external COLMAP/CUDA runtime, not reconstruction accuracy or dataset-specific
RAM, VRAM and disk sufficiency. Run it again whenever the COLMAP installation or driver changes.

## Install, check and uninstall

```bash
tar -xzf reconframe-<version>-linux-x86_64-cp314.tar.gz
cd reconframe-<version>-linux-x86_64-cp314
sha256sum -c SHA256SUMS
./install.sh --colmap /path/to/colmap    # optional: --skip-colmap-check

reconframe --version
reconframe check-colmap
reconframe-desktop
reconframe serve --open-browser

~/.local/share/reconframe/uninstall.sh
```

## Where files are stored

- **Application:** `~/.local/share/reconframe`; commands under `~/.local/bin`; desktop entry and icon under
  `~/.local/share`. A COLMAP path selected at installation is stored in `~/.config/reconframe/environment`.
- **Reconstructions:** `~/ReconFrame/<photo folder>_<date>_<time>/`, or `$RECONFRAME_WORKSPACE`. They are never put
  in the installation directory and uninstalling ReconFrame does not remove them.
- **Desktop-window data:** WebKit data under `~/.local/share/reconframe-desktop` and cache under
  `~/.cache/reconframe-desktop`. `uninstall.sh --purge-webview-data` removes those two locations.

ReconFrame calls COLMAP as a separate executable. Users and distributors remain responsible for the licenses and
runtime requirements of the COLMAP build they install separately.

The bundle includes ReconFrame's `LICENSE`. It applies to ReconFrame-owned material only; Python dependencies and
the separately installed COLMAP environment retain their respective licenses.
