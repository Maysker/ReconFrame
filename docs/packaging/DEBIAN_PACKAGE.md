# Public Debian package

- **Package:** `reconframe_<version>_amd64.deb`
- **Target:** Ubuntu 26.04 LTS, x86-64
- **License:** ReconFrame-owned source is MIT
- **COLMAP:** externally installed; not included

The package is built from reviewed, tracked public-source files by `packaging/debian/build-deb.sh`. Release artifacts
are attached separately to GitHub Releases and are not committed to the source repository.

## Build and install

From the reviewed public Git repository:

```bash
packaging/debian/build-deb.sh
sudo apt install ./dist/reconframe_1.0.0_amd64.deb
reconframe --version
reconframe check-colmap
```

The build requires Git and `dpkg-deb`. The version comes from `pyproject.toml`; `BUILD_INFO` records the source commit
and whether relevant tracked inputs were dirty.

## Package contents

| Path | Content |
|---|---|
| `/usr/lib/reconframe/reconframe/` | ReconFrame Python modules and web assets |
| `/usr/lib/reconframe/reconframe_entry.py` | Packaged entry point |
| `/usr/bin/reconframe`, `/usr/bin/reconframe-desktop` | CLI and desktop launchers |
| `/usr/share/applications/reconframe.desktop` | Desktop menu entry |
| `/usr/share/icons/hicolor/scalable/apps/reconframe.svg` | Generic RF application icon |
| `/usr/share/doc/reconframe/` | README, changelog, MIT license, copyright and build information |

The public package must not contain COLMAP, CUDA, SiftGPU, reconstruction datasets, point clouds, databases, tests or
private integration materials.

## Runtime dependencies

APT resolves the public package's dependencies from the Ubuntu archive:

- `python3`, `python3-numpy`, `python3-opencv`, `python3-pil`;
- `python3-webview`, `python3-gi`, `gir1.2-gtk-3.0`, `gir1.2-webkit2-4.1`.

These dependencies remain under their respective licenses and are not relicensed by ReconFrame's MIT license.

## External COLMAP

ReconFrame resolves COLMAP from the path selected in the application, `RECONFRAME_COLMAP`, or `colmap` on `PATH`.
The public package description states that reconstruction requires a separately installed CUDA-enabled COLMAP and
NVIDIA GPU. The package remains useful without COLMAP for Photo Audit and opening compatible existing runs.
`reconframe check-colmap` exercises GPU feature extraction and matching on generated images; success verifies those
external runtime operations, not reconstruction accuracy or resource capacity for a user's dataset.

## License metadata

The package installs the complete root `LICENSE` as `/usr/share/doc/reconframe/LICENSE`. Its generated copyright
statement identifies:

- `Copyright (c) 2026 Adam Gazdiev` for ReconFrame-owned material;
- MIT as the ReconFrame source license;
- COLMAP, Python dependencies and all other third-party software as separately licensed;
- COLMAP, CUDA and SiftGPU as absent from the public package.

## Removal and user data

`apt remove reconframe` removes packaged files but does not remove reconstruction projects or WebKit user data.

## Required release verification

Before publishing the `.deb`:

1. build it from the final clean public commit;
2. run `tests/test_debian_package.py`;
3. inspect its file list and control metadata;
4. verify that the MIT license is installed;
5. confirm that no COLMAP/CUDA/SiftGPU binary or private material is present;
6. install, launch and remove it in the supported clean Ubuntu environment.

For v1.0.0 these checks are completed against the final release commit before the package and its SHA-256 checksum are
attached to the GitHub Release.
