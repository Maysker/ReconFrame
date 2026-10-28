<h1>
  <img src="packaging/linux/reconframe.svg"
       alt="ReconFrame icon"
       width="64"
       align="absmiddle">
  ReconFrame
</h1>

**Reproducible Photogrammetry & Pipeline Diagnostics**

ReconFrame is a local-first Linux application for running a repeatable photogrammetry workflow and inspecting the
evidence produced by each stage. It provides a PyWebView desktop interface, a local browser interface and command-line
stage controls.

**Release:** ReconFrame 1.0.0 · [Source](https://github.com/Maysker/ReconFrame) ·
[Releases](https://github.com/Maysker/ReconFrame/releases) · [User guide](docs/USER_GUIDE.md)

![ReconFrame Pipeline Inspector showing measured feature-matching diagnostics](docs/assets/screenshots/pipeline-inspector.png)

*The read-only Pipeline Inspector presents stored measurements, their artifact sources and stage status. This authentic
GTK/WebKit capture uses a synthetic, non-location studio-object dataset created for public release documentation.*

## Relationship to COLMAP

ReconFrame does not implement Structure-from-Motion or Multi-View Stereo algorithms. An externally installed
[COLMAP](https://colmap.github.io/) executable performs feature extraction, matching, mapping, bundle adjustment,
image undistortion, PatchMatch stereo and fusion.

ReconFrame prepares inputs, runs COLMAP as a separate process, validates and preserves outputs, records commands and
provenance, and presents diagnostics. The public source tree and public Debian package do not contain COLMAP, CUDA,
SiftGPU or their libraries.

## Main capabilities

- Mandatory photo audit with decoding, EXIF/GPS, duplicate, camera-group, focus and exposure diagnostics.
- Fast, Quality and Custom reconstruction configurations with backend validation and frozen run records.
- Sparse and dense COLMAP orchestration with cancellation, recovery, resume and validated atomic promotion.
- Explicit model selection when COLMAP produces more than one sparse model.
- Read-only Pipeline Inspector for commands, logs, artifacts, database statistics and sparse-model diagnostics.
- WebGL previews for sparse models and fused point clouds.
- Optional metric calibration from photo GPS, with explicit checks, statuses and limitations.
- Local desktop, browser and command-line interfaces.

## Photo Audit and reconstruction workflow

The interface follows **Home → Photos → Quality → Reconstruct → Result**.

1. **Photos:** choosing a folder starts the mandatory Photo Audit automatically. Pending, running, completed and
   failed states are shown directly. Completed results are reused only while the photo selection is unchanged.
2. **Quality:** ReconFrame resolves the selected profile, COLMAP runtime, GPU and storage readiness before enabling
   reconstruction.
3. **Reconstruct:** progress, cancellation, failures, resumable states and sparse-model review remain visible.
4. **Result:** the validated fused PLY, run summary, diagnostics and point-cloud preview are available together.

The application header and workflow navigation stay accessible while the main content scrolls. Each step has one
validation-gated primary action. Standard and Advanced are presentation modes only; they never change reconstruction
parameters. The selected presentation mode is stored locally by the browser/WebView.

![ReconFrame Photo Audit with verified synthetic studio-object views](docs/assets/screenshots/photo-audit.png)

*Automatic Photo Audit over 36 coherent synthetic views: every image decoded, no duplicates were found, and one camera
group was proposed. The generated imagery contains no real location or private source material.*

## Reconstruction profiles

| Display name | Stored identifier | Meaning |
|---|---|---|
| Fast | `Fast` v1, `candidate_unvalidated` | Immutable performance-oriented configuration. It is not independently verified as the best choice for every scene. |
| Quality | `Balanced` v1, `verified` | Immutable configuration with limited internal acceptance validation. `VERIFIED` is not external certification, universal superiority or a guarantee of successful reconstruction. |
| Custom | `Custom` v1, `user_defined` | Editable user configuration, optionally initialized from Fast or Quality. |

Advanced mode shows the backend-resolved Fast and Quality parameters read-only. **Customize settings** copies the
currently selected preset's resolved parameters into an independent Custom working configuration. Existing Custom
edits survive ordinary profile switching. **Reset to defaults** restores the recorded Fast or Quality baseline while
keeping the profile identity Custom. Runtime settings, including the COLMAP executable path, remain separate from
profile identity.

![ReconFrame Quality setup ready to start with external CUDA-enabled COLMAP](docs/assets/screenshots/reconstruction-setup.png)

*Quality selected in Advanced mode, with immutable profile settings, genuine GPU and external COLMAP 4.2.0 readiness,
and the validation-gated Start action enabled.*

### Advanced configuration

![ReconFrame Advanced Custom configuration with editable reconstruction settings](docs/assets/screenshots/custom-configuration.png)

*Advanced Custom configuration. Editable feature extraction, matching, sparse and dense reconstruction settings,
initialized from Quality. Reset to defaults restores the original preset baseline.*

The older `High` v2 definition remains available only for opening and resuming compatible existing runs; it is not
offered for new runs. Runs created before preset metadata existed open as Custom/legacy with their stored settings.

## System requirements

| Component | Requirement |
|---|---|
| Operating system | Linux x86-64; current release validation targets Ubuntu 26.04 LTS |
| Python | 3.11 or newer for source installation |
| GPU | NVIDIA GPU and a driver compatible with the selected CUDA-enabled COLMAP build |
| COLMAP | COLMAP 4.x built with CUDA; development acceptance used COLMAP 4.2.0 |
| Desktop interface | PyWebView plus PyGObject, GTK 3 and WebKitGTK; otherwise use the browser interface |

CUDA is required by the current reconstruction profiles. ReconFrame refuses to start reconstruction when runtime
preflight cannot confirm a suitable COLMAP/CUDA environment. It does not silently change settings to fit different
hardware.

## Configure external COLMAP

Install or build COLMAP separately using the [COLMAP installation guide](https://colmap.github.io/install.html).
ReconFrame resolves the executable in this order:

1. the path entered under Quality → COLMAP executable;
2. `RECONFRAME_COLMAP`;
3. `colmap` on `PATH`.

Then verify the runtime:

```bash
reconframe check-colmap
```

The check performs GPU feature extraction and matching on generated images. It validates runtime availability, not
reconstruction quality for a particular dataset.

## Debian package installation

Download `reconframe_1.0.0_amd64.deb` from the
[ReconFrame v1.0.0 release](https://github.com/Maysker/ReconFrame/releases/tag/v1.0.0), then install it with APT:

```bash
sudo apt install ./reconframe_1.0.0_amd64.deb
reconframe check-colmap
```

APT supplies ReconFrame's Python and desktop dependencies. The package installs the CLI, desktop launcher, menu entry
and generic RF icon. It does not include COLMAP. Package construction is documented in
[docs/packaging/DEBIAN_PACKAGE.md](docs/packaging/DEBIAN_PACKAGE.md). Verify the downloaded artifact against the
SHA-256 value published with the GitHub release before installation.

## Source installation

From a local checkout or source archive:

```bash
git clone https://github.com/Maysker/ReconFrame.git
cd ReconFrame
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
# Use '.[test,desktop]' when PyWebView is wanted in the environment.
```

System GTK/WebKitGTK packages are still required for the desktop window.

## Basic usage

```bash
reconframe-desktop
reconframe serve --open-browser
```

New projects default to `~/ReconFrame/<photo-folder>_<date>_<time>/`. Set `RECONFRAME_WORKSPACE` to select another
workspace root.

The same pipeline is available stage by stage:

```bash
reconframe audit /path/to/photos --output ./audit
reconframe extract-features /path/to/photos --audit ./audit/audit.json --output ./run
reconframe match --run ./run
reconframe reconstruct-sparse --run ./run
reconframe select-model --run ./run --model 0
reconframe prepare-dense --run ./run
reconframe patchmatch --run ./run
reconframe fuse --run ./run
reconframe calibrate-metric --run ./run
```

Stage commands accept `--resume` where recovery is supported. See [docs/USER_GUIDE.md](docs/USER_GUIDE.md) for the
configuration format and stage behavior.

## Reproducibility and run artifacts

Every run freezes its preset identity, requested and resolved configuration, runtime identity and environment.
ReconFrame records every COLMAP command, working directory, timing, exit status and log. Stages write to preserved
attempt directories; results are validated before atomic promotion. Failed attempts remain available for diagnosis,
and source photos are never modified.

```text
run/
├── run.json                 run identity, preset and artifact map
├── config/                  requested/resolved configuration and runtime
├── environment.json         platform, packages and COLMAP identity
├── input/                   audit, manifest and camera-group lists
├── state/                   pipeline, stage and promotion records
├── logs/                    commands.json and attempt logs
├── colmap/                  database, sparse and dense workspaces
├── diagnostics/             stage-specific measured evidence
├── outputs/                 canonical and optional metric point clouds
└── preview/                 derived viewer caches
```

## Pipeline Inspector and diagnostics

Advanced mode provides a read-only Pipeline Inspector for stored stage records, attempts, commands, logs, artifacts,
resolved settings, matching connectivity and sparse-model diagnostics. Measurements name their source. Missing data
and relative hypotheses are distinguished from measured values; ReconFrame does not calculate an overall quality
score.

Opening the Inspector does not rerun stages or modify canonical artifacts. See
[docs/inspector/PIPELINE_INSPECTOR.md](docs/inspector/PIPELINE_INSPECTOR.md).

## Metric calibration

COLMAP output has arbitrary scale, orientation and origin. ReconFrame can estimate one global similarity from
registered camera centers to complete photo GPS records and write a separate metric point cloud. The canonical
`outputs/cloud.ply` is never rescaled.

- `unscaled`: no usable constraint.
- `metric_estimated`: the GPS estimate passed internal checks but is not independently validated.
- `metric_validated`: declared external control distances agree with the estimate; this confirms global scale only.
- `metric_conflict`: controls contradict the estimate.

No status guarantees absolute position, absolute height or local surface accuracy. Low reprojection error and a
completed pipeline are not independent evidence of real-world geometric accuracy.

## Validation scope and known limitations

Automated tests cover services, API and UI orchestration, audit lifecycle, preset resolution, run-state safety,
diagnostics and viewers without launching a reconstruction. End-to-end, desktop, metric and Inspector acceptance was
also performed during development, but its real-site data and reports are intentionally excluded from the public
source because publication rights were not established.

Important limits:

- current platform validation is limited to one Linux/NVIDIA/CUDA environment;
- Fast remains a candidate configuration;
- Quality's `VERIFIED` label records bounded internal acceptance, not third-party certification;
- the Inspector can show only evidence retained by a run;
- ReconFrame does not provide meshing or point-cloud editing;
- the public package is unsigned and no APT repository is currently provided.

## Development and testing

```bash
python -m pytest
node --check src/reconframe/web/app.js
```

Most tests require neither COLMAP nor a GPU. Package-construction tests require Git and `dpkg-deb`. Release validation
also inspects the built archive and exercises installation, GTK/WebKit startup and removal in a clean Ubuntu
environment without launching a reconstruction.

## License and third-party software

ReconFrame-owned source and documentation are available under the [MIT License](LICENSE):

`Copyright (c) 2026 Adam Gazdiev`

The MIT grant applies only to material for which the copyright holder has the necessary rights or authorization. It
does not license separately installed software or third-party dependencies.

- COLMAP is an external program under its own license.
- CUDA and NVIDIA components remain subject to NVIDIA's terms.
- SiftGPU and other components of a user's COLMAP build retain their own licenses.
- NumPy, OpenCV, Pillow, PyWebView, PyGObject, GTK and WebKitGTK retain their respective licenses.

The public source and public package do not redistribute COLMAP, CUDA or SiftGPU. The engineering assessment in
[docs/licensing/COLMAP_REDISTRIBUTION_LICENSING.md](docs/licensing/COLMAP_REDISTRIBUTION_LICENSING.md) explains why
portable third-party binary bundles are outside the public release scope; it is not legal advice.
