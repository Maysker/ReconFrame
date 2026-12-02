# Changelog

## 1.0.1 — 2026-12-02

Maintenance release preparing the existing ReconFrame workflow for safer public use. It does not change the Fast,
Quality or Custom reconstruction algorithms or stage order.

### Fixed

- preserve photo identity and camera-group assignments across audit and dense preparation;
- reject incomplete feature databases and invalid reconstruction configuration, and improve failure diagnostics;
- recover interrupted sparse-model selection and metric-cloud promotion without accepting conflicting artifacts;
- cancel COLMAP process groups during controlled desktop shutdown to reduce orphan-process risk;
- validate a selected external COLMAP against the supported 4.x CUDA contract and distinguish verified, blocked and
  uncertain CUDA-device configurations without confusing physical NVIDIA indices with logical CUDA indices;
- clarify runtime, resource, scaling, matching, recovery, preview and Inspector limits in the public documentation.

## 1.0.0 — 2026-10-28

First version of ReconFrame: a reproducible photogrammetry workflow with stage-level diagnostics, built around
COLMAP. The public source is licensed under MIT and uses an externally installed COLMAP executable.

### Purpose

ReconFrame runs COLMAP as an observable, repeatable process. It records the inputs, parameters, commands, outputs and
measurable properties of every stage. It originated in research on building and roof geometry, whose general-purpose
photogrammetry parts were separated into this desktop application. COLMAP
performs all Structure-from-Motion and Multi-View Stereo computation.

### Included

**Photo audit:**

- recursive discovery of JPEG, PNG, TIFF, BMP and WebP images;
- decode checks, EXIF and GPS;
- exact duplicates;
- proposed camera groups;
- advisory focus and exposure diagnostics;
- thumbnails, `audit.json` and an HTML report.

Selecting a photo folder starts the mandatory audit automatically. Audit generations and source identities prevent
late responses from an obsolete photo selection from changing the current gallery or readiness state.

Source photos are never modified.

**Reconstruction pipeline:**

- **Stages:** COLMAP feature extraction, exhaustive or sequential matching, mapper, image undistortion, PatchMatch
  stereo and stereo fusion, producing `outputs/cloud.ply`.
- **Attempts and promotion:**
  - per-attempt folders, validation and atomic promotion;
  - promotion records for recovery after interruption;
  - preserved failed attempts;
  - cancellation, resume and explicit selection when several sparse models exist.
- **Run records:**
  - frozen preset and requested/resolved configuration;
  - runtime identity (COLMAP path, version, SHA-256) and environment;
  - every COLMAP command with argv, timing, exit status and log.

**Metric calibration** (`metric` stage):

- one global similarity from camera centres to photo GPS (local ENU, metres), with robust outlier rejection;
- leave-one-camera-out, bootstrap and split-half checks;
- optional externally measured control distances;
- statuses `unscaled`, `metric_estimated`, `metric_validated` and `metric_conflict`;
- a separate metric copy of the cloud; the canonical cloud is never rescaled.

**Presets** (display name / stored identifier):

- Fast / `Fast` v1 — candidate, not validated;
- Quality / `Balanced` v1 — limited internal acceptance validation; not external certification or a universal
  reconstruction guarantee;
- Custom / `Custom` v1.

`High` v2 is kept for existing runs but not offered for new ones.

Fast and Quality are immutable and inspectable read-only in Advanced mode. **Customize settings** creates a Custom
working copy from the selected resolved preset; Custom values and their origin survive ordinary profile switching,
and **Reset to defaults** restores that origin without changing the Custom identity. Runtime settings remain
independent. Pending asynchronous previews cannot seed Custom from a stale profile.

**Interface:**

- local desktop window (PyWebView/WebKitGTK) and browser interface;
- Home → Photos → Quality → Reconstruct → Result;
- Standard and Advanced display levels;
- stable workflow navigation with one visible, validation-gated primary action for each step;
- structured progress;
- error cards with the stored log;
- sparse-model review with a WebGL preview;
- a result view with a bounded-memory point-cloud preview.

**Pipeline Inspector** (Advanced, read-only):

- **v0.1** — stored stage records, attempt history, commands, resolved settings, logs (W/E/F lines), artifacts, and
  curated measurements with their source file and key.
- **v0.2** — feature and matching diagnostics from the COLMAP database:
  - keypoints per image;
  - raw versus geometrically verified pairs and two-view configurations;
  - the verified image graph with components, isolated images and bridges;
  - a connectivity matrix and a paginated pair browser.
- **v0.3** — sparse reconstruction diagnostics from the COLMAP model files:
  - reprojection error per observation and per image, for 11 camera models;
  - track lengths and triangulation angles;
  - refined versus initial camera parameters;
  - comparison of several models;
  - a structured mapper log, including the initialisation-constraint relaxations.

No overall quality score. Hypotheses are relative to the run and labelled as such.

**Linux packaging definitions:**

- a public Debian package definition without COLMAP; APT resolves runtime dependencies from Ubuntu 26.04;
- a user-install bundle definition for Ubuntu 26.04 / Python 3.14;
- `reconframe check-colmap` (GPU self-test);
- a clear message, when COLMAP is missing, that reconstruction needs an external COLMAP built with CUDA.

The public package and source distribution do not bundle COLMAP. The 1.0.0 public Debian package is built from the
tagged source, records its source commit and is validated in a clean Ubuntu environment. Any separately produced
derivative bundle requires its own dependency, license and
redistribution review.

### Verification

The automated suite covers the service, API and UI state transitions without starting an expensive reconstruction.
End-to-end reconstruction, metric, desktop and Pipeline Inspector checks were also performed during development, but
their real-site inputs, renders and detailed reports are excluded from this source candidate pending publication and
data-rights review. Those internal results describe only the tested data and hardware and are not general performance
or accuracy claims.

### Known limitations

- **Platform and presets:**
  - one verified platform; other distributions, Python versions, GPUs and drivers are untested;
  - the presets were tuned on an 8 GB GPU;
  - Fast remains `candidate_unvalidated`; its close-up quality review was not completed.
- **Metric scale:**
  - without control distances, metric scale is an internally checked GPS estimate, not a validated measurement;
  - absolute position, absolute height and local surface accuracy are never guaranteed.
- **Pipeline Inspector:** shows only what a run stored. COLMAP's log does not contain bundle-adjustment convergence or
  initial-pair rejection reasons at the verbosity used. Runs whose database or models were deleted show stored
  diagnostics only.
- **Scope:** no meshing or point-cloud editing.
- **Build artifacts:** the source repository contains no prebuilt package or bundled COLMAP artifact; release
  binaries and checksums are distributed separately through GitHub Releases.

### Dependencies

- **COLMAP 4.x with CUDA,** validated with 4.2.0 (`be5e291`) and supplied separately by the user.
- **NVIDIA GPU and driver.**
- **Python ≥ 3.11:** NumPy, OpenCV (headless), Pillow; PyWebView with system GTK/WebKitGTK for the desktop window.

### Licensing

- **ReconFrame-owned source and documentation:** MIT, Copyright (c) 2026 Adam Gazdiev.
- **Portable COLMAP build:** it includes SiftGPU (educational, research and non-profit use only), GPL-2.0-or-later
  libraries and the CUDA runtime. Its redistribution is unresolved (`docs/licensing/`), so it is not in the
  repository and must not be distributed.
