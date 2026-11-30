# ReconFrame user guide

Stage-by-stage behaviour of ReconFrame 1.0, its configuration and its outputs. The overview, requirements and
installation are in the [README](../README.md). COLMAP performs every reconstruction step; ReconFrame prepares its
inputs, runs it, validates and preserves its outputs and records diagnostics.

## Photo audit

```bash
reconframe audit /absolute/path/to/images --output ./audit
```

The output directory must be new or empty. ReconFrame never rewrites, moves, or
deletes source images.

```text
audit/
├── audit.json
├── images.csv
├── report.html
└── thumbnails/
```

Supported inputs are JPEG, PNG, TIFF, BMP, and WebP files decodable by Pillow. There is no hardcoded 66-photo or
cumulative-megapixel cap, but capacity for large datasets has not been established. Audit focus and exposure metrics
are advisory. A new full run is stricter: every discovered image must decode, every expected database image must have
at least one keypoint and descriptor after feature extraction, and at least two usable photographs are required.

The application carries validated runs from audit through sparse and dense
reconstruction to a standard fused PLY point cloud.

## Extract COLMAP features

ReconFrame can create a reproducible reconstruction run through feature
extraction. COLMAP is taken from `colmap.executable` in the JSON configuration,
otherwise from the `RECONFRAME_COLMAP` environment variable, otherwise from
`PATH`. A configuration that omits a section uses the defaults shown below,
which are the settings of the Quality (`Balanced`) preset; fusion then follows
the PatchMatch consistency mode.

```bash
reconframe extract-features /absolute/path/to/images \
  --audit ./audit/audit.json \
  --output ./run \
  --config ./reconstruction.json
```

Minimal configuration (all fields shown are optional except the schema version):

```json
{
  "schema_version": 1,
  "colmap": {"executable": "/path/to/colmap"},
  "camera": {"model": "SIMPLE_RADIAL", "grouping": "audit_proposals"},
  "feature_extraction": {
    "method": "SIFT",
    "use_gpu": true,
    "gpu_index": "0",
    "max_image_size": 3200,
    "max_num_features": 8192
  },
  "matching": {
    "strategy": "exhaustive",
    "use_gpu": true,
    "gpu_index": "0",
    "guided_matching": false,
    "max_ratio": 0.8,
    "max_distance": 0.7,
    "cross_check": true,
    "sequential_overlap": 10,
    "sequential_quadratic_overlap": true
  },
  "mapper": {
    "multiple_models": true,
    "max_num_models": 20,
    "min_model_size": 3,
    "refine_focal_length": true,
    "refine_principal_point": false,
    "refine_extra_parameters": true,
    "num_threads": -1,
    "random_seed": 0
  },
  "dense": {
    "max_image_size": 3200,
    "output_type": "COLMAP",
    "copy_policy": "COPY",
    "num_threads": -1
  },
  "patch_match": {
    "consistency_mode": "geometric",
    "gpu_index": "0",
    "max_image_size": 3200,
    "cache_size_gib": 8.0
  },
  "fusion": {
    "input_type": null,
    "min_num_pixels": 5,
    "max_reprojection_error": 2.0,
    "max_depth_error": 0.01,
    "max_normal_error": 10.0
  }
}
```

Each proposed audit group is assigned a distinct COLMAP camera.

The built-in Fast profile caps the longest working image side at 2400 pixels and extracts at most 4096 SIFT features.
Quality (`Balanced`) uses 3200 pixels and 8192 features. Fast is an unvalidated candidate; Quality has bounded internal
acceptance validation, not a universal success or accuracy guarantee. A Custom profile is a user-defined configuration
whose supported fields are validated by the backend, optionally initialized from either preset.

## Match extracted features

Choose `matching.strategy` explicitly as `exhaustive` or `sequential` in the
configuration used to create the run, then match its validated feature database:

```bash
reconframe match --run ./run
```

Exhaustive is the default for configurations that omit the matching section. Its possible pair count grows
quadratically as `n × (n - 1) / 2`. ReconFrame does not automatically change strategies or apply a photo-count
threshold. Sequential matching uses COLMAP database image order derived from ReconFrame's deterministic filename
ordering, an explicit overlap, optional quadratic overlap, and no loop-detection vocabulary tree. Rename/order inputs
appropriately when sequence adjacency is meaningful; EXIF capture time does not select the order.

Matching runs against a per-attempt database snapshot. The canonical database
is replaced atomically only after raw matches and geometrically verified pairs
validate. A failed attempt keeps its database and logs while leaving the
canonical feature database unchanged. Use `--resume` to retry a failed attempt;
a completed stage is skipped only when its database and diagnostics still
validate.

Matching diagnostics are written to `diagnostics/matching.json`.

## Sparse reconstruction

Run COLMAP mapper after matching completes:

```bash
reconframe reconstruct-sparse --run ./run
```

Mapper writes to a preserved `colmap/sparse-attempt-NN` directory. ReconFrame
parses and validates every binary or text model, copies the complete attempt to
a promotion directory, and atomically renames that directory to
`colmap/sparse`. A promotion record allows safe finalization after interruption;
an existing canonical sparse directory is never overwritten by a retry.

If mapper produces one valid model, it is selected automatically. Multiple
models leave the run in `sparse_review_required` until one is explicitly
selected:

```bash
reconframe select-model --run ./run --model 0
```

`diagnostics/sparse.json` reports registration, cameras, points, tracks, and
reprojection error for every model. `diagnostics/camera_poses.json` contains
all registered poses and intrinsics. COLMAP poses use the world-to-camera
convention `x_camera = R(qvec) * x_world + tvec`; camera centers are
`-R^T * tvec`. Sparse reconstruction preserves COLMAP's original binary model.
Mapping can succeed while registering only a subset of the usable photographs; registration coverage and
unregistered images must therefore be reviewed rather than treating stage completion as complete scene coverage.

## Prepare a dense workspace

After a sparse model has been resolved, create a validated COLMAP dense
workspace through image undistortion:

```bash
reconframe prepare-dense --run ./run
```

The command writes to `colmap/dense-attempt-NN`, validates the undistorted
images, embedded sparse model, cameras, image names, dimensions, and stereo
configuration, then promotes a revalidated copy atomically to `colmap/dense`.
Failed attempts remain available. A promotion record supports recovery if the
process is interrupted after the directory rename but before stage metadata is
finalized.

`diagnostics/dense_workspace.json` records the selected sparse model, image and
camera counts, original and undistorted dimensions, configuration, and workspace
size. Resume refuses a workspace prepared from a different sparse selection.

## PatchMatch stereo

Run GPU PatchMatch after dense preparation:

```bash
reconframe patchmatch --run ./run
```

ReconFrame verifies the CUDA-enabled COLMAP build and requested logical CUDA device when the visible-device evidence
is reliable, records available GPU/driver/VRAM information, and checks a conservative disk lower bound
before copying the immutable prepared workspace to `patchmatch-attempt-NN`.
COLMAP writes depth and normal maps only inside that attempt. After complete
validation the attempt directory is atomically renamed—without a second map
copy—to `colmap/dense-stereo`. A promotion record supports interrupted
finalization, while failed attempts remain in place.

Map validation reads COLMAP's lightweight `width&height&channels&` header and
checks the exact float32 payload size without loading maps into RAM. Diagnostics
are written to `diagnostics/patchmatch.json`.

## Stereo fusion and point-cloud output

Create the final standard PLY after PatchMatch:

```bash
reconframe fuse --run ./run
```

When `fusion.input_type` is null, ReconFrame resolves and freezes the completed
PatchMatch consistency mode. Geometric and photometric input can also be chosen
explicitly. Fusion reads `colmap/dense-stereo` in place and writes only to a
small `fusion-attempt-NN` directory. After streaming validation, the PLY is
atomically renamed to `outputs/cloud.ply` without copying the stereo workspace
or making a second PLY copy. COLMAP's temporary `.vis` sidecar is retained with
failed attempts for diagnosis and removed after successful PLY promotion.

`diagnostics/dense.json` records point count, format, properties, bounds,
checksum, file size, settings, dependency identity, command, and runtime.

Meshing remains intentionally unimplemented.

## Metric calibration

COLMAP output has an arbitrary scale, orientation and origin: `outputs/cloud.ply`
is **not metric**, whatever preset produced it, and it is never rewritten. After
fusion the pipeline runs a `metric` stage (also available as
`reconframe calibrate-metric --run ./run [--control-distances controls.json]`).
It is identical for every preset because it uses only the selected sparse
model's camera centres and the photo EXIF GPS.

The stage estimates one global similarity `x_enu = s * R * x_colmap + t` from
camera centres to the photo GPS positions converted to a local WGS84
East-North-Up frame in metres (exact, no map-projection scale factor), with
robust outlier rejection. When the estimate is well constrained it writes a
separate `outputs/cloud_metric_enu.ply` (float64 coordinates, rotated normals,
colours preserved) derived from the canonical cloud; a metric marker in the PLY
header prevents applying the transform twice. Everything is recorded in
`diagnostics/metric_calibration.json`: transform, ENU origin, residuals,
leave-one-camera-out errors, bootstrap scale interval, split-half scale check,
input checksums and an explicit statement of guarantees.

Statuses:

- `unscaled` - no usable constraint (no audit/GPS, fewer than 5 cameras with complete GPS,
  extent < 10 m, collinear flight, > 30 % GPS outliers, scale 95 % half-width
  > 1 %, or spatially disjoint camera halves disagreeing by > 2 %). No metric
  cloud is written.
- `metric_estimated` - GPS similarity passed the internal checks. It is **not**
  independently validated; bootstrap intervals describe precision, not accuracy.
- `metric_validated` - additionally, externally measured control distances
  agree with the GPS scale within max(2 cm, 1 %, 3 sigma). Controls are
  distances between points picked in the unscaled `outputs/cloud.ply`, and every
  distance must declare its `source`:
  `{"schema_version": 1, "frame": "reconstruction", "distances": [{"id": "...", "source": "steel tape, 2026-05-02", "a": [x, y, z], "b": [x, y, z], "length_m": 9.51, "sigma_m": 0.01}]}`.
  ReconFrame checks the numerical agreement and records the declared source; it
  cannot verify that the source is accurate or independent. Lengths taken from
  this reconstruction, its metric copy or the photo GPS are not valid controls.
  This status confirms the global scale only, not local geometric accuracy.
- `metric_conflict` - controls contradict the GPS estimate; do not measure.

Only registered images with a complete GPS record (latitude, longitude and
altitude) enter the fit; a missing altitude is never replaced by a number.
Partial coverage is reported as a warning, and too few complete records give
`unscaled`. The canonical cloud is revalidated against the fusion diagnostics on
every run (stand-alone calls included). A deleted metric copy is regenerated and
must reproduce its recorded checksum; a modified metric copy is never
overwritten - move it away to regenerate.

Not guaranteed by any status: absolute position (consumer GPS, metres), absolute
height (EXIF altitude datum is unknown and is often relative), and local surface
quality. The scale is never derived by shape-fitting to another point cloud, and
it is never "validated" with correspondences produced by the same fit.


## Interface

```bash
reconframe serve --port 8765 --open-browser     # browser interface, bound to 127.0.0.1 only
reconframe-desktop                              # the same interface in a PyWebView window
```

**Workflow:** Home → Photos → Quality → Reconstruct → Result.

- **Photos.** Selecting a folder starts the mandatory photo audit automatically. The interface shows pending,
  running, completed and failed states and presents the summary, warnings, duplicate groups, camera-group evidence,
  advisory focus/exposure diagnostics and a thumbnail gallery with per-image metadata. Unchanged completed results
  are reused; changing the photo selection invalidates them. Original full-resolution images are not served to the
  gallery.
- **Quality.** Previews detected cameras, GPU and COLMAP, storage, and resolves a preset before a run is created:
  - **Fast** (`Fast` v1, candidate, not validated);
  - **Quality** (`Balanced` v1, limited internal acceptance validation; not external certification or a guarantee for
    every dataset);
  - **Custom** (Advanced only), which exposes the supported settings per stage.

  Fast and Quality are immutable. Advanced mode shows their effective resolved parameters read-only. **Customize
  settings** switches to Custom and initializes a working copy only after the selected preset's current preview has
  resolved. Existing Custom edits survive ordinary profile switching. **Reset to defaults** restores all supported
  editable parameters from the Custom configuration's recorded Fast or Quality origin while retaining the Custom
  identity. The High v2 definition is kept but not offered for new runs; existing High runs keep their frozen preset
  and configuration. The COLMAP executable is a runtime setting: entering a path does not turn a preset into Custom
  and Reset does not change it.

  Runtime status distinguishes a discovered COLMAP executable, reported CUDA build support, detected NVIDIA hardware
  and verification of the requested logical CUDA index. Missing COLMAP, a CUDA-disabled build, a known non-4.x major
  version, no visible NVIDIA GPU, or a reliably out-of-range requested device blocks a new full run. Missing or
  unreliable `nvidia-smi`, and CUDA masking or reordering that cannot be mapped safely, produce an uncertainty warning
  instead of a false rejection. A normal single visible NVIDIA GPU at logical index `0` is supported. These checks do
  not prove reconstruction accuracy or dataset-specific RAM, VRAM or disk sufficiency; PatchMatch repeats its own
  stage-specific checks. The new-run gate does not prevent opening existing frozen runs; resume keeps their stored
  settings and applies the compatibility checks appropriate to an existing run.
- **Reconstruct.**
  - Starts the complete feature-to-metric pipeline as one background job, with structured stage progress.
  - Can cancel an active COLMAP process without promoting partial output.
  - Failed, cancelled and interrupted runs resume without changing their settings; completed stages revalidate
    through their resume paths.
  - Several sparse models pause the pipeline for explicit selection (see below).
  - Individual stage actions are under Advanced stage recovery.
- **Result.** Summary and point-cloud viewer (see below).

**Storage.**

- New reconstructions are stored outside the photo folder, by default in
  `~/ReconFrame/<photo folder name>_<date>_<time>/` with `audit/` and `run/` subfolders. Override the root with the
  `RECONFRAME_WORKSPACE` environment variable.
- A new folder name is chosen for every reconstruction, and the audit and run stages refuse folders that already
  contain files.
- The setup estimate is approximate raw depth/normal-map payload, not total workspace usage. Undistorted dimensions
  and registration coverage can differ, while input copies, databases, sparse and dense products, previews, logs,
  retained attempts and other outputs are additional. Current free disk and VRAM readings are snapshots only.
- The desktop app opens native folder dialogs. In a web browser, folder paths are pasted, because browsers do not
  reveal local paths.

**Run records.** Every new run freezes its preset name and version and its complete requested and resolved
configuration. Runs without preset metadata are displayed as Custom / legacy and keep their stored configuration.
Resume refuses changed source identities, configuration or incompatible dependencies rather than adopting them.
Stage outputs and recovery candidates are revalidated; conflicting pre-existing artifacts are preserved and reported,
not silently accepted or overwritten. Use only one active writer for a run. The application prevents a second job in
the same process, but separate ReconFrame processes must not write to the same run concurrently.

**Navigation and display levels.** The application header and workflow navigation remain stable while `main` scrolls.
The navigation contains one validation-gated primary action for the current step, so long audit reports, galleries
and settings do not hide it. Standard shows the workflow; Advanced adds technical detail, Custom settings, stage
recovery, the activity log and the Pipeline Inspector. The level never changes reconstruction settings.
The selected level is stored locally by the browser/WebView for the next launch.

**Pipeline Inspector.** A read-only view (Advanced) of everything a run stored for each stage, with the source of
every value: stage records, commands, settings, logs, artifacts, feature and matching statistics from the COLMAP
database, and sparse-model diagnostics. See `docs/inspector/PIPELINE_INSPECTOR.md`.

The local API also serves structured audit results and thumbnails, preset listing, setup preview and Custom
validation, sparse-model review, the Inspector endpoints and a read-only benchmark summary for completed runs.

## Sparse reconstruction review

Runs with one valid sparse model continue automatically. When mapper produces
multiple valid components, reconstruction pauses (it has not failed) and opens
Sparse Reconstruction Review. Candidate cards report registration coverage,
unregistered images, sparse points, observations, track length, reprojection
error, camera count, and camera models. Inspecting a card changes only the
viewer; **Select Model for Reconstruction** is a separate explicit action.
After selection, **Continue Reconstruction** resumes the existing orchestrator
through dense preparation.

Each candidate has a deterministic WebGL preview of its RGB sparse points and
camera frustums with orbit, pan, zoom, fit/reset, point-size, and camera
visibility controls. Preview data and metadata are cached under `preview/`;
metadata records a hash of the canonical COLMAP model files, model ID, point
and camera counts, bounds, RGB availability, and format version. A changed
model identity invalidates the cache. Canonical files under `colmap/sparse`
remain untouched.

The sparse-review API is run-scoped and exposes no filesystem paths:
`GET /api/sparse`, `GET /api/sparse/model/{id}`,
`GET /api/sparse/model/{id}/preview/metadata`, and
`GET /api/sparse/model/{id}/preview/data`. Selection continues to use the
validated `POST /api/model/select` endpoint.

## Reconstruction result and point-cloud preview

Completed runs open a dedicated result view with the fused-cloud, sparse-model,
PatchMatch, preset, and runtime summary assembled from the existing validated
diagnostics. The original `outputs/cloud.ply` remains the canonical output and
is never rewritten for display.

The embedded WebGL viewer uses a deterministic, bounded-memory preview stored
under `preview/`. ReconFrame streams the source PLY and takes one point from the
center of each evenly spaced source-index stratum, preserving RGB when present.
The default limit is 250,000 points and the result API accepts a different
limit up to one million points. Preview metadata records the source SHA-256,
point counts, sampling version, attributes, and bounds. A matching cached
preview is reused when a run is reopened; changing the source cloud invalidates
it. These limits apply only to the derived preview and never truncate the canonical PLY. The viewer provides orbit,
pan, zoom, fit-to-cloud, and point-size controls.
