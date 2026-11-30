# Pipeline Inspector

The Pipeline Inspector is an Advanced-mode, read-only view of the records an open run stored for every reconstruction
stage. It exposes evidence and provenance; it does not compute or display an overall quality score.

## Entry and layout

Open it from **Reconstruct → Pipeline Inspector**, or use **Inspect** beside an individual stage. A run overview shows
the stored preset, pipeline state, COLMAP identity, environment and stage table. Each stage can then show:

- stored status, attempt history, timing and errors;
- diagnostic warnings tied to a source file and key;
- measured and derived values, with derived formulas identified;
- settings from `config/reconstruction-resolved.json`;
- recorded COLMAP commands and attempt logs;
- input, output, attempt and promotion artifacts;
- values that are absent or not collected by the pipeline.

A stored `null` value is distinguished from a missing key. Completion is never presented as evidence of geometric
accuracy.

## Data sources

The Inspector reads the run's existing records, including `run.json`, `state/`, `config/`, `logs/`, `diagnostics/`,
the COLMAP database and sparse models when available. Older, interrupted or partially retained runs remain usable;
missing sources are reported rather than reconstructed or silently inferred.

Feature and matching diagnostics include per-image keypoint counts, raw and geometrically verified pairs, connected
components, isolated images, bridges, a connectivity matrix and a paginated pair browser. Descriptor and match blobs
do not leave SQLite.

Sparse diagnostics include registered images, points and observations, reprojection-error distributions, track
lengths, triangulation angles, refined camera parameters and structured mapper-log events. Supported projections use
the same 11 camera-model definitions accepted by ReconFrame. Low reprojection error and wide triangulation angles
describe agreement with the model's observations, not independent accuracy.

Dense and metric views report only the diagnostics stored by their pipeline stages, including workspace preparation,
depth/normal-map completeness, fusion validation and the metric stage's stated status, checks and limitations.

## Read-only and path safety

- Inspector endpoints are GET-only. Opening the Inspector does not invoke stages, cancel jobs or select models.
- SQLite is opened with `mode=ro&immutable=1`; model files are memory-mapped read-only.
- Resolved artifacts, models and logs must remain within the selected run. Escaping symlinks and `..` paths are
  rejected or shown as missing.
- Directory inventory is bounded, and large observation arrays are summarized server-side.
- Cached reports are keyed by source path, size and modification time; the run's canonical artifacts are unchanged.

The primary endpoints are `/api/inspector`, `/api/inspector/stage/<name>`, `/api/inspector/pairs`,
`/api/inspector/sparse/model` and `/api/inspector/sparse/image`.

## Method notes

An observation's reprojection error is the Euclidean pixel distance between its stored image point and the projection
of its 3D point through the final image pose and refined camera. Points at or behind the camera plane are counted but
excluded from that statistic. Unsupported camera models leave the computed value unavailable while stored values
remain visible.

Triangulation angle is the maximum, over image pairs in a point's track, of the folded angle between their camera
centre-to-point rays. It is computed from final poses. Relative per-image hypotheses use within-run distributions and
are clearly labelled; they are not absolute acceptance thresholds.

The structured mapper view parses events that COLMAP writes at the configured log verbosity. It cannot recover
initial-pair rejection reasons, bundle-adjustment convergence, local bundle-adjustment details or other information
that COLMAP did not log. No COLMAP logging or reconstruction algorithm is modified for the Inspector.

## Limits

The Inspector can only show what a run preserved. If a database, model, log or diagnostic was deleted, the associated
view is incomplete. Diagnostic measurements characterize internal consistency and execution evidence; independent
controls are still required for claims about real-world accuracy.

To keep the read-only API and browser responsive:

- the matching connectivity matrix is emitted only for runs with at most 400 images; graph summaries and the pair
  browser remain available for larger runs;
- a pair-browser page is limited to 500 rows;
- each command-log summary retains at most 40 warning, error or fatal lines, and each displayed line is bounded;
- an artifact directory inventory visits at most 20,000 entries and marks the result as truncated at that limit;
- the sparse overview summarizes at most 20 model directories; detailed model and image endpoints remain bounded and
  do not expose complete observation blobs.

These are Inspector presentation limits. They do not delete or truncate the database, sparse model, logs or other
canonical run artifacts.
