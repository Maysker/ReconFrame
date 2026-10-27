from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .errors import ReconFrameError
from .dense import prepare_dense_workspace
from .features import extract_features
from .fusion import run_fusion
from .metric import run_metric_calibration
from .inputs.audit import AuditSettings, run_audit
from .matching import run_matching
from .patchmatch import run_patchmatch
from .sparse import reconstruct_sparse, select_sparse_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reconframe",
        description="ReconFrame — local-first photogrammetry reconstruction and diagnostics tool.",
    )
    parser.add_argument("--version", action="version", version=f"ReconFrame {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="Inspect an image directory without modifying its contents.")
    audit.add_argument("image_directory", type=Path, help="Directory to scan recursively for supported images.")
    audit.add_argument("--output", "-o", type=Path, default=Path("audit"), help="New or empty output directory (default: ./audit).")
    audit.add_argument("--analysis-max-dimension", type=int, default=1600, help="Maximum analysis dimension (default: 1600).")
    audit.add_argument("--thumbnail-max-dimension", type=int, default=360, help="Maximum thumbnail dimension (default: 360).")
    features = commands.add_parser(
        "extract-features", help="Create or resume a run and extract COLMAP image features."
    )
    features.add_argument("image_directory", type=Path, help="Audited source image directory.")
    features.add_argument("--audit", type=Path, required=True, help="ReconFrame audit.json for the image directory.")
    features.add_argument("--output", "-o", type=Path, required=True, help="New or resumable run directory.")
    features.add_argument("--config", type=Path, help="Versioned reconstruction JSON configuration.")
    features.add_argument("--resume", action="store_true", help="Resume without repeating a valid completed stage.")
    matching = commands.add_parser("match", help="Match features in an existing ReconFrame run.")
    matching.add_argument("--run", type=Path, required=True, help="Existing run with validated features.")
    matching.add_argument("--resume", action="store_true", help="Resume with validation and preserved attempts.")
    sparse = commands.add_parser("reconstruct-sparse", help="Run or resume COLMAP sparse reconstruction.")
    sparse.add_argument("--run", type=Path, required=True, help="Existing run with validated matching.")
    sparse.add_argument("--resume", action="store_true", help="Resume with validation and preserved attempts.")
    select = commands.add_parser("select-model", help="Explicitly select one validated sparse model.")
    select.add_argument("--run", type=Path, required=True, help="Existing run with validated sparse models.")
    select.add_argument("--model", required=True, help="Sparse model directory ID, for example 0.")
    dense = commands.add_parser("prepare-dense", help="Prepare or resume a validated COLMAP dense workspace.")
    dense.add_argument("--run", type=Path, required=True, help="Existing run with a selected sparse model.")
    dense.add_argument("--resume", action="store_true", help="Resume with validation and preserved attempts.")
    patchmatch = commands.add_parser("patchmatch", help="Run or resume COLMAP PatchMatch stereo.")
    patchmatch.add_argument("--run", type=Path, required=True, help="Existing run with a validated dense workspace.")
    patchmatch.add_argument("--resume", action="store_true", help="Resume with validation and preserved attempts.")
    fusion = commands.add_parser("fuse", help="Fuse validated COLMAP stereo maps into a standard PLY point cloud.")
    fusion.add_argument("--run", type=Path, required=True, help="Existing run with validated PatchMatch output.")
    fusion.add_argument("--resume", action="store_true", help="Resume with validation and preserved attempts.")
    metric = commands.add_parser("calibrate-metric", help="Estimate metric scale/orientation from photo GPS and write a metric copy of the cloud.")
    metric.add_argument("--run", type=Path, required=True, help="Existing run with a completed fusion stage.")
    metric.add_argument("--control-distances", type=Path, help="Optional JSON of independently measured distances between points picked in outputs/cloud.ply.")
    check = commands.add_parser(
        "check-colmap", help="Check that the resolved COLMAP can run CUDA feature extraction and matching on this GPU."
    )
    check.add_argument("--colmap", help="COLMAP executable to check (default: the one ReconFrame would use).")
    check.add_argument("--gpu-index", default="0", help="CUDA device index (default: 0).")
    serve = commands.add_parser("serve", help="Run the local ReconFrame browser interface.")
    serve.add_argument("--port", type=int, default=8765, help="Localhost port (default: 8765; use 0 for automatic).")
    serve.add_argument("--open-browser", action="store_true", help="Open the interface in the default browser.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "audit":
        try:
            result = run_audit(
                args.image_directory,
                args.output,
                AuditSettings(
                    analysis_max_dimension=args.analysis_max_dimension,
                    thumbnail_max_dimension=args.thumbnail_max_dimension,
                ),
            )
        except (ReconFrameError, OSError, ValueError) as error:
            print(f"reconframe: error: {error}", file=sys.stderr)
            return 2
        print(json.dumps({"output": str(args.output.expanduser().resolve()), "counts": result["counts"]}, indent=2))
        return 0 if result["counts"]["decode_failures"] == 0 else 2
    if args.command == "extract-features":
        try:
            result = extract_features(
                image_directory=args.image_directory,
                audit_path=args.audit,
                output=args.output,
                config_path=args.config,
                resume=args.resume,
            )
        except (ReconFrameError, OSError, ValueError, json.JSONDecodeError) as error:
            print(f"reconframe: error: {error}", file=sys.stderr)
            return 2
        print(json.dumps({"output": str(args.output.expanduser().resolve()), "status": result["status"], "feature_extraction": result.get("feature_extraction")}, indent=2))
        return 0
    if args.command == "match":
        try:
            result = run_matching(run_directory=args.run, resume=args.resume)
        except (ReconFrameError, OSError, ValueError, json.JSONDecodeError) as error:
            print(f"reconframe: error: {error}", file=sys.stderr)
            return 2
        matching_result = result.get("matching") or {}
        matching_summary = {
            key: matching_result[key]
            for key in (
                "strategy",
                "image_count",
                "maximum_possible_pair_count",
                "raw_matched_pair_count",
                "geometrically_verified_pair_count",
                "total_raw_correspondences",
                "total_verified_inliers",
                "sqlite_integrity",
            )
            if key in matching_result
        }
        print(
            json.dumps(
                {
                    "output": str(args.run.expanduser().resolve()),
                    "status": result["status"],
                    "matching": matching_summary,
                    "diagnostics": result.get("artifacts", {}).get("matching_diagnostics"),
                },
                indent=2,
            )
        )
        return 0
    if args.command == "reconstruct-sparse":
        try:
            result = reconstruct_sparse(run_directory=args.run, resume=args.resume)
        except (ReconFrameError, OSError, ValueError, json.JSONDecodeError) as error:
            print(f"reconframe: error: {error}", file=sys.stderr)
            return 2
        sparse = result.get("sparse") or {}
        print(json.dumps({
            "output": str(args.run.expanduser().resolve()), "status": result["status"],
            "model_count": sparse.get("model_count"), "selected_model": sparse.get("selected_model"),
            "selection_mode": sparse.get("selection_mode"), "models": [
                {key: model.get(key) for key in ("model_id", "registered_image_count", "unregistered_image_count", "camera_count", "sparse_point_count", "total_observations", "mean_track_length", "mean_reprojection_error")}
                for model in sparse.get("models", [])
            ], "diagnostics": result.get("artifacts", {}).get("sparse_diagnostics"),
        }, indent=2))
        return 0
    if args.command == "select-model":
        try:
            result = select_sparse_model(run_directory=args.run, model_id=args.model)
        except (ReconFrameError, OSError, ValueError, json.JSONDecodeError) as error:
            print(f"reconframe: error: {error}", file=sys.stderr)
            return 2
        print(json.dumps({"output": str(args.run.expanduser().resolve()), "status": result["status"], "selected_model": result["selected_model"], "selection_mode": result["selection_mode"]}, indent=2))
        return 0
    if args.command == "prepare-dense":
        try:
            result = prepare_dense_workspace(run_directory=args.run, resume=args.resume)
        except (ReconFrameError, OSError, ValueError, json.JSONDecodeError) as error:
            print(f"reconframe: error: {error}", file=sys.stderr)
            return 2
        dense = result.get("dense_workspace") or {}
        print(json.dumps({
            "output": str(args.run.expanduser().resolve()), "status": result["status"],
            "selected_sparse_model": dense.get("selected_sparse_model"),
            "registered_image_count": dense.get("registered_image_count"),
            "undistorted_image_count": dense.get("undistorted_image_count"),
            "camera_count": dense.get("camera_count"),
            "workspace_size_bytes": dense.get("workspace_size_bytes"),
            "patch_match_ready": dense.get("patch_match_ready"),
            "diagnostics": result.get("artifacts", {}).get("dense_workspace_diagnostics"),
        }, indent=2))
        return 0
    if args.command == "patchmatch":
        try:
            result = run_patchmatch(run_directory=args.run, resume=args.resume)
        except (ReconFrameError, OSError, ValueError, json.JSONDecodeError) as error:
            print(f"reconframe: error: {error}", file=sys.stderr)
            return 2
        patchmatch = result.get("patchmatch") or {}
        print(json.dumps({
            "output": str(args.run.expanduser().resolve()), "status": result["status"],
            "consistency_mode": patchmatch.get("consistency_mode"),
            "expected_image_count": patchmatch.get("expected_image_count"),
            "depth_map_count": patchmatch.get("depth_map_count"),
            "normal_map_count": patchmatch.get("normal_map_count"),
            "missing_depth_maps": patchmatch.get("missing_depth_maps"),
            "missing_normal_maps": patchmatch.get("missing_normal_maps"),
            "runtime_seconds": patchmatch.get("runtime_seconds"),
            "gpu": (patchmatch.get("gpu") or {}).get("selected_device"),
            "diagnostics": result.get("artifacts", {}).get("patchmatch_diagnostics"),
        }, indent=2))
        return 0
    if args.command == "fuse":
        try:
            result = run_fusion(run_directory=args.run, resume=args.resume)
        except (ReconFrameError, OSError, ValueError, json.JSONDecodeError) as error:
            print(f"reconframe: error: {error}", file=sys.stderr)
            return 2
        dense = result.get("dense") or {}
        print(json.dumps({
            "output": str(args.run.expanduser().resolve()),
            "status": result["status"],
            "fusion_input_type": dense.get("fusion_input_type"),
            "input_image_count": dense.get("input_image_count"),
            "point_count": dense.get("point_count"),
            "format": dense.get("format"),
            "file_size_bytes": dense.get("file_size_bytes"),
            "sha256": dense.get("sha256"),
            "bounds": dense.get("bounds"),
            "rgb_available": dense.get("rgb_available"),
            "normals_available": dense.get("normals_available"),
            "runtime_seconds": dense.get("runtime_seconds"),
            "point_cloud": result.get("artifacts", {}).get("point_cloud"),
            "diagnostics": result.get("artifacts", {}).get("dense_diagnostics"),
        }, indent=2))
        return 0
    if args.command == "calibrate-metric":
        try:
            if args.control_distances is not None:
                root = args.run.expanduser().resolve(strict=True)
                controls = json.loads(args.control_distances.read_text(encoding="utf-8"))
                target = root / "metric/control_distances.json"
                if target.exists() and json.loads(target.read_text(encoding="utf-8")) != controls:
                    raise ValueError(f"A different control-distance file is already stored in the run: {target}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(controls, indent=2), encoding="utf-8")
            record = run_metric_calibration(run_directory=args.run, resume=True)
        except (ReconFrameError, OSError, ValueError, json.JSONDecodeError) as error:
            print(f"reconframe: error: {error}", file=sys.stderr)
            return 2
        transform = record.get("transform") or {}
        print(json.dumps({
            "output": str(args.run.expanduser().resolve()), "status": record["status"], "reasons": record["reasons"],
            "scale": transform.get("scale"), "scale_bootstrap95": record["checks"].get("scale_bootstrap95"),
            "metric_point_cloud": (record.get("metric_cloud") or {}).get("path"),
            "diagnostics": "diagnostics/metric_calibration.json",
        }, indent=2))
        return 0
    if args.command == "check-colmap":
        from .colmap import cuda_self_test, discover_colmap

        try:
            installation = discover_colmap(args.colmap)
        except ReconFrameError as error:
            print(f"reconframe: error: {error}", file=sys.stderr)
            return 2
        result = {"source": installation.source, **cuda_self_test(installation, gpu_index=args.gpu_index)}
        print(json.dumps(result, indent=2))
        return 0 if result["ok"] else 1
    if args.command == "serve":
        if not 0 <= args.port <= 65535:
            parser.error("--port must be between 0 and 65535")
        from .server import LocalApiServer

        LocalApiServer(port=args.port).serve_forever(open_browser=args.open_browser)
        return 0
    return 1
