from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from .config import ReconstructionConfig
from .errors import ColmapError
from .util.hashing import sha256_file


@dataclass(frozen=True)
class ColmapInstallation:
    executable: str
    version: str | None
    banner: str
    sha256: str
    source: str

    def to_dict(self) -> dict[str, str | None]:
        return asdict(self)

    @property
    def cuda(self) -> bool:
        return "with CUDA" in self.banner


# The installed launchers name the COLMAP chosen at install time: the --colmap path ("installer") or the
# COLMAP bundled with ReconFrame ("bundled").
COLMAP_ENVIRONMENT = "RECONFRAME_COLMAP"
COLMAP_SOURCE_ENVIRONMENT = "RECONFRAME_COLMAP_SOURCE"
_ENVIRONMENT_SOURCES = {"installer", "bundled"}


def discover_colmap(explicit: str | None = None) -> ColmapInstallation:
    """Resolve COLMAP in a fixed order: the configured path, then $RECONFRAME_COLMAP, then 'colmap' on PATH."""
    from_environment = os.environ.get(COLMAP_ENVIRONMENT, "").strip()
    if explicit or from_environment:
        candidate = Path(explicit or from_environment).expanduser().resolve(strict=False)
        if explicit:
            source = "configured"
        else:
            label = os.environ.get(COLMAP_SOURCE_ENVIRONMENT, "")
            source = label if label in _ENVIRONMENT_SOURCES else "environment"
        if not candidate.is_file():
            what = "Configured" if explicit else f"{COLMAP_ENVIRONMENT} ({source})"
            raise ColmapError(f"{what} COLMAP executable does not exist: {candidate}")
        executable = str(candidate)
    else:
        found = shutil.which("colmap")
        if not found:
            raise ColmapError("COLMAP was not configured and no 'colmap' executable was found on PATH. ReconFrame "
                              "needs an external COLMAP 4.x built with CUDA; install it and put colmap on the PATH, or "
                              "enter its path as the COLMAP executable.")
        candidate = Path(found).resolve(strict=True)
        executable, source = str(candidate), "PATH"
    if not os.access(executable, os.X_OK):
        raise ColmapError(f"COLMAP executable is not executable: {executable}")
    try:
        result = subprocess.run([executable, "-h"], check=False, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ColmapError(f"Could not execute COLMAP: {error}") from error
    output = (result.stdout + result.stderr).strip()
    if result.returncode != 0:
        raise ColmapError(f"COLMAP validation failed with exit status {result.returncode}: {output[:500]}")
    first_line = next((line.strip() for line in output.splitlines() if line.strip()), "")
    match = re.search(r"\bCOLMAP\s+([^\s(]+)", first_line, re.IGNORECASE)
    if not first_line or not match:
        raise ColmapError(f"Executable did not identify itself as COLMAP: {executable}")
    return ColmapInstallation(
        executable=executable,
        version=match.group(1),
        banner=first_line,
        sha256=sha256_file(candidate),
        source=source,
    )


def cuda_self_test(installation: ColmapInstallation, *, gpu_index: str = "0", timeout: float = 180) -> dict[str, Any]:
    """Run GPU SIFT extraction and matching on two generated images to prove COLMAP can use CUDA here.

    The images only exercise the CUDA code path; they say nothing about reconstruction quality. COLMAP has no CPU
    fallback for use_gpu=1, so a missing driver, device or kernel architecture makes a step fail.
    """
    import sqlite3
    import tempfile
    import time

    import numpy as np
    from PIL import Image

    result: dict[str, Any] = {
        "executable": installation.executable, "version": installation.version, "cuda_build": installation.cuda,
        "gpu_index": gpu_index, "ok": False, "message": None, "steps": [],
    }
    if not installation.cuda:
        result["message"] = f"This COLMAP build does not report CUDA support: {installation.banner}"
        return result
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="reconframe-cuda-check-") as directory:
        root = Path(directory)
        (root / "images").mkdir()
        texture = np.random.default_rng(0).integers(0, 256, (360, 480), dtype=np.uint8)
        texture = np.asarray(Image.fromarray(texture).resize((960, 720), Image.Resampling.BICUBIC))
        for index, offset in enumerate((0, 40)):
            Image.fromarray(texture[:, offset:offset + 900]).save(root / "images" / f"{index}.png")
        database = root / "database.db"
        steps = [
            ("feature_extractor", [
                "--image_path", str(root / "images"), "--ImageReader.single_camera", "1",
                "--FeatureExtraction.use_gpu", "1", "--FeatureExtraction.gpu_index", gpu_index,
            ]),
            ("exhaustive_matcher", ["--FeatureMatching.use_gpu", "1", "--FeatureMatching.gpu_index", gpu_index]),
        ]
        for name, options in steps:
            command = [installation.executable, name, "--database_path", str(database), *options]
            try:
                process = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
            except (OSError, subprocess.TimeoutExpired) as error:
                result["message"] = f"COLMAP {name} could not run: {error}"
                return result
            result["steps"].append({"command": name, "exit_code": process.returncode})
            if process.returncode != 0:
                lines = re.sub(r"\x1b\[[0-9;]*m", "", process.stdout + process.stderr).strip().splitlines()
                reason = next((line.strip() for line in lines if "Check failed" in line or "CUDA" in line), None)
                result["message"] = f"COLMAP {name} failed with CUDA (exit {process.returncode}): " + (
                    reason or " | ".join(lines[-3:]))
                return result
        with sqlite3.connect(database) as connection:
            keypoints = [row[0] for row in connection.execute("SELECT rows FROM keypoints ORDER BY image_id")]
            matches = connection.execute("SELECT COALESCE(MAX(rows), 0) FROM matches").fetchone()[0]
    result["keypoints"], result["matches"] = keypoints, matches
    result["seconds"] = round(time.monotonic() - started, 2)
    if len(keypoints) != 2 or min(keypoints) == 0 or matches == 0:
        result["message"] = f"COLMAP ran but produced no usable GPU output (keypoints {keypoints}, matches {matches})"
        return result
    result["ok"] = True
    return result


def feature_extractor_command(
    installation: ColmapInstallation,
    config: ReconstructionConfig,
    *,
    database_path: Path,
    image_path: Path,
    image_list_path: Path,
) -> list[str]:
    features = config.feature_extraction
    return [
        installation.executable,
        "feature_extractor",
        "--database_path",
        str(database_path),
        "--image_path",
        str(image_path),
        "--image_list_path",
        str(image_list_path),
        "--ImageReader.camera_model",
        config.camera.model,
        "--ImageReader.single_camera",
        "1",
        "--FeatureExtraction.type",
        features.method,
        "--FeatureExtraction.use_gpu",
        "1" if features.use_gpu else "0",
        "--FeatureExtraction.gpu_index",
        features.gpu_index,
        "--FeatureExtraction.max_image_size",
        str(features.max_image_size),
        "--SiftExtraction.max_num_features",
        str(features.max_num_features),
    ]


def matcher_command(
    installation: ColmapInstallation,
    config: ReconstructionConfig,
    *,
    database_path: Path,
) -> list[str]:
    matching = config.matching
    executable = "exhaustive_matcher" if matching.strategy == "exhaustive" else "sequential_matcher"
    command = [
        installation.executable,
        executable,
        "--database_path",
        str(database_path),
        "--FeatureMatching.type",
        "SIFT_BRUTEFORCE",
        "--FeatureMatching.use_gpu",
        "1" if matching.use_gpu else "0",
        "--FeatureMatching.gpu_index",
        matching.gpu_index,
        "--FeatureMatching.guided_matching",
        "1" if matching.guided_matching else "0",
        "--SiftMatching.max_ratio",
        str(matching.max_ratio),
        "--SiftMatching.max_distance",
        str(matching.max_distance),
        "--SiftMatching.cross_check",
        "1" if matching.cross_check else "0",
        "--TwoViewGeometry.random_seed",
        "0",
        "--default_random_seed",
        "0",
    ]
    if matching.strategy == "sequential":
        command.extend(
            [
                "--SequentialMatching.overlap",
                str(matching.sequential_overlap),
                "--SequentialMatching.quadratic_overlap",
                "1" if matching.sequential_quadratic_overlap else "0",
                "--SequentialMatching.loop_detection",
                "0",
            ]
        )
    return command


def mapper_command(
    installation: ColmapInstallation,
    config: ReconstructionConfig,
    *,
    database_path: Path,
    image_path: Path,
    output_path: Path,
) -> list[str]:
    mapper = config.mapper
    return [
        installation.executable,
        "mapper",
        "--database_path", str(database_path),
        "--image_path", str(image_path),
        "--output_path", str(output_path),
        "--Mapper.multiple_models", "1" if mapper.multiple_models else "0",
        "--Mapper.max_num_models", str(mapper.max_num_models),
        "--Mapper.min_model_size", str(mapper.min_model_size),
        "--Mapper.ba_refine_focal_length", "1" if mapper.refine_focal_length else "0",
        "--Mapper.ba_refine_principal_point", "1" if mapper.refine_principal_point else "0",
        "--Mapper.ba_refine_extra_params", "1" if mapper.refine_extra_parameters else "0",
        "--Mapper.num_threads", str(mapper.num_threads),
        "--Mapper.random_seed", str(mapper.random_seed),
        "--default_random_seed", str(mapper.random_seed),
    ]


def image_undistorter_command(
    installation: ColmapInstallation,
    config: ReconstructionConfig,
    *,
    image_path: Path,
    input_path: Path,
    output_path: Path,
) -> list[str]:
    dense = config.dense
    return [
        installation.executable,
        "image_undistorter",
        "--image_path", str(image_path),
        "--input_path", str(input_path),
        "--output_path", str(output_path),
        "--output_type", dense.output_type,
        "--copy_policy", dense.copy_policy,
        "--max_image_size", str(dense.max_image_size),
        "--num_threads", str(dense.num_threads),
    ]


def patch_match_command(
    installation: ColmapInstallation,
    config: ReconstructionConfig,
    *,
    workspace_path: Path,
) -> list[str]:
    patch_match = config.patch_match
    return [
        installation.executable,
        "patch_match_stereo",
        "--workspace_path", str(workspace_path),
        "--workspace_format", "COLMAP",
        "--PatchMatchStereo.geom_consistency", "1" if patch_match.consistency_mode == "geometric" else "0",
        "--PatchMatchStereo.gpu_index", patch_match.gpu_index,
        "--PatchMatchStereo.max_image_size", str(patch_match.max_image_size),
        "--PatchMatchStereo.cache_size", str(patch_match.cache_size_gib),
        "--PatchMatchStereo.write_consistency_graph", "0",
        "--default_random_seed", "0",
    ]


def stereo_fusion_command(
    installation: ColmapInstallation,
    *,
    workspace_path: Path,
    output_path: Path,
    settings: dict[str, object],
) -> list[str]:
    return [
        installation.executable,
        "stereo_fusion",
        "--workspace_path", str(workspace_path),
        "--workspace_format", "COLMAP",
        "--input_type", str(settings["input_type"]),
        "--output_type", "PLY",
        "--output_path", str(output_path),
        "--StereoFusion.min_num_pixels", str(settings["min_num_pixels"]),
        "--StereoFusion.max_reproj_error", str(settings["max_reprojection_error"]),
        "--StereoFusion.max_depth_error", str(settings["max_depth_error"]),
        "--StereoFusion.max_normal_error", str(settings["max_normal_error"]),
        "--default_random_seed", "0",
    ]
