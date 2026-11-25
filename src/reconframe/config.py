from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .errors import ConfigurationError


SCHEMA_VERSION = 1
SUPPORTED_CAMERA_MODELS = frozenset(
    {
        "SIMPLE_PINHOLE",
        "PINHOLE",
        "SIMPLE_RADIAL",
        "RADIAL",
        "OPENCV",
        "OPENCV_FISHEYE",
        "FULL_OPENCV",
        "FOV",
        "SIMPLE_RADIAL_FISHEYE",
        "RADIAL_FISHEYE",
        "THIN_PRISM_FISHEYE",
    }
)


@dataclass(frozen=True)
class ColmapSettings:
    executable: str | None = None


@dataclass(frozen=True)
class RuntimeConfiguration:
    schema_version: int = SCHEMA_VERSION
    colmap: ColmapSettings = field(default_factory=ColmapSettings)

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ConfigurationError(f"Unsupported runtime configuration schema version: {self.schema_version}")
        if self.colmap.executable is not None and not isinstance(self.colmap.executable, str):
            raise ConfigurationError("runtime.colmap.executable must be a path string or null")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CameraSettings:
    model: str = "SIMPLE_RADIAL"
    grouping: str = "audit_proposals"


@dataclass(frozen=True)
class FeatureExtractionSettings:
    method: str = "SIFT"
    use_gpu: bool = True
    gpu_index: str = "0"
    max_image_size: int = 3200
    max_num_features: int = 8192


@dataclass(frozen=True)
class MatchingSettings:
    strategy: str = "exhaustive"
    use_gpu: bool = True
    gpu_index: str = "0"
    guided_matching: bool = False
    max_ratio: float = 0.8
    max_distance: float = 0.7
    cross_check: bool = True
    sequential_overlap: int = 10
    sequential_quadratic_overlap: bool = True


@dataclass(frozen=True)
class MapperSettings:
    multiple_models: bool = True
    max_num_models: int = 20
    min_model_size: int = 3
    refine_focal_length: bool = True
    refine_principal_point: bool = False
    refine_extra_parameters: bool = True
    num_threads: int = -1
    random_seed: int = 0


@dataclass(frozen=True)
class DenseSettings:
    max_image_size: int = 3200
    output_type: str = "COLMAP"
    copy_policy: str = "COPY"
    num_threads: int = -1


@dataclass(frozen=True)
class PatchMatchSettings:
    consistency_mode: str = "geometric"
    gpu_index: str = "0"
    max_image_size: int = 3200
    cache_size_gib: float = 8.0


@dataclass(frozen=True)
class FusionSettings:
    input_type: str | None = None
    min_num_pixels: int = 5
    max_reprojection_error: float = 2.0
    max_depth_error: float = 0.01
    max_normal_error: float = 10.0


@dataclass(frozen=True)
class ReconstructionConfig:
    # Kept as an in-memory execution/legacy compatibility field. New run
    # metadata stores it in RuntimeConfiguration, outside reconstruction config.
    schema_version: int = SCHEMA_VERSION
    colmap: ColmapSettings = field(default_factory=ColmapSettings)
    camera: CameraSettings = field(default_factory=CameraSettings)
    feature_extraction: FeatureExtractionSettings = field(default_factory=FeatureExtractionSettings)
    matching: MatchingSettings = field(default_factory=MatchingSettings)
    mapper: MapperSettings = field(default_factory=MapperSettings)
    dense: DenseSettings = field(default_factory=DenseSettings)
    patch_match: PatchMatchSettings = field(default_factory=PatchMatchSettings)
    fusion: FusionSettings = field(default_factory=FusionSettings)

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ConfigurationError(f"Unsupported configuration schema version: {self.schema_version}")
        if self.colmap.executable is not None and not isinstance(self.colmap.executable, str):
            raise ConfigurationError("colmap.executable must be a path string or null")
        if self.camera.model not in SUPPORTED_CAMERA_MODELS:
            raise ConfigurationError(
                f"Unsupported camera model {self.camera.model!r}; choose one of: "
                + ", ".join(sorted(SUPPORTED_CAMERA_MODELS))
            )
        if self.camera.grouping != "audit_proposals":
            raise ConfigurationError("camera.grouping currently supports only 'audit_proposals'")
        if self.feature_extraction.method != "SIFT":
            raise ConfigurationError("Feature extraction currently supports only classic SIFT")
        if not isinstance(self.feature_extraction.use_gpu, bool):
            raise ConfigurationError("feature_extraction.use_gpu must be true or false")
        if not self.feature_extraction.gpu_index:
            raise ConfigurationError("feature_extraction.gpu_index must not be empty")
        if self.feature_extraction.max_image_size < 1:
            raise ConfigurationError("feature_extraction.max_image_size must be positive")
        if self.feature_extraction.max_num_features < 1:
            raise ConfigurationError("feature_extraction.max_num_features must be positive")
        if self.matching.strategy not in {"exhaustive", "sequential"}:
            raise ConfigurationError("matching.strategy must be 'exhaustive' or 'sequential'")
        if not isinstance(self.matching.use_gpu, bool):
            raise ConfigurationError("matching.use_gpu must be true or false")
        if not isinstance(self.matching.gpu_index, str) or not self.matching.gpu_index:
            raise ConfigurationError("matching.gpu_index must be a non-empty string")
        if not isinstance(self.matching.guided_matching, bool):
            raise ConfigurationError("matching.guided_matching must be true or false")
        if (
            isinstance(self.matching.max_ratio, bool)
            or not isinstance(self.matching.max_ratio, (int, float))
            or not 0 < self.matching.max_ratio <= 1
        ):
            raise ConfigurationError("matching.max_ratio must be in the interval (0, 1]")
        if (
            isinstance(self.matching.max_distance, bool)
            or not isinstance(self.matching.max_distance, (int, float))
            or self.matching.max_distance <= 0
        ):
            raise ConfigurationError("matching.max_distance must be positive")
        if not isinstance(self.matching.cross_check, bool):
            raise ConfigurationError("matching.cross_check must be true or false")
        if (
            isinstance(self.matching.sequential_overlap, bool)
            or not isinstance(self.matching.sequential_overlap, int)
            or self.matching.sequential_overlap < 1
        ):
            raise ConfigurationError("matching.sequential_overlap must be positive")
        if not isinstance(self.matching.sequential_quadratic_overlap, bool):
            raise ConfigurationError("matching.sequential_quadratic_overlap must be true or false")
        mapper = self.mapper
        for name in ("multiple_models", "refine_focal_length", "refine_principal_point", "refine_extra_parameters"):
            if not isinstance(getattr(mapper, name), bool):
                raise ConfigurationError(f"mapper.{name} must be true or false")
        if isinstance(mapper.max_num_models, bool) or not isinstance(mapper.max_num_models, int) or mapper.max_num_models < 1:
            raise ConfigurationError("mapper.max_num_models must be positive")
        if isinstance(mapper.min_model_size, bool) or not isinstance(mapper.min_model_size, int) or mapper.min_model_size < 2:
            raise ConfigurationError("mapper.min_model_size must be at least 2")
        if not isinstance(mapper.num_threads, int) or isinstance(mapper.num_threads, bool) or mapper.num_threads == 0 or mapper.num_threads < -1:
            raise ConfigurationError("mapper.num_threads must be -1 or a positive integer")
        if not isinstance(mapper.random_seed, int) or isinstance(mapper.random_seed, bool) or mapper.random_seed < 0:
            raise ConfigurationError("mapper.random_seed must be a non-negative integer")
        dense = self.dense
        if isinstance(dense.max_image_size, bool) or not isinstance(dense.max_image_size, int) or dense.max_image_size < 1:
            raise ConfigurationError("dense.max_image_size must be positive")
        if dense.output_type != "COLMAP":
            raise ConfigurationError("dense.output_type currently supports only 'COLMAP'")
        if dense.copy_policy not in {"COPY", "SOFT_LINK", "HARD_LINK"}:
            raise ConfigurationError("dense.copy_policy must be COPY, SOFT_LINK, or HARD_LINK")
        if not isinstance(dense.num_threads, int) or isinstance(dense.num_threads, bool) or dense.num_threads == 0 or dense.num_threads < -1:
            raise ConfigurationError("dense.num_threads must be -1 or a positive integer")
        patch_match = self.patch_match
        if patch_match.consistency_mode not in {"geometric", "photometric"}:
            raise ConfigurationError("patch_match.consistency_mode must be 'geometric' or 'photometric'")
        if not isinstance(patch_match.gpu_index, str) or not patch_match.gpu_index.isdigit():
            raise ConfigurationError("patch_match.gpu_index must be a non-negative device index string")
        if isinstance(patch_match.max_image_size, bool) or not isinstance(patch_match.max_image_size, int) or patch_match.max_image_size < 1:
            raise ConfigurationError("patch_match.max_image_size must be positive")
        if isinstance(patch_match.cache_size_gib, bool) or not isinstance(patch_match.cache_size_gib, (int, float)) or patch_match.cache_size_gib <= 0:
            raise ConfigurationError("patch_match.cache_size_gib must be positive")
        fusion = self.fusion
        if fusion.input_type not in {None, "geometric", "photometric"}:
            raise ConfigurationError("fusion.input_type must be null, 'geometric', or 'photometric'")
        if isinstance(fusion.min_num_pixels, bool) or not isinstance(fusion.min_num_pixels, int) or fusion.min_num_pixels < 1:
            raise ConfigurationError("fusion.min_num_pixels must be positive")
        for name in ("max_reprojection_error", "max_depth_error", "max_normal_error"):
            value = getattr(fusion, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ConfigurationError(f"fusion.{name} must be positive")

    def validate_fusion_input(self) -> None:
        if self.patch_match.consistency_mode == "photometric" and self.fusion.input_type == "geometric":
            raise ConfigurationError("Geometric fusion requires geometric PatchMatch. Choose photometric fusion or geometric PatchMatch.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigurationError(f"{name} must be a JSON object")
    return value


def _reject_unknown(value: dict[str, Any], allowed: set[str], name: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ConfigurationError(f"Unknown {name} setting(s): {', '.join(unknown)}")


def config_from_dict(value: dict[str, Any]) -> ReconstructionConfig:
    root = _mapping(value, "configuration")
    _reject_unknown(
        root, {"schema_version", "colmap", "camera", "feature_extraction", "matching", "mapper", "dense", "patch_match", "fusion"}, "configuration"
    )
    colmap = _mapping(root.get("colmap", {}), "colmap")
    camera = _mapping(root.get("camera", {}), "camera")
    features = _mapping(root.get("feature_extraction", {}), "feature_extraction")
    matching = _mapping(root.get("matching", {}), "matching")
    mapper = _mapping(root.get("mapper", {}), "mapper")
    dense = _mapping(root.get("dense", {}), "dense")
    patch_match = _mapping(root.get("patch_match", {}), "patch_match")
    fusion = _mapping(root.get("fusion", {}), "fusion")
    _reject_unknown(colmap, {"executable"}, "colmap")
    _reject_unknown(camera, {"model", "grouping"}, "camera")
    _reject_unknown(
        features,
        {"method", "use_gpu", "gpu_index", "max_image_size", "max_num_features"},
        "feature_extraction",
    )
    _reject_unknown(
        matching,
        {
            "strategy",
            "use_gpu",
            "gpu_index",
            "guided_matching",
            "max_ratio",
            "max_distance",
            "cross_check",
            "sequential_overlap",
            "sequential_quadratic_overlap",
        },
        "matching",
    )
    _reject_unknown(
        mapper,
        {"multiple_models", "max_num_models", "min_model_size", "refine_focal_length", "refine_principal_point", "refine_extra_parameters", "num_threads", "random_seed"},
        "mapper",
    )
    _reject_unknown(dense, {"max_image_size", "output_type", "copy_policy", "num_threads"}, "dense")
    _reject_unknown(patch_match, {"consistency_mode", "gpu_index", "max_image_size", "cache_size_gib"}, "patch_match")
    _reject_unknown(fusion, {"input_type", "min_num_pixels", "max_reprojection_error", "max_depth_error", "max_normal_error"}, "fusion")
    try:
        config = ReconstructionConfig(
            schema_version=int(root.get("schema_version", SCHEMA_VERSION)),
            colmap=ColmapSettings(executable=colmap.get("executable")),
            camera=CameraSettings(**camera),
            feature_extraction=FeatureExtractionSettings(**features),
            matching=MatchingSettings(**matching),
            mapper=MapperSettings(**mapper),
            dense=DenseSettings(**dense),
            patch_match=PatchMatchSettings(**patch_match),
            fusion=FusionSettings(**fusion),
        )
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"Invalid reconstruction configuration: {error}") from error
    config.validate()
    return config


def load_config(path: Path | None) -> ReconstructionConfig:
    if path is None:
        config = ReconstructionConfig()
        config.validate()
        return config
    try:
        value = json.loads(path.expanduser().resolve(strict=True).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ConfigurationError(f"Could not read reconstruction configuration: {error}") from error
    return config_from_dict(_mapping(value, "configuration"))


def runtime_config_from_dict(value: dict[str, Any] | None) -> RuntimeConfiguration:
    root = _mapping(value or {}, "runtime configuration")
    _reject_unknown(root, {"schema_version", "colmap"}, "runtime configuration")
    colmap = _mapping(root.get("colmap", {}), "runtime colmap")
    _reject_unknown(colmap, {"executable"}, "runtime colmap")
    runtime = RuntimeConfiguration(
        schema_version=int(root.get("schema_version", SCHEMA_VERSION)),
        colmap=ColmapSettings(executable=colmap.get("executable")),
    )
    runtime.validate()
    return runtime


def reconstruction_config_dict(config: ReconstructionConfig, *, resolved: bool = False) -> dict[str, Any]:
    value = resolved_config_dict(config) if resolved else config.to_dict()
    value.pop("colmap", None)
    return value


def runtime_config_for(config: ReconstructionConfig) -> RuntimeConfiguration:
    return RuntimeConfiguration(colmap=config.colmap)


def config_with_runtime(
    reconstruction: dict[str, Any], runtime: RuntimeConfiguration,
) -> ReconstructionConfig:
    value = dict(reconstruction)
    value["colmap"] = {"executable": runtime.colmap.executable}
    return config_from_dict(value)


def load_run_config(root: Path, artifacts: dict[str, str]) -> ReconstructionConfig:
    requested = json.loads((root / artifacts["requested_config"]).read_text(encoding="utf-8"))
    runtime_name = artifacts.get("requested_runtime")
    if runtime_name:
        runtime = runtime_config_from_dict(json.loads((root / runtime_name).read_text(encoding="utf-8")))
        return config_with_runtime(requested, runtime)
    return config_from_dict(requested)


def resolved_config_dict(config: ReconstructionConfig) -> dict[str, Any]:
    """Return the complete effective configuration, including derived choices."""
    config.validate()
    resolved = config.to_dict()
    if resolved["fusion"]["input_type"] is None:
        resolved["fusion"]["input_type"] = resolved["patch_match"]["consistency_mode"]
    return resolved
