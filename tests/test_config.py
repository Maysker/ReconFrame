import json
from pathlib import Path

import pytest

from reconframe.config import ReconstructionConfig, config_from_dict, load_config
from reconframe.errors import ConfigurationError


def test_default_and_custom_configuration(tmp_path: Path) -> None:
    default = load_config(None)
    assert default.schema_version == 1
    assert default.camera.model == "SIMPLE_RADIAL"
    assert default.camera.grouping == "audit_proposals"
    assert default.feature_extraction.max_num_features == 8192
    assert default.matching.strategy == "exhaustive"
    assert default.mapper.multiple_models is True
    assert default.dense.max_image_size == 3200
    assert default.patch_match.consistency_mode == "geometric"
    assert default.fusion.input_type is None
    assert default.fusion.min_num_pixels == 5

    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "colmap": {"executable": "/opt/colmap"},
                "camera": {"model": "OPENCV", "grouping": "audit_proposals"},
                "feature_extraction": {
                    "method": "SIFT",
                    "use_gpu": False,
                    "gpu_index": "1",
                    "max_image_size": 2048,
                    "max_num_features": 4096,
                },
                "matching": {
                    "strategy": "sequential",
                    "use_gpu": False,
                    "gpu_index": "2",
                    "guided_matching": True,
                    "max_ratio": 0.75,
                    "max_distance": 0.6,
                    "cross_check": False,
                    "sequential_overlap": 6,
                    "sequential_quadratic_overlap": False,
                },
            }
        ),
        encoding="utf-8",
    )
    custom = load_config(path)
    assert custom.camera.model == "OPENCV"
    assert custom.feature_extraction.use_gpu is False
    assert custom.colmap.executable == "/opt/colmap"
    assert custom.matching.strategy == "sequential"
    assert custom.matching.sequential_overlap == 6


def test_configuration_rejects_unknown_and_invalid_values() -> None:
    with pytest.raises(ConfigurationError, match="Unknown"):
        config_from_dict({"schema_version": 1, "surprise": True})
    with pytest.raises(ConfigurationError, match="camera model"):
        config_from_dict({"schema_version": 1, "camera": {"model": "MADE_UP"}})
    with pytest.raises(ConfigurationError, match="positive"):
        config_from_dict({"schema_version": 1, "feature_extraction": {"max_image_size": 0}})
    with pytest.raises(ConfigurationError, match="true or false"):
        config_from_dict({"schema_version": 1, "feature_extraction": {"use_gpu": 1}})
    with pytest.raises(ConfigurationError, match="matching.strategy"):
        config_from_dict({"schema_version": 1, "matching": {"strategy": "automatic"}})
    with pytest.raises(ConfigurationError, match="interval"):
        config_from_dict({"schema_version": 1, "matching": {"max_ratio": 0}})
    with pytest.raises(ConfigurationError, match="max_distance"):
        config_from_dict({"schema_version": 1, "matching": {"max_distance": "wide"}})
    with pytest.raises(ConfigurationError, match="sequential_overlap"):
        config_from_dict({"schema_version": 1, "matching": {"sequential_overlap": False}})
    with pytest.raises(ConfigurationError, match="min_model_size"):
        config_from_dict({"schema_version": 1, "mapper": {"min_model_size": 1}})
    with pytest.raises(ConfigurationError, match="output_type"):
        config_from_dict({"schema_version": 1, "dense": {"output_type": "PMVS"}})
    with pytest.raises(ConfigurationError, match="consistency_mode"):
        config_from_dict({"schema_version": 1, "patch_match": {"consistency_mode": "both"}})
    with pytest.raises(ConfigurationError, match="gpu_index"):
        config_from_dict({"schema_version": 1, "patch_match": {"gpu_index": "all"}})
    with pytest.raises(ConfigurationError, match="input_type"):
        config_from_dict({"schema_version": 1, "fusion": {"input_type": "both"}})
    with pytest.raises(ConfigurationError, match="min_num_pixels"):
        config_from_dict({"schema_version": 1, "fusion": {"min_num_pixels": 0}})
