from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .config import ReconstructionConfig, config_from_dict, reconstruction_config_dict
from .errors import ConfigurationError


PRESET_SCHEMA_VERSION = 1
PRESET_DEFINITION_VERSION = 1


@dataclass(frozen=True)
class PresetDefinition:
    name: str
    version: int
    validation_status: str
    guidance: str
    description: str
    configuration: dict[str, Any] | None
    # Not part of the frozen run metadata: only controls whether new reconstructions may select the preset.
    offered: bool = True

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "schema_version": PRESET_SCHEMA_VERSION,
            "validation_status": self.validation_status,
            "guidance": self.guidance,
            "description": self.description,
        }


def _configuration(**overrides: Any) -> dict[str, Any]:
    value = reconstruction_config_dict(ReconstructionConfig())
    for section, settings in overrides.items():
        value[section].update(settings)
    return value


# Definitions are deliberately centralized. Candidate presets are product hypotheses,
# not benchmark claims. Balanced mirrors the validated 48-image end-to-end run.
PRESETS: dict[str, PresetDefinition] = {
    "Fast": PresetDefinition(
        "Fast", PRESET_DEFINITION_VERSION, "candidate_unvalidated",
        "Faster / lower resource use",
        "Candidate settings for lower working resolution and feature budget; benchmarking is pending.",
        _configuration(
            feature_extraction={"max_image_size": 2400, "max_num_features": 4096},
            dense={"max_image_size": 2400},
            patch_match={"max_image_size": 2400, "consistency_mode": "photometric"},
            fusion={"input_type": "photometric"},
        ),
    ),
    "Balanced": PresetDefinition(
        "Balanced", PRESET_DEFINITION_VERSION, "verified",
        "Recommended",
        "Validated end-to-end on the reference 48-image reconstruction.",
        _configuration(fusion={"input_type": "geometric"}),
    ),
    # High v2: v1 (4096 px / 16384 SIFT features) exhausted GPU SIFT memory on an 8 GB GPU; feature extraction now
    # matches Balanced and only the dense working resolution is higher. Not offered in the first release: the
    # Internal acceptance work showed no material detail gain over Balanced. The definition is
    # kept for reproducibility and for runs created with it.
    "High": PresetDefinition(
        "High", 2, "candidate_unvalidated",
        "Higher detail / higher resource use",
        "Candidate settings for a higher dense working resolution; benchmarking is pending.",
        _configuration(
            feature_extraction={"max_image_size": 3200, "max_num_features": 8192},
            dense={"max_image_size": 4096},
            patch_match={"max_image_size": 4096, "consistency_mode": "geometric"},
            fusion={"input_type": "geometric"},
        ),
        offered=False,
    ),
    "Custom": PresetDefinition(
        "Custom", PRESET_DEFINITION_VERSION, "user_defined",
        "Advanced control",
        "User-supplied values for ReconFrame's supported product-level settings.",
        None,
    ),
}


def list_presets() -> dict[str, Any]:
    return {
        "schema_version": PRESET_SCHEMA_VERSION,
        "presets": [definition.metadata() for definition in PRESETS.values() if definition.offered],
        "default": "Balanced",
    }


def resolve_preset(name: str, custom_configuration: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        definition = PRESETS[name]
    except KeyError as error:
        raise ConfigurationError(f"Unknown quality preset: {name}") from error
    if name == "Custom":
        if custom_configuration is None:
            raise ConfigurationError("Custom preset requires a complete configuration")
        requested = deepcopy(custom_configuration)
    else:
        if custom_configuration is not None:
            raise ConfigurationError("Custom configuration is only accepted with the Custom preset")
        requested = deepcopy(definition.configuration)
    config = config_from_dict(requested)
    return {
        "preset": definition.metadata(),
        "configuration": config,
        "requested_configuration": reconstruction_config_dict(config),
        "resolved_configuration": reconstruction_config_dict(config, resolved=True),
    }


def resolve_preset_for_new_run(name: str, custom_configuration: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve a preset for a new reconstruction; presets that are not offered are refused, not substituted."""
    definition = PRESETS.get(name)
    if definition is not None and not definition.offered:
        raise ConfigurationError(
            f"The {name} preset is not offered for new reconstructions in this release. "
            "Choose Fast or Balanced, or enter the settings explicitly with Custom."
        )
    selection = resolve_preset(name, custom_configuration)
    selection["configuration"].validate_fusion_input()
    return selection


def validate_custom_configuration(value: dict[str, Any]) -> dict[str, Any]:
    return resolve_preset_for_new_run("Custom", value)
