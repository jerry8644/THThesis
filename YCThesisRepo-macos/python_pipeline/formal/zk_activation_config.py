"""Load and validate fixed-point activation experiment configurations."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

try:
    from .activation_spec import resolve_activation
except ImportError:
    from activation_spec import resolve_activation


DEFAULT_CONFIG_PATH = Path("zk_wsl_project/zk_gelu_config.json")
UINT64_MAX = 2**64 - 1
REQUIRED_ARTIFACT_PATHS = ("lut_path", "witness_path")
CANONICAL_ARTIFACT_PATHS = ("input_path", "approximation_metadata_path")


def _positive_int(config: dict[str, Any], key: str) -> int:
    try:
        value = int(config[key])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{key} must be a positive integer") from error
    if value <= 0 or isinstance(config[key], float) and not config[key].is_integer():
        raise ValueError(f"{key} must be a positive integer")
    if value > UINT64_MAX:
        raise ValueError(f"{key} exceeds the unsigned 64-bit limit")
    return value


def _is_power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


def _canonical_activation_id(config: dict[str, Any]) -> str:
    target = config.get("target_activation")
    activation = config.get("activation")
    activation_name = (
        str(activation).strip().lower()
        if activation is not None
        else None
    )
    # Old smoke configs used the ambiguous bare name "gelu". The historical
    # generator implemented the tanh approximation, so retain that meaning
    # only when no explicit canonical target is present.
    if target is None and activation_name == "gelu":
        requested = "gelu_tanh"
    else:
        requested = target or activation
    resolved = resolve_activation(requested, config).id

    if activation is not None and activation_name != "gelu":
        activation_id = resolve_activation(activation, config).id
        if activation_id != resolved:
            raise ValueError(
                "activation and target_activation identify different activations"
            )
    if activation_name == "gelu" and not resolved.startswith(
        "gelu_"
    ):
        raise ValueError(
            "activation and target_activation identify different activations"
        )
    return resolved


def validate_activation_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return a normalized config or raise ValueError for unsafe ambiguity."""

    if not isinstance(config, dict):
        raise ValueError("Activation config must be a JSON object")
    normalized = dict(config)

    activation_id = _canonical_activation_id(normalized)
    normalized["target_activation"] = activation_id
    normalized["activation"] = (
        "gelu" if activation_id.startswith("gelu_") else activation_id
    )

    if normalized.get("approximation") != "cubic_hermite":
        raise ValueError("approximation must be cubic_hermite")

    try:
        low, high = map(float, normalized["input_range"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("input_range must contain [low, high]") from error
    if not math.isfinite(low) or not math.isfinite(high) or low >= high:
        raise ValueError("input_range must contain finite low < high")
    if not math.isclose(low, -high, rel_tol=0.0, abs_tol=0.0):
        raise ValueError("input_range must be symmetric around zero")
    radius = abs(high)
    if not radius.is_integer() or not _is_power_of_two(int(radius)):
        raise ValueError(
            "input_range radius must be an integer power of two"
        )
    normalized["input_range"] = [-int(radius), int(radius)]

    scale_in = _positive_int(normalized, "scale_in")
    scale_step = _positive_int(normalized, "scale_step")
    scale_coeff = _positive_int(normalized, "scale_coeff")
    bias = _positive_int(normalized, "bias")

    width = int(radius) * 2
    numerator = width * scale_in
    if numerator % scale_step:
        raise ValueError(
            "scale_step/scale_in must divide the input range exactly"
        )
    inferred_budget = numerator // scale_step
    if "budget" in normalized:
        budget = _positive_int(normalized, "budget")
        if budget != inferred_budget:
            raise ValueError(
                "budget conflicts with input_range, scale_in, and scale_step"
            )
    else:
        budget = inferred_budget
    if not _is_power_of_two(budget):
        raise ValueError("budget must be a power of two")

    expected_scale_in_numerator = budget**2
    if expected_scale_in_numerator % width:
        raise ValueError("budget^2/input width must be an exact integer")
    expected_scale_in = expected_scale_in_numerator // width
    expected_values = {
        "scale_in": expected_scale_in,
        "scale_step": budget,
        "scale_coeff": budget**2,
        "bias": int(radius) * expected_scale_in,
    }
    actual_values = {
        "scale_in": scale_in,
        "scale_step": scale_step,
        "scale_coeff": scale_coeff,
        "bias": bias,
    }
    for key, expected in expected_values.items():
        if actual_values[key] != expected:
            raise ValueError(
                f"{key}={actual_values[key]} violates the canonical "
                f"scale equation; expected {expected}"
            )

    if scale_step**4 > UINT64_MAX:
        raise ValueError(
            "scale_step^4 exceeds the unsigned 64-bit arithmetic bound"
        )
    for key in REQUIRED_ARTIFACT_PATHS:
        if not isinstance(normalized.get(key), str) or not normalized[key]:
            raise ValueError(f"{key} must be a non-empty path string")
    canonical_schema = (
        normalized.get("schema_version") == "zk-activation-config-v1"
    )
    for key in CANONICAL_ARTIFACT_PATHS:
        value = normalized.get(key)
        if canonical_schema and (not isinstance(value, str) or not value):
            raise ValueError(f"{key} must be a non-empty path string")
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError(f"{key} must be a non-empty path string")

    layout = normalized.get("layout", "packed4")
    if layout != "packed4":
        raise ValueError("layout must be packed4")

    normalized["budget"] = budget
    normalized["layout"] = layout
    normalized["packed_slots"] = 4
    normalized["domain_width"] = width
    normalized["step_size"] = scale_step / scale_in
    return normalized


def load_zk_activation_config(path=None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8-sig") as handle:
        return validate_activation_config(json.load(handle))


def get_int(config, rust_name, python_name=None):
    key = python_name or rust_name
    return int(config[key])


def get_float(config, key):
    return float(config[key])


def input_range(config):
    low, high = config["input_range"]
    return float(low), float(high)
