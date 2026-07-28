"""Controlled exact-erf GELU and SiLU Hermite comparison."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

try:
    from .activation_spec import resolve_activation
    from .evaluation_metrics import json_finite
    from .gen_activation_params import generate_lut
    from .hermite_batch_evaluator import CircuitFaithfulHermiteEvaluator
    from .matched_study_protocol import canonical_json_bytes
    from .zk_activation_config import validate_activation_config
except ImportError:
    from activation_spec import resolve_activation
    from evaluation_metrics import json_finite
    from gen_activation_params import generate_lut
    from hermite_batch_evaluator import CircuitFaithfulHermiteEvaluator
    from matched_study_protocol import canonical_json_bytes
    from zk_activation_config import validate_activation_config


ACTIVATIONS = ("gelu_erf", "silu")


def _csv_dict_writer(handle, *, fieldnames):
    return csv.DictWriter(
        handle,
        fieldnames=fieldnames,
        lineterminator="\n",
    )


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_bytes(canonical_json_bytes(value))


def _activation_values(name: str, values: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(np.asarray(values, dtype=np.float64))
    if name == "silu":
        output = tensor * torch.sigmoid(tensor)
    elif name == "gelu_erf":
        output = 0.5 * tensor * (
            1.0 + torch.erf(tensor / math.sqrt(2.0))
        )
    else:
        raise ValueError(f"unsupported controlled activation: {name}")
    return output.numpy()


def _activation_derivatives(
    name: str,
    values: np.ndarray,
) -> np.ndarray:
    tensor = torch.from_numpy(np.asarray(values, dtype=np.float64))
    if name == "silu":
        sigmoid = torch.sigmoid(tensor)
        output = sigmoid + tensor * sigmoid * (1.0 - sigmoid)
    elif name == "gelu_erf":
        cdf = 0.5 * (1.0 + torch.erf(tensor / math.sqrt(2.0)))
        pdf = torch.exp(-0.5 * tensor**2) / math.sqrt(2.0 * math.pi)
        output = cdf + tensor * pdf
    else:
        raise ValueError(f"unsupported controlled activation: {name}")
    return output.numpy()


def _floating_hermite(
    name: str,
    values: np.ndarray,
    *,
    low: float,
    high: float,
    budget: int,
) -> np.ndarray:
    step = (high - low) / budget
    indices = np.floor((values - low) / step).astype(np.int64)
    indices = np.clip(indices, 0, budget - 1)
    left = low + indices * step
    right = left + step
    t = (values - left) / step
    left_values = _activation_values(name, left)
    right_values = _activation_values(name, right)
    left_slopes = _activation_derivatives(name, left)
    right_slopes = _activation_derivatives(name, right)
    h00 = 2.0 * t**3 - 3.0 * t**2 + 1.0
    h10 = t**3 - 2.0 * t**2 + t
    h01 = -2.0 * t**3 + 3.0 * t**2
    h11 = t**3 - t**2
    return (
        h00 * left_values
        + h10 * step * left_slopes
        + h01 * right_values
        + h11 * step * right_slopes
    )


def _error_summary(
    candidate: np.ndarray,
    reference: np.ndarray,
    values: np.ndarray,
) -> dict[str, Any]:
    candidate_array = np.asarray(candidate, dtype=np.float64).reshape(-1)
    reference_array = np.asarray(reference, dtype=np.float64).reshape(-1)
    error = candidate_array - reference_array
    absolute = np.abs(error)
    squared = error**2
    reference_squared = reference_array**2
    candidate_squared = candidate_array**2
    reference_norm = float(np.sum(reference_squared))
    denominator = math.sqrt(
        reference_norm * float(np.sum(candidate_squared))
    )
    maximum_index = int(np.argmax(absolute))
    return {
        "count": int(error.size),
        "signed_mean": float(np.mean(error)),
        "mean_abs": float(np.mean(absolute)),
        "median_abs": float(np.median(absolute)),
        "max_abs": float(absolute[maximum_index]),
        "max_abs_input": float(np.asarray(values).reshape(-1)[maximum_index]),
        "rmse": float(np.sqrt(np.mean(squared))),
        "reference_rms": float(np.sqrt(np.mean(reference_squared))),
        "p95_abs": float(np.percentile(absolute, 95)),
        "p99_abs": float(np.percentile(absolute, 99)),
        "p999_abs": float(np.percentile(absolute, 99.9)),
        "relative_l2": (
            math.sqrt(float(np.sum(squared)) / reference_norm)
            if reference_norm
            else (0.0 if not np.any(error) else float("inf"))
        ),
        "cosine_similarity": (
            float(np.sum(candidate_array * reference_array)) / denominator
            if denominator
            else (1.0 if not np.any(error) else 0.0)
        ),
    }


def _error_by_input_bin(
    candidate: np.ndarray,
    reference: np.ndarray,
    values: np.ndarray,
    *,
    low: float,
    high: float,
    bin_count: int = 64,
) -> list[dict[str, Any]]:
    inputs = np.asarray(values, dtype=np.float64).reshape(-1)
    errors = (
        np.asarray(candidate, dtype=np.float64).reshape(-1)
        - np.asarray(reference, dtype=np.float64).reshape(-1)
    )
    edges = np.linspace(low, high, num=bin_count + 1)
    indices = np.clip(np.digitize(inputs, edges[1:-1]), 0, bin_count - 1)
    rows = []
    for index in range(bin_count):
        selected = errors[indices == index]
        rows.append(
            {
                "bin_index": index,
                "input_low": float(edges[index]),
                "input_high": float(edges[index + 1]),
                "count": int(selected.size),
                "signed_mean": (
                    float(np.mean(selected)) if selected.size else 0.0
                ),
                "rmse": (
                    float(np.sqrt(np.mean(selected**2)))
                    if selected.size
                    else 0.0
                ),
                "max_abs": (
                    float(np.max(np.abs(selected)))
                    if selected.size
                    else 0.0
                ),
            }
        )
    return rows


def _config(
    arm_dir: Path,
    activation: str,
    budget: int,
    low: int,
    high: int,
) -> dict[str, Any]:
    width = high - low
    scale_in = budget**2 // width
    return validate_activation_config(
        {
            "schema_version": "zk-activation-config-v1",
            "experiment_id": (
                f"controlled-{activation}-budget{budget}"
            ),
            "activation": "gelu" if activation == "gelu_erf" else "silu",
            "target_activation": activation,
            "approximation": "cubic_hermite",
            "budget": budget,
            "layout": "packed4",
            "input_range": [low, high],
            "scale_in": scale_in,
            "scale_step": budget,
            "scale_coeff": budget**2,
            "bias": -low * scale_in,
            "lut_path": str(arm_dir / "lut.json"),
            "witness_path": str(arm_dir / "witness.json"),
            "input_path": str(arm_dir / "input.npy"),
            "approximation_metadata_path": str(
                arm_dir / "approximation_metadata.json"
            ),
        }
    )


def run_controlled_activation_comparison(
    protocol: dict[str, Any],
    identity: str,
    output_dir: Path,
) -> None:
    settings = protocol["controlled_activation"]
    low, high = map(int, settings["domain"])
    grid_points = int(settings["grid_points"])
    root = output_dir / "controlled_activation"
    root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "schema_version": "controlled-activation-comparison-v1",
        "protocol_sha256": identity,
        "domain": [low, high],
        "grid_points": grid_points,
        "activations": {},
    }
    comparison_rows: list[dict[str, Any]] = []
    minimum_scale_in = min(
        int(budget) ** 2 // (high - low)
        for budget in protocol["budgets"]
    )
    circuit_safe_high = high - 1.0 / minimum_scale_in
    dense = np.linspace(
        low,
        circuit_safe_high,
        num=grid_points,
        endpoint=True,
        dtype=np.float64,
    ).astype(np.float32)
    summary["shared_grid"] = {
        "minimum": float(dense[0]),
        "maximum": float(dense[-1]),
        "circuit_safe_upper_bound_reason": (
            "largest shared FP32 value that cannot round to the open "
            "right endpoint under the coarsest scale_in"
        ),
    }
    for activation in ACTIVATIONS:
        activation_summary: dict[str, Any] = {"budgets": {}}
        for budget in protocol["budgets"]:
            generation_started = time.perf_counter()
            arm_dir = root / activation / f"budget{budget}"
            arm_dir.mkdir(parents=True, exist_ok=True)
            config = _config(arm_dir, activation, budget, low, high)
            activation_spec = resolve_activation(activation, config)
            lut = generate_lut(config, activation_spec)
            config_bytes = canonical_json_bytes(config)
            lut_bytes = canonical_json_bytes(lut)
            (arm_dir / "config.json").write_bytes(config_bytes)
            (arm_dir / "lut.json").write_bytes(lut_bytes)
            lut_generation_seconds = (
                time.perf_counter() - generation_started
            )
            interval_left = np.linspace(
                low,
                high,
                num=budget,
                endpoint=False,
                dtype=np.float64,
            ).astype(np.float32)
            values = np.concatenate((dense, interval_left))
            exact = _activation_values(
                activation,
                values.astype(np.float64),
            )
            floating = _floating_hermite(
                activation,
                values.astype(np.float64),
                low=low,
                high=high,
                budget=budget,
            )
            circuit = CircuitFaithfulHermiteEvaluator(
                config,
                lut,
            ).evaluate_numpy(values)
            errors = {
                "interpolation": _error_summary(
                    floating,
                    exact,
                    values,
                ),
                "fixed_point": _error_summary(
                    circuit,
                    floating,
                    values,
                ),
                "total": _error_summary(
                    circuit,
                    exact,
                    values,
                ),
            }
            error_by_input_bin = {
                "interpolation": _error_by_input_bin(
                    floating,
                    exact,
                    values,
                    low=low,
                    high=high,
                ),
                "fixed_point": _error_by_input_bin(
                    circuit,
                    floating,
                    values,
                    low=low,
                    high=high,
                ),
                "total": _error_by_input_bin(
                    circuit,
                    exact,
                    values,
                    low=low,
                    high=high,
                ),
            }
            arm = {
                "activation": activation,
                "budget": int(budget),
                "domain": [low, high],
                "sample_count": int(values.size),
                "scale_in": int(config["scale_in"]),
                "scale_step": int(config["scale_step"]),
                "scale_coeff": int(config["scale_coeff"]),
                "bias": int(config["bias"]),
                "config_sha256": _sha256_bytes(config_bytes),
                "lut_sha256": _sha256_bytes(lut_bytes),
                "generation_seconds": lut_generation_seconds,
                "errors": errors,
                "error_by_input_bin": error_by_input_bin,
            }
            json_finite(arm)
            _write_json(arm_dir / "summary.json", arm)
            activation_summary["budgets"][str(budget)] = arm
            comparison_rows.append(
                {
                    "activation": activation,
                    "budget": budget,
                    "total_rmse": errors["total"]["rmse"],
                    "total_max_abs": errors["total"]["max_abs"],
                    "interpolation_rmse": errors["interpolation"]["rmse"],
                    "fixed_point_rmse": errors["fixed_point"]["rmse"],
                    "signed_mean": errors["total"]["signed_mean"],
                }
            )
        summary["activations"][activation] = activation_summary
    json_finite(summary)
    _write_json(root / "summary.json", summary)
    with (root / "comparison.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = _csv_dict_writer(
            handle,
            fieldnames=list(comparison_rows[0]),
        )
        writer.writeheader()
        writer.writerows(comparison_rows)
