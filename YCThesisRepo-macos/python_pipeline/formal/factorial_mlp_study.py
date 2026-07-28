"""Deterministic four-arm activation × gating propagation experiment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

try:
    from .hermite_batch_evaluator import CircuitFaithfulHermiteEvaluator
    from .matched_study_protocol import canonical_json_bytes
except ImportError:
    from hermite_batch_evaluator import CircuitFaithfulHermiteEvaluator
    from matched_study_protocol import canonical_json_bytes


ARMS = ("gelu_mlp", "silu_mlp", "geglu", "swiglu")
DESIGNS = ("parameter_matched", "width_matched")
INPUT_SCALES = (0.5, 1.0, 2.0)
HIDDEN_WIDTH = 768
UNGATED_WIDTH = 3072
GATED_PARAMETER_MATCHED_WIDTH = 2048


def _exact(name: str, values: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(np.asarray(values, dtype=np.float64))
    if name == "gelu":
        return F.gelu(tensor, approximate="none").numpy()
    if name == "silu":
        return F.silu(tensor).numpy()
    raise ValueError(name)


def _metrics(candidate: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    error = np.asarray(candidate, dtype=np.float64) - np.asarray(
        reference, dtype=np.float64
    )
    reference_norm = float(np.sum(np.asarray(reference, dtype=np.float64) ** 2))
    squared = float(np.sum(error**2))
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "relative_l2": float(np.sqrt(squared / reference_norm)) if reference_norm else 0.0,
        "signed_mean": float(np.mean(error)),
    }


def evaluate_factorial_seed(
    *,
    seed: int,
    input_count: int,
    input_scale: float,
    design: str,
    evaluators: dict[str, Any],
) -> list[dict[str, Any]]:
    generator = np.random.default_rng(seed)
    widths = {
        "gelu_mlp": UNGATED_WIDTH,
        "silu_mlp": UNGATED_WIDTH,
        "geglu": (
            GATED_PARAMETER_MATCHED_WIDTH
            if design == "parameter_matched"
            else UNGATED_WIDTH
        ),
        "swiglu": (
            GATED_PARAMETER_MATCHED_WIDTH
            if design == "parameter_matched"
            else UNGATED_WIDTH
        ),
    }
    maximum_width = max(widths.values())
    inputs = generator.normal(
        0.0,
        input_scale,
        size=(input_count, HIDDEN_WIDTH),
    ).astype(np.float32)
    projection_scale = 1.0 / np.sqrt(HIDDEN_WIDTH)
    gate_projection = generator.normal(
        0.0,
        projection_scale,
        size=(HIDDEN_WIDTH, maximum_width),
    ).astype(np.float32)
    up_projection = generator.normal(
        0.0,
        projection_scale,
        size=(HIDDEN_WIDTH, maximum_width),
    ).astype(np.float32)
    gate_full = inputs @ gate_projection
    up_full = inputs @ up_projection
    down_full = generator.normal(
        0.0,
        1.0 / np.sqrt(maximum_width),
        size=(maximum_width, HIDDEN_WIDTH),
    ).astype(np.float32)
    rows = []
    for arm in ARMS:
        activation = "gelu" if arm in {"gelu_mlp", "geglu"} else "silu"
        gated = arm in {"geglu", "swiglu"}
        width = widths[arm]
        gate = gate_full[:, :width]
        up = up_full[:, :width]
        down_scale = np.float32(np.sqrt(maximum_width / width))
        down = np.asarray(
            down_full[:width] * down_scale,
            dtype=np.float32,
        )
        exact_activation = _exact(activation, gate)
        candidate_activation = evaluators[activation].evaluate_numpy(gate)
        exact_activation_downstream = exact_activation.astype(
            np.float32
        )
        candidate_activation_downstream = np.asarray(
            candidate_activation, dtype=np.float32
        )
        exact_intermediate = (
            exact_activation_downstream * up
            if gated
            else exact_activation_downstream
        )
        candidate_intermediate = (
            candidate_activation_downstream * up
            if gated
            else candidate_activation_downstream
        )
        exact_output = exact_intermediate @ down
        candidate_output = candidate_intermediate @ down
        local = _metrics(candidate_activation, exact_activation)
        output = _metrics(candidate_output, exact_output)
        rows.append(
            {
                "seed": seed,
                "design": design,
                "input_scale": input_scale,
                "arm": arm,
                "activation": activation,
                "gated": gated,
                "hidden_width": HIDDEN_WIDTH,
                "intermediate_width": width,
                "output_width": HIDDEN_WIDTH,
                "down_projection_shape": [width, HIDDEN_WIDTH],
                "down_projection_dtype": str(down.dtype),
                "exact_output_dtype": str(exact_output.dtype),
                "candidate_output_dtype": str(candidate_output.dtype),
                "downstream_arithmetic_dtype": "float32 for both branches",
                "approximate_parameter_count": int(
                    (3 if gated else 2) * HIDDEN_WIDTH * width
                ),
                "projection_initialization": (
                    "seed-paired shared Gaussian matrices; gate/up entries "
                    "have std=1/sqrt(hidden_width) and down entries have "
                    "std=1/sqrt(intermediate_width)"
                ),
                "local": local,
                "output": output,
                "output_to_local_relative_l2_ratio": (
                    output["relative_l2"] / local["relative_l2"]
                    if local["relative_l2"]
                    else 0.0
                ),
            }
        )
    return rows


def run_factorial_mlp_study(
    protocol: dict[str, Any],
    identity: str,
    output_dir: Path,
) -> None:
    controlled = output_dir / "controlled_activation"
    root = output_dir / "factorial_mlp"
    root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for budget in protocol["budgets"]:
        evaluators = {
            "gelu": CircuitFaithfulHermiteEvaluator.from_files(
                controlled / "gelu_erf" / f"budget{budget}" / "config.json"
            ),
            "silu": CircuitFaithfulHermiteEvaluator.from_files(
                controlled / "silu" / f"budget{budget}" / "config.json"
            ),
        }
        for seed in protocol["factorial_mlp"]["seeds"]:
            for design in DESIGNS:
                for scale in INPUT_SCALES:
                    for row in evaluate_factorial_seed(
                        seed=int(seed),
                        input_count=int(protocol["factorial_mlp"]["input_count"]),
                        input_scale=scale,
                        design=design,
                        evaluators=evaluators,
                    ):
                        records.append({"budget": int(budget), **row})
    by_cell: dict[str, dict[str, Any]] = {}
    for row in records:
        key = "|".join(
            (
                str(row["budget"]),
                row["design"],
                str(row["input_scale"]),
                row["arm"],
            )
        )
        by_cell.setdefault(key, {"values": []})["values"].append(
            row["output"]["relative_l2"]
        )
    cells = {}
    for key, cell in by_cell.items():
        values = np.asarray(cell["values"], dtype=np.float64)
        cells[key] = {
            "seed_count": int(values.size),
            "mean_relative_l2": float(np.mean(values)),
            "min_relative_l2": float(np.min(values)),
            "max_relative_l2": float(np.max(values)),
        }
    paired: dict[tuple[int, str, float, int], dict[str, float]] = {}
    for row in records:
        key = (
            int(row["budget"]),
            row["design"],
            float(row["input_scale"]),
            int(row["seed"]),
        )
        paired.setdefault(key, {})[row["arm"]] = float(
            row["output"]["relative_l2"]
        )
    contrast_values: dict[str, list[float]] = {}
    for (budget, design, scale, _seed), arms in paired.items():
        if set(arms) != set(ARMS):
            raise ValueError("factorial seed cell is incomplete")
        prefix = f"{budget}|{design}|{scale}"
        contrast_values.setdefault(
            prefix + "|activation_main", []
        ).append(
            0.5
            * (
                (arms["silu_mlp"] - arms["gelu_mlp"])
                + (arms["swiglu"] - arms["geglu"])
            )
        )
        contrast_values.setdefault(prefix + "|gating_main", []).append(
            0.5
            * (
                (arms["geglu"] - arms["gelu_mlp"])
                + (arms["swiglu"] - arms["silu_mlp"])
            )
        )
        contrast_values.setdefault(prefix + "|interaction", []).append(
            (arms["swiglu"] - arms["geglu"])
            - (arms["silu_mlp"] - arms["gelu_mlp"])
        )
    contrasts = {}
    for contrast_index, (key, raw_values) in enumerate(
        sorted(contrast_values.items())
    ):
        values = np.asarray(raw_values, dtype=np.float64)
        generator = np.random.default_rng(2026072800 + contrast_index)
        bootstrap_means = np.asarray(
            [
                np.mean(
                    values[
                        generator.integers(
                            0,
                            values.size,
                            size=values.size,
                        )
                    ]
                )
                for _ in range(5000)
            ],
            dtype=np.float64,
        )
        contrasts[key] = {
            "paired_seed_count": int(values.size),
            "mean_effect": float(np.mean(values)),
            "paired_mean_bootstrap_ci95": [
                float(np.percentile(bootstrap_means, 2.5)),
                float(np.percentile(bootstrap_means, 97.5)),
            ],
            "interval_method": (
                "paired-seed nonparametric bootstrap of the mean; "
                "5,000 repetitions"
            ),
        }
    for budget in protocol["budgets"]:
        for scale in INPUT_SCALES:
            for arm in ("geglu", "swiglu"):
                parameter = {
                    row["seed"]: row["output"]["relative_l2"]
                    for row in records
                    if row["budget"] == budget
                    and row["input_scale"] == scale
                    and row["design"] == "parameter_matched"
                    and row["arm"] == arm
                }
                width = {
                    row["seed"]: row["output"]["relative_l2"]
                    for row in records
                    if row["budget"] == budget
                    and row["input_scale"] == scale
                    and row["design"] == "width_matched"
                    and row["arm"] == arm
                }
                seeds = sorted(set(parameter) & set(width))
                values = np.asarray(
                    [width[seed] - parameter[seed] for seed in seeds],
                    dtype=np.float64,
                )
                generator = np.random.default_rng(
                    2026072900 + int(budget) + int(scale * 10)
                )
                bootstrap_means = np.asarray(
                    [
                        np.mean(
                            values[
                                generator.integers(
                                    0,
                                    values.size,
                                    size=values.size,
                                )
                            ]
                        )
                        for _ in range(5000)
                    ]
                )
                key = f"{budget}|{scale}|{arm}|matching_design"
                contrasts[key] = {
                    "paired_seed_count": len(seeds),
                    "mean_effect": float(np.mean(values)),
                    "paired_mean_bootstrap_ci95": [
                        float(np.percentile(bootstrap_means, 2.5)),
                        float(np.percentile(bootstrap_means, 97.5)),
                    ],
                    "interval_method": (
                        "paired-seed nonparametric bootstrap of the mean; "
                        "5,000 repetitions"
                    ),
                }
    summary = {
        "schema_version": "factorial-mlp-study-v1",
        "protocol_sha256": identity,
        "arms": list(ARMS),
        "designs": list(DESIGNS),
        "input_scales": list(INPUT_SCALES),
        "seed_count": len(protocol["factorial_mlp"]["seeds"]),
        "input_count_per_seed": int(protocol["factorial_mlp"]["input_count"]),
        "widths": {
            "hidden": HIDDEN_WIDTH,
            "ungated": UNGATED_WIDTH,
            "gated_parameter_matched": GATED_PARAMETER_MATCHED_WIDTH,
            "gated_width_matched": UNGATED_WIDTH,
        },
        "synthetic_inputs": {
            "distribution": "standard Gaussian",
            "projection_weights": (
                "independent Gaussian, variance 1/hidden_width"
            ),
            "down_projection": (
                "independent Gaussian, variance 1/intermediate_width"
            ),
        },
        "records": records,
        "cells": cells,
        "contrasts": contrasts,
        "interpretation": (
            "continuous paired effect sizes; no arbitrary 10% mechanism gate"
        ),
    }
    (root / "summary.json").write_bytes(canonical_json_bytes(summary))
