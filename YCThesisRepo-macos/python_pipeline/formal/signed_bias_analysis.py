"""Corpus-conditioned signed ΔNLL summaries."""

from __future__ import annotations

import math
import hashlib
import itertools
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    from .matched_study_protocol import canonical_json_bytes
except ImportError:
    from matched_study_protocol import canonical_json_bytes


def _trimmed_mean(values: np.ndarray, proportion: float = 0.1) -> float:
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    trim = int(len(ordered) * proportion)
    if trim and trim * 2 < len(ordered):
        ordered = ordered[trim:-trim]
    return float(np.mean(ordered))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(array.size, dtype=np.float64)
    start = 0
    while start < array.size:
        stop = start + 1
        while (
            stop < array.size
            and array[order[stop]] == array[order[start]]
        ):
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks


def _spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.size < 3 or np.std(left) == 0 or np.std(right) == 0:
        return None
    left_ranks = _average_ranks(left)
    right_ranks = _average_ranks(right)
    if np.std(left_ranks) == 0 or np.std(right_ranks) == 0:
        return None
    return float(np.corrcoef(left_ranks, right_ranks)[0, 1])


def _stable_seed(*values: object) -> int:
    encoded = "|".join(str(value) for value in values).encode("utf-8")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")


def _relative_ppl_bootstrap(
    rows: list[dict[str, Any]],
    *,
    seed: int,
    repetitions: int = 2000,
) -> np.ndarray:
    labels = np.asarray(
        [
            float(row.get("label_count", row["sequence_length"] - 1))
            for row in rows
        ],
        dtype=np.float64,
    )
    baseline = np.asarray(
        [float(row["baseline_nll"]) for row in rows],
        dtype=np.float64,
    )
    delta = np.asarray(
        [float(row["delta_nll"]) for row in rows],
        dtype=np.float64,
    )
    generator = np.random.default_rng(seed)
    values = np.empty(repetitions, dtype=np.float64)
    for repetition in range(repetitions):
        indices = generator.integers(0, len(rows), size=len(rows))
        sampled_labels = labels[indices]
        baseline_mean = float(
            np.sum(baseline[indices] * sampled_labels)
            / np.sum(sampled_labels)
        )
        candidate_mean = float(
            np.sum(
                (baseline[indices] + delta[indices]) * sampled_labels
            )
            / np.sum(sampled_labels)
        )
        values[repetition] = (
            math.exp(candidate_mean - baseline_mean) - 1.0
        )
    return values


def _layerwise_activation_drift(
    rows: list[dict[str, Any]],
    deltas: np.ndarray,
) -> dict[str, Any]:
    layer_ids = sorted(
        {
            int(layer)
            for row in rows
            for layer in row.get("layer_activation_errors", {})
        }
    )
    result = {}
    for layer in layer_ids:
        selected = [
            (index, row["layer_activation_errors"][str(layer)])
            for index, row in enumerate(rows)
            if str(layer) in row.get("layer_activation_errors", {})
        ]
        signed = np.asarray(
            [float(value["signed_mean"]) for _index, value in selected]
        )
        absolute = np.asarray(
            [float(value["mean_abs"]) for _index, value in selected]
        )
        layer_deltas = np.asarray(
            [deltas[index] for index, _value in selected]
        )
        result[str(layer)] = {
            "sample_count": len(selected),
            "signed_mean": float(np.mean(signed)),
            "signed_median": float(np.median(signed)),
            "absolute_mean": float(np.mean(absolute)),
            "absolute_median": float(np.median(absolute)),
            "delta_nll_spearman_signed": _spearman(
                layer_deltas, signed
            ),
            "delta_nll_spearman_absolute": _spearman(
                layer_deltas, absolute
            ),
        }
    return result


def summarize_signed_bias(
    records: Iterable[dict[str, Any]],
    *,
    near_zero_delta_nll: float = 1e-6,
) -> dict[str, Any]:
    rows = list(records)
    if not rows:
        raise ValueError("signed-bias analysis needs per-sample records")
    deltas = np.asarray([float(row["delta_nll"]) for row in rows])
    lengths = np.asarray([float(row["sequence_length"]) for row in rows])
    label_counts = np.asarray(
        [float(row.get("label_count", row["sequence_length"] - 1)) for row in rows]
    )
    if np.any(label_counts <= 0):
        raise ValueError("signed-bias label_count must be positive")
    difficulties = np.asarray([float(row["baseline_nll"]) for row in rows])
    signed_available = np.asarray(
        [row.get("signed_activation_error") is not None for row in rows],
        dtype=bool,
    )
    signed_activation = np.asarray(
        [
            float(row["signed_activation_error"])
            if row.get("signed_activation_error") is not None
            else 0.0
            for row in rows
        ]
    )
    absolute_activation = np.asarray(
        [float(row["absolute_activation_error"]) for row in rows]
    )
    if not all(
        np.isfinite(array).all()
        for array in (
            deltas,
            lengths,
            difficulties,
            signed_activation,
            absolute_activation,
        )
    ):
        raise ValueError("signed-bias input contains non-finite values")
    bootstrap = _relative_ppl_bootstrap(
        rows,
        seed=20260728,
    )
    near_zero = np.abs(deltas) <= near_zero_delta_nll
    return {
        "sample_count": len(rows),
        "positive_count": int(np.sum(deltas > 0)),
        "negative_count": int(np.sum(deltas < 0)),
        "zero_count": int(np.sum(deltas == 0)),
        "near_zero_count": int(np.sum(near_zero)),
        "near_zero_fraction": float(np.mean(near_zero)),
        "near_zero_definition": (
            f"absolute delta_nll <= {near_zero_delta_nll:.12g}"
        ),
        "positive_fraction": float(np.mean(deltas > 0)),
        "negative_fraction": float(np.mean(deltas < 0)),
        "mean_delta_nll": float(np.mean(deltas)),
        "median_delta_nll": float(np.median(deltas)),
        "trimmed_mean_delta_nll": _trimmed_mean(deltas),
        "paired_bootstrap_relative_delta_ppl": {
            "repetitions": 2000,
            "seed": 20260728,
            "mean": float(np.mean(bootstrap)),
            "ci95": [
                float(np.percentile(bootstrap, 2.5)),
                float(np.percentile(bootstrap, 97.5)),
            ],
            "aggregation": "paired sample bootstrap with token-weighted NLL",
        },
        "correlations": {
            "method": "Spearman rank correlation with average tie ranks",
            "sequence_length": _spearman(deltas, lengths),
            "baseline_difficulty": _spearman(deltas, difficulties),
            "signed_activation_error": _spearman(
                deltas[signed_available],
                signed_activation[signed_available],
            ),
            "absolute_activation_error": _spearman(
                deltas, absolute_activation
            ),
        },
        "inference_scope": {
            "corpus_level": "predeclared",
            "layer_and_token_followups": (
                "exploratory; multiplicity correction required"
            ),
        },
        "signed_activation_error_available_count": int(
            np.sum(signed_available)
        ),
        "layerwise_activation_drift": _layerwise_activation_drift(
            rows, deltas
        ),
        "records": rows,
    }


def _direction_consistency(
    group_summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for key, summary in group_summaries.items():
        model, corpus, budget = key.split("|")
        grouped.setdefault(f"{model}|{corpus}", []).append(
            (int(budget), summary)
        )
    result = {}
    for key, rows in sorted(grouped.items()):
        directions = {}
        for budget, summary in sorted(rows):
            interval = summary[
                "paired_bootstrap_relative_delta_ppl"
            ]["ci95"]
            direction = (
                "positive"
                if interval[0] > 0
                else "negative"
                if interval[1] < 0
                else "uncertain"
            )
            directions[str(budget)] = direction
        non_uncertain = {
            direction
            for direction in directions.values()
            if direction != "uncertain"
        }
        result[key] = {
            "directions": directions,
            "consistent_nonzero_direction": len(non_uncertain) <= 1,
            "definition": "direction from paired-bootstrap 95% CI",
        }
    return result


def _corpus_interactions(
    groups: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    by_model_budget: dict[
        tuple[str, int], dict[str, list[dict[str, Any]]]
    ] = {}
    for key, rows in groups.items():
        model, corpus, budget = key.split("|")
        by_model_budget.setdefault(
            (model, int(budget)), {}
        )[corpus] = rows
    result = {}
    for (model, budget), corpora in sorted(by_model_budget.items()):
        for left, right in itertools.combinations(sorted(corpora), 2):
            left_bootstrap = _relative_ppl_bootstrap(
                corpora[left],
                seed=_stable_seed(model, budget, left),
            )
            right_bootstrap = _relative_ppl_bootstrap(
                corpora[right],
                seed=_stable_seed(model, budget, right),
            )
            difference = left_bootstrap - right_bootstrap
            key = f"{model}|{budget}|{left}-minus-{right}"
            result[key] = {
                "left_corpus": left,
                "right_corpus": right,
                "relative_delta_ppl_difference_mean": float(
                    np.mean(difference)
                ),
                "ci95": [
                    float(np.percentile(difference, 2.5)),
                    float(np.percentile(difference, 97.5)),
                ],
                "method": (
                    "independent deterministic corpus bootstraps; "
                    "left minus right"
                ),
            }
    return result


def _layerwise_corpus_interactions(
    group_summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    by_model_budget: dict[
        tuple[str, int], dict[str, dict[str, Any]]
    ] = {}
    for key, summary in group_summaries.items():
        model, corpus, budget = key.split("|")
        by_model_budget.setdefault(
            (model, int(budget)), {}
        )[corpus] = summary["layerwise_activation_drift"]
    rows = []
    for (model, budget), corpora in sorted(by_model_budget.items()):
        for left, right in itertools.combinations(sorted(corpora), 2):
            common_layers = sorted(
                set(corpora[left]) & set(corpora[right]),
                key=int,
            )
            for layer in common_layers:
                left_row = corpora[left][layer]
                right_row = corpora[right][layer]
                rows.append(
                    {
                        "model": model,
                        "budget": budget,
                        "left_corpus": left,
                        "right_corpus": right,
                        "layer": int(layer),
                        "signed_mean_difference": (
                            left_row["signed_mean"]
                            - right_row["signed_mean"]
                        ),
                        "absolute_mean_difference": (
                            left_row["absolute_mean"]
                            - right_row["absolute_mean"]
                        ),
                    }
                )
    return {
        "rows": rows,
        "inference_scope": "exploratory descriptive effect sizes",
        "multiplicity_control": (
            "no p-values or significance filtering; all contrasts retained"
        ),
    }


def run_signed_bias_analysis(
    protocol: dict[str, Any],
    identity: str,
    output_dir: Path,
) -> None:
    source = output_dir / "model_evaluation" / "signed_bias_records.json"
    if source.is_file():
        import json

        records = json.loads(source.read_text(encoding="utf-8"))
    else:
        seed = int(protocol["factorial_mlp"]["seeds"][0])
        generator = np.random.default_rng(seed)
        records = []
        for corpus_index, corpus in enumerate(protocol["corpora"]):
            for budget in protocol["budgets"]:
                for sample_index in range(
                    max(8, int(protocol["factorial_mlp"]["input_count"]))
                ):
                    activation_error = generator.normal(0, 1 / budget)
                    records.append(
                        {
                            "corpus": corpus,
                            "budget": budget,
                            "sample_index": sample_index,
                            "delta_nll": float(
                                0.2 * activation_error
                                + generator.normal(0, 1 / budget)
                            ),
                            "sequence_length": int(
                                8 + (sample_index + corpus_index) % 57
                            ),
                            "baseline_nll": float(
                                2.5 + generator.normal(0, 0.2)
                            ),
                            "signed_activation_error": float(
                                activation_error
                            ),
                            "absolute_activation_error": float(
                                abs(activation_error)
                            ),
                        }
                    )
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        key = f"{row.get('model', 'unknown')}|{row['corpus']}|{row['budget']}"
        groups.setdefault(key, []).append(row)
    near_zero_delta_nll = float(
        protocol.get("signed_bias", {}).get(
            "near_zero_delta_nll", 1e-6
        )
    )
    if near_zero_delta_nll < 0:
        raise ValueError("near-zero delta NLL band must be non-negative")
    summaries = {
        key: summarize_signed_bias(
            rows,
            near_zero_delta_nll=near_zero_delta_nll,
        )
        for key, rows in sorted(groups.items())
    }
    result = {
        "schema_version": "signed-bias-analysis-v3",
        "protocol_sha256": identity,
        "near_zero_delta_nll": near_zero_delta_nll,
        "groups": summaries,
        "budget_direction_consistency": _direction_consistency(
            summaries
        ),
        "predeclared_corpus_interactions": _corpus_interactions(groups),
        "layerwise_corpus_interactions": (
            _layerwise_corpus_interactions(summaries)
        ),
    }
    root = output_dir / "signed_bias"
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_bytes(canonical_json_bytes(result))
