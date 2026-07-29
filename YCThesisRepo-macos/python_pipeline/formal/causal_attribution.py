"""Token/layer causal attribution for circuit-faithful activation changes."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Callable, Iterable, Sequence

import numpy as np


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _cell_key(row: dict[str, Any]) -> str:
    return f"{row['model']}|{row['corpus']}"


def select_causal_attribution_cohort(
    records: Iterable[dict[str, Any]],
    *,
    budget: int,
    per_stratum: int,
    near_zero_delta_nll: float,
) -> dict[str, Any]:
    """Select deterministic signed drivers, counter-drivers, and controls."""

    if per_stratum <= 0:
        raise ValueError("per_stratum must be positive")
    if near_zero_delta_nll < 0:
        raise ValueError("near_zero_delta_nll must be non-negative")
    rows = [
        dict(row)
        for row in records
        if int(row["budget"]) == int(budget)
    ]
    if not rows:
        raise ValueError("cohort source has no records for the budget")
    rows.sort(
        key=lambda row: (
            str(row["model"]),
            str(row["corpus"]),
            int(row["sample_index"]),
        )
    )
    source_hash = hashlib.sha256(_canonical_bytes(rows)).hexdigest()
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if not math.isfinite(float(row["delta_nll"])):
            raise ValueError("cohort source contains non-finite delta_nll")
        labels = int(
            row["label_count"]
            if "label_count" in row
            else row["sequence_length"] - 1
        )
        if labels <= 0:
            raise ValueError("cohort source label_count must be positive")
        groups.setdefault(_cell_key(row), []).append(
            {
                **row,
                "_contribution": float(row["delta_nll"]) * labels,
            }
        )

    cells: dict[str, Any] = {}
    for key, group in sorted(groups.items()):
        net = float(sum(row["_contribution"] for row in group))
        direction_value = 1.0 if net >= 0 else -1.0
        population_direction = (
            "positive" if net > 0 else "negative" if net < 0 else "zero"
        )
        chosen: set[int] = set()
        selected: list[dict[str, Any]] = []

        def take(
            stratum: str,
            candidates: Sequence[dict[str, Any]],
        ) -> None:
            count = sum(
                row["stratum"] == stratum for row in selected
            )
            if count >= per_stratum:
                return
            for row in candidates:
                sample_index = int(row["sample_index"])
                if sample_index in chosen:
                    continue
                selected.append(
                    {
                        "sample_index": sample_index,
                        "stratum": stratum,
                        "delta_nll": float(row["delta_nll"]),
                        "label_count": int(
                            row["label_count"]
                            if "label_count" in row
                            else row["sequence_length"] - 1
                        ),
                        "token_weighted_contribution": float(
                            row["_contribution"]
                        ),
                    }
                )
                chosen.add(sample_index)
                count += 1
                if count == per_stratum:
                    break

        directional = sorted(
            (
                row
                for row in group
                if direction_value * row["_contribution"] > 0
            ),
            key=lambda row: (
                -direction_value * row["_contribution"],
                int(row["sample_index"]),
            ),
        )
        counter = sorted(
            (
                row
                for row in group
                if direction_value * row["_contribution"] < 0
            ),
            key=lambda row: (
                direction_value * row["_contribution"],
                int(row["sample_index"]),
            ),
        )
        near_zero = sorted(
            group,
            key=lambda row: (
                abs(float(row["delta_nll"])),
                int(row["sample_index"]),
            ),
        )
        near_zero_threshold = [
            row
            for row in near_zero
            if abs(float(row["delta_nll"])) <= near_zero_delta_nll
        ]
        take("direction_driver", directional)
        take("counter_driver", counter)
        control_exclusions = set(chosen)
        near_zero_selection_pool = [
            row
            for row in near_zero_threshold
            if int(row["sample_index"]) not in control_exclusions
        ]
        near_zero_basis = "absolute delta-NLL threshold"
        take("near_zero", near_zero_selection_pool)
        if sum(row["stratum"] == "near_zero" for row in selected) < per_stratum:
            near_zero_selection_pool = [
                row
                for row in near_zero
                if int(row["sample_index"]) not in control_exclusions
            ]
            near_zero_basis = "absolute delta-NLL ranking fallback"
            take("near_zero", near_zero_selection_pool)

        stratum_counts = {
            stratum: sum(
                row["stratum"] == stratum for row in selected
            )
            for stratum in (
                "direction_driver",
                "counter_driver",
                "near_zero",
            )
        }
        incomplete = {
            stratum: count
            for stratum, count in stratum_counts.items()
            if count != per_stratum
        }
        if incomplete:
            raise ValueError(
                f"cohort stratum contract unsatisfied for {key}: "
                f"expected {per_stratum} per stratum, got {incomplete}"
            )

        cells[key] = {
            "population_record_count": len(group),
            "population_token_weighted_delta_nll_sum": net,
            "population_direction": population_direction,
            "population_strata": {
                "direction_driver": {
                    "candidate_count": len(directional),
                    "token_weighted_signed_mass": float(
                        sum(row["_contribution"] for row in directional)
                    ),
                    "basis": "same sign as population aggregate",
                },
                "counter_driver": {
                    "candidate_count": len(counter),
                    "token_weighted_signed_mass": float(
                        sum(row["_contribution"] for row in counter)
                    ),
                    "basis": "opposite sign to population aggregate",
                },
                "near_zero": {
                    "candidate_count": len(near_zero_threshold),
                    "token_weighted_signed_mass": float(
                        sum(
                            row["_contribution"]
                            for row in near_zero_threshold
                        )
                    ),
                    "basis": "strict absolute delta-NLL threshold",
                    "selection_pool_candidate_count": len(
                        near_zero_selection_pool
                    ),
                    "selection_pool_token_weighted_signed_mass": float(
                        sum(
                            row["_contribution"]
                            for row in near_zero_selection_pool
                        )
                    ),
                    "selection_pool_basis": near_zero_basis,
                    "selection_pool_excludes_selected_drivers": True,
                },
            },
            "selected": selected,
            "stratum_counts": stratum_counts,
        }
    return {
        "schema_version": "causal-attribution-cohort-v2",
        "budget": int(budget),
        "per_stratum": int(per_stratum),
        "near_zero_delta_nll": float(near_zero_delta_nll),
        "selection_rule": (
            "largest token-weighted contributors in the population "
            "direction; largest counter-direction contributors; then "
            "smallest absolute delta-NLL controls with stable sample-index "
            "tie breaking"
        ),
        "interpretation": (
            "purposive mechanistic cohort; not a population estimator"
        ),
        "source_records_sha256": source_hash,
        "cells": cells,
    }


def ordered_layer_attribution(
    forward_losses: Sequence[Sequence[float]],
    reverse_losses: Sequence[Sequence[float]],
    *,
    endpoint_atol: float = 1e-7,
    endpoint_rtol: float = 1e-7,
    completeness_atol: float = 1e-7,
) -> dict[str, Any]:
    """Convert two exact-to-Hermite ordered paths into layer attributions."""

    forward = np.asarray(forward_losses, dtype=np.float64)
    reverse = np.asarray(reverse_losses, dtype=np.float64)
    if (
        forward.ndim != 2
        or reverse.ndim != 2
        or forward.shape != reverse.shape
        or forward.shape[0] < 2
        or forward.shape[1] < 1
    ):
        raise ValueError(
            "ordered loss paths must have matching [layers+1, tokens] shape"
        )
    if not np.isfinite(forward).all() or not np.isfinite(reverse).all():
        raise ValueError("ordered loss paths contain non-finite values")
    if not np.allclose(
        forward[0],
        reverse[0],
        atol=endpoint_atol,
        rtol=endpoint_rtol,
    ) or not np.allclose(
        forward[-1],
        reverse[-1],
        atol=endpoint_atol,
        rtol=endpoint_rtol,
    ):
        raise ValueError("forward and reverse path endpoints differ")

    forward_increments = np.diff(forward, axis=0)
    layer_count = forward.shape[0] - 1
    reverse_increments = np.empty_like(forward_increments)
    reverse_steps = np.diff(reverse, axis=0)
    for step in range(layer_count):
        layer = layer_count - step - 1
        reverse_increments[layer] = reverse_steps[step]
    mean = 0.5 * (forward_increments + reverse_increments)
    endpoint_delta = 0.5 * (
        (forward[-1] - forward[0]) + (reverse[-1] - reverse[0])
    )
    residual = np.sum(mean, axis=0) - endpoint_delta
    maximum_residual = float(np.max(np.abs(residual)))
    scale = max(1.0, float(np.max(np.abs(endpoint_delta))))
    if maximum_residual > completeness_atol * scale:
        raise ValueError("layer attribution completeness check failed")
    return {
        "method": "bidirectional ordered layer attribution",
        "forward": forward_increments.tolist(),
        "reverse": reverse_increments.tolist(),
        "mean": mean.tolist(),
        "order_disagreement": np.abs(
            forward_increments - reverse_increments
        ).tolist(),
        "endpoint_delta": endpoint_delta.tolist(),
        "completeness_residual": residual.tolist(),
        "maximum_completeness_residual": maximum_residual,
    }


def _token_losses(logits, input_ids):
    import torch.nn.functional as functional

    if logits.ndim != 3 or input_ids.ndim != 2:
        raise ValueError("causal LM logits/input_ids have invalid rank")
    if logits.shape[0] != 1 or input_ids.shape[0] != 1:
        raise ValueError("ordered attribution currently requires batch size 1")
    if input_ids.shape[1] < 2:
        raise ValueError("sample has fewer than two tokens")
    return functional.cross_entropy(
        logits[:, :-1, :].reshape(-1, logits.shape[-1]),
        input_ids[:, 1:].reshape(-1),
        reduction="none",
    ).detach().to(device="cpu", dtype=logits.dtype)


def collect_ordered_token_loss_paths(
    model,
    encoded: dict[str, Any],
    *,
    activation_modules: Sequence[Any],
    exact_activation: Callable[[Any], Any],
    hermite_activation: Callable[[Any], Any],
) -> dict[str, Any]:
    """Run exact-to-Hermite layer paths and return per-token losses."""

    import torch

    modules = list(activation_modules)
    if not modules:
        raise ValueError("attribution needs at least one activation layer")
    if "input_ids" not in encoded:
        raise ValueError("encoded sample is missing input_ids")
    patched_layers: set[int] = set()
    handles = []
    for layer_index, module in enumerate(modules):

        def hook(index: int):
            def replace(_module, inputs, _output):
                values = inputs[0]
                return (
                    hermite_activation(values)
                    if index in patched_layers
                    else exact_activation(values)
                )

            return replace

        handles.append(module.register_forward_hook(hook(layer_index)))

    def run(layer_set: set[int]) -> list[float]:
        patched_layers.clear()
        patched_layers.update(layer_set)
        with torch.inference_mode():
            logits = model(**encoded, use_cache=False).logits
        return [
            float(value)
            for value in _token_losses(
                logits, encoded["input_ids"]
            ).tolist()
        ]

    try:
        forward = [run(set())]
        selected: set[int] = set()
        for layer in range(len(modules)):
            selected.add(layer)
            forward.append(run(selected))
        reverse = [forward[0]]
        selected = set()
        for layer in reversed(range(len(modules))):
            selected.add(layer)
            if len(selected) == len(modules):
                reverse.append(forward[-1])
            else:
                reverse.append(run(selected))
    finally:
        for handle in handles:
            handle.remove()

    attribution = ordered_layer_attribution(forward, reverse)
    forward_layer_sets = [
        list(range(step)) for step in range(len(modules) + 1)
    ]
    reverse_layer_sets = [
        list(range(len(modules) - step, len(modules)))
        for step in range(len(modules) + 1)
    ]
    return {
        "schema_version": "ordered-token-loss-paths-v2",
        "layer_count": len(modules),
        "forward_layer_sets": forward_layer_sets,
        "reverse_layer_sets": reverse_layer_sets,
        "label_token_ids": [
            int(value)
            for value in encoded["input_ids"][0, 1:]
            .detach()
            .to("cpu")
            .tolist()
        ],
        "baseline_token_nll": forward[0],
        "all_layer_token_nll": forward[-1],
        "forward_losses": forward,
        "reverse_losses": reverse,
        "attribution": attribution,
    }


def _region_for_layer(layer: int, layer_count: int) -> str:
    position = (layer + 0.5) / layer_count
    if position < 1.0 / 3.0:
        return "early"
    if position < 2.0 / 3.0:
        return "middle"
    return "late"


def summarize_causal_attribution(
    records: Iterable[dict[str, Any]],
    population_anchors: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate provenance-bound causal records without replacing anchors."""

    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(_cell_key(record), []).append(record)
    if not groups:
        raise ValueError("causal attribution summary needs records")
    cells = {}
    for key, group in sorted(groups.items()):
        if key not in population_anchors:
            raise ValueError(f"missing Population Direction Anchor for {key}")
        layer_counts = {len(row["attribution"]["mean"]) for row in group}
        if len(layer_counts) != 1:
            raise ValueError(f"mixed layer counts in {key}")
        layer_count = layer_counts.pop()
        layer_sums = np.zeros(layer_count, dtype=np.float64)
        disagreement_sums = np.zeros(layer_count, dtype=np.float64)
        token_rows = []
        deltas = []
        maximum_residual = 0.0
        maximum_source_mismatch = 0.0
        for row in group:
            mean = np.asarray(
                row["attribution"]["mean"], dtype=np.float64
            )
            disagreement = np.asarray(
                row["attribution"]["order_disagreement"],
                dtype=np.float64,
            )
            baseline = np.asarray(
                row["baseline_token_nll"], dtype=np.float64
            )
            all_layer = np.asarray(
                row["all_layer_token_nll"], dtype=np.float64
            )
            if (
                mean.shape != (layer_count, baseline.size)
                or disagreement.shape != mean.shape
                or all_layer.shape != baseline.shape
            ):
                raise ValueError(f"invalid token/layer shapes in {key}")
            delta = all_layer - baseline
            source_delta = float(row["selection"]["delta_nll"])
            source_mismatch = abs(float(np.mean(delta)) - source_delta)
            maximum_source_mismatch = max(
                maximum_source_mismatch, source_mismatch
            )
            if source_mismatch > 2e-6:
                raise ValueError(
                    f"source delta NLL does not match endpoint in {key}"
                )
            residual = np.sum(mean, axis=0) - delta
            local_max = float(np.max(np.abs(residual)))
            maximum_residual = max(maximum_residual, local_max)
            if local_max > 1e-6:
                raise ValueError(f"attribution completeness failed in {key}")
            layer_sums += np.sum(mean, axis=1)
            disagreement_sums += np.sum(disagreement, axis=1)
            deltas.extend(float(value) for value in delta)
            for token_index, value in enumerate(delta):
                token_rows.append(
                    {
                        "sample_id": row["sample_id"],
                        "sample_index": int(row["sample_index"]),
                        "token_position": token_index + 1,
                        "token_id": int(
                            row["label_token_ids"][token_index]
                        ),
                        "token": row["label_tokens"][token_index],
                        "baseline_nll": float(baseline[token_index]),
                        "delta_nll": float(value),
                        "top_layer": int(
                            np.argmax(np.abs(mean[:, token_index]))
                        ),
                        "top_layer_contribution": float(
                            mean[
                                np.argmax(
                                    np.abs(mean[:, token_index])
                                ),
                                token_index,
                            ]
                        ),
                    }
                )
        delta_array = np.asarray(deltas, dtype=np.float64)
        token_count = int(delta_array.size)
        positive_mass = float(
            np.sum(delta_array[delta_array > 0])
        )
        negative_mass = float(
            np.sum(delta_array[delta_array < 0])
        )
        absolute_mass = float(np.sum(np.abs(delta_array)))
        net = float(np.sum(delta_array))
        layer_mean = layer_sums / token_count
        layer_disagreement_mean = disagreement_sums / token_count
        regions = {
            region: float(
                sum(
                    layer_mean[layer]
                    for layer in range(layer_count)
                    if _region_for_layer(layer, layer_count) == region
                )
            )
            for region in ("early", "middle", "late")
        }
        cells[key] = {
            "population_anchor": population_anchors[key],
            "cohort_interpretation": (
                "purposive mechanistic cohort; not a population estimator"
            ),
            "sample_count": len(group),
            "token_count": token_count,
            "cohort_mean_delta_nll": net / token_count,
            "cohort_direction": (
                "positive" if net > 0 else "negative" if net < 0 else "zero"
            ),
            "positive_token_fraction": float(
                np.mean(delta_array > 0)
            ),
            "negative_token_fraction": float(
                np.mean(delta_array < 0)
            ),
            "positive_signed_mass": positive_mass,
            "negative_signed_mass": negative_mass,
            "absolute_signed_mass": absolute_mass,
            "cancellation_ratio": (
                1.0 - abs(net) / absolute_mass if absolute_mass else 0.0
            ),
            "layer_contribution_mean": layer_mean.tolist(),
            "layer_order_disagreement_mean": (
                layer_disagreement_mean.tolist()
            ),
            "layer_regions": regions,
            "top_layers_by_absolute_mean": [
                {
                    "layer": int(layer),
                    "mean_contribution": float(layer_mean[layer]),
                    "mean_order_disagreement": float(
                        layer_disagreement_mean[layer]
                    ),
                }
                for layer in sorted(
                    range(layer_count),
                    key=lambda index: (
                        -abs(layer_mean[index]),
                        index,
                    ),
                )[:5]
            ],
            "top_tokens_by_absolute_delta_nll": sorted(
                token_rows,
                key=lambda row: (
                    -abs(row["delta_nll"]),
                    row["sample_index"],
                    row["token_position"],
                ),
            )[:20],
            "maximum_completeness_residual": maximum_residual,
            "maximum_source_delta_nll_mismatch": (
                maximum_source_mismatch
            ),
        }
    return {
        "schema_version": "corpus-conditioned-causal-attribution-v1",
        "method": "bidirectional ordered layer attribution",
        "cells": cells,
    }


def _percent(value: float) -> str:
    return f"{100.0 * value:+.6f}%"


def _scientific(value: float) -> str:
    return f"{value:+.6e}"


def _markdown_token(value: Any) -> str:
    return (
        str(value)
        .replace("`", "&#96;")
        .replace("|", "\\|")
        .replace("\n", " ")
    )


def render_causal_attribution_report(
    summary: dict[str, Any],
    cohort: dict[str, Any],
) -> str:
    """Render a Traditional Chinese report directly from accepted summary."""

    cells = summary["cells"]
    direction_mismatches = []
    for key, cell in sorted(cells.items()):
        relative_change = float(
            cell["population_anchor"]["relative_perplexity_change"]
        )
        anchor_direction = (
            "positive"
            if relative_change > 0
            else "negative"
            if relative_change < 0
            else "zero"
        )
        if cell["cohort_direction"] != anchor_direction:
            direction_mismatches.append(key)
    if direction_mismatches:
        direction_result = (
            f"{len(cells) - len(direction_mismatches)}/{len(cells)} 個 "
            "mechanistic cohort 重現 Population Direction Anchor；未重現的 "
            f"cells 為 {', '.join(direction_mismatches)}。此不利結果保留為 "
            "purposive cohort 的 selection limitation，不改寫 selection "
            "protocol。"
        )
    else:
        direction_result = (
            f"{len(cells)} 個 mechanistic cohort 的 signed direction 全部"
            "重現既有完整語料 Population Direction Anchor。"
        )
    lines = [
        "# Corpus-conditioned token/layer causal attribution study",
        "",
        "## 一頁結論",
        "",
        "本研究固定 Hermite-LUT budget 512、checkpoint、tokenizer、"
        "corpus input 與 FP32 numerical path，只把指定 transformer layers "
        "的 exact activation evaluator 切換成 circuit-faithful Hermite "
        "evaluator。每個 next-token NLL 以 input→output 與 output→input "
        "兩條 telescoping intervention paths 分解；主要結果是兩路平均的 "
        "**Bidirectional Ordered Layer Attribution**，不是 exact Shapley。",
        "",
        direction_result + "在這個 outcome-stratified cohort 中，結果"
        "支持的機制不是「某 corpus 的 "
        "activation error 比較大」，而是：**activation-dependent signed "
        "approximation error 經過 architecture-conditioned MLP path 後，"
        "與 corpus-specific token loss sensitivity 交互作用；正負 token "
        "effects 大量抵銷，少數 layer/token signed mass 決定最後方向。**",
        "",
        "在被選出的 LLaMA-2 examples 中，符號差異主要集中在 early "
        "layers：LAMBADA 的 early contribution 為負；WikiText-2 與 PTB "
        "為正。被選出的 GPT-2 examples 雖然 layer pattern 不相同，但 "
        "middle/late 或跨區域的負向 mass 最終都大於正向 mass。",
        "",
        "負 ΔPPL 只表示 directional bias，**不是 pretrained model 改善**。",
        "",
        "## Population Direction Anchors 與 causal cohort",
        "",
        "| Model／Corpus | Anchor N | Anchor device | "
        "Full-corpus relative ΔPPL | "
        "Cohort mean ΔNLL | Cohort direction | Direction match |",
        "|---|---:|---|---:|---:|:---:|:---:|",
    ]
    for key, cell in sorted(cells.items()):
        anchor = cell["population_anchor"]
        anchor_direction = (
            "positive"
            if float(anchor["relative_perplexity_change"]) > 0
            else "negative"
            if float(anchor["relative_perplexity_change"]) < 0
            else "zero"
        )
        lines.append(
            f"| {key} | {int(anchor['sample_count'])} | "
            f"{anchor.get('source_device', 'unknown')} | "
            f"{_percent(float(anchor['relative_perplexity_change']))} | "
            f"{_scientific(float(cell['cohort_mean_delta_nll']))} | "
            f"{cell['cohort_direction']} | "
            f"{'yes' if cell['cohort_direction'] == anchor_direction else 'no'} |"
        )
    lines.extend(
        [
            "",
            f"每個 model × corpus cell 固定選取 "
            f"{int(cohort.get('per_stratum', 0))} 個 direction drivers、"
            f"{int(cohort.get('per_stratum', 0))} 個 counter-drivers 與 "
            f"{int(cohort.get('per_stratum', 0))} 個 near-zero controls。"
            "這是 purposive Causal Attribution Cohort，只用於 mechanism "
            "diagnosis，不替代 full-corpus estimator。",
            "",
            "### Population-level identification boundary",
            "",
            "Full-corpus 符號由各 cell 的完整 evaluation Population "
            "Direction Anchor 確立；layer attribution 則只在依 outcome "
            "strata 挑選的 6 個 "
            "examples 上執行。因此下列 layer/token 結果是可重現各方向的"
            "局部因果機制例證，**不能估計 full-corpus layer shares，也不能"
            "單獨證明 early layers 決定 population aggregate**。要識別後者"
            "仍需 outcome-independent representative sampling 或 full-"
            "corpus interventions。",
            "",
            "### Cohort coverage 與 population signed mass",
            "",
            "| Model／Corpus | Direction candidates／mass | "
            "Counter candidates／mass | Strict near-zero／mass | "
            "Control selection pool／mass／basis |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key, cohort_cell in sorted(cohort["cells"].items()):
        strata = cohort_cell["population_strata"]
        direction = strata["direction_driver"]
        counter = strata["counter_driver"]
        near_zero = strata["near_zero"]
        lines.append(
            f"| {key} | {int(direction['candidate_count'])}／"
            f"{_scientific(float(direction['token_weighted_signed_mass']))} | "
            f"{int(counter['candidate_count'])}／"
            f"{_scientific(float(counter['token_weighted_signed_mass']))} | "
            f"{int(near_zero['candidate_count'])}／"
            f"{_scientific(float(near_zero['token_weighted_signed_mass']))} | "
            f"{int(near_zero['selection_pool_candidate_count'])}／"
            f"{_scientific(float(near_zero['selection_pool_token_weighted_signed_mass']))}"
            f"／{near_zero['selection_pool_basis']} |"
        )
    lines.extend(
        [
            "",
            "## Layer-region causal decomposition",
            "",
            "| Model／Corpus | Early | Middle | Late | Cancellation | "
            "正 ΔNLL tokens | 負 ΔNLL tokens |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key, cell in sorted(cells.items()):
        regions = cell["layer_regions"]
        lines.append(
            f"| {key} | {_scientific(float(regions['early']))} | "
            f"{_scientific(float(regions['middle']))} | "
            f"{_scientific(float(regions['late']))} | "
            f"{100.0 * float(cell['cancellation_ratio']):.1f}% | "
            f"{100.0 * float(cell['positive_token_fraction']):.1f}% | "
            f"{100.0 * float(cell['negative_token_fraction']):.1f}% |"
        )
    lines.extend(
        [
            "",
            "Cancellation 定義為 `1 − |net signed mass| / absolute signed "
            "mass`。高 cancellation 表示 aggregate sign 是兩側大幅抵銷後"
            "的餘額，不代表大多數 tokens 都往同一方向。",
            "",
            "## 直接回答研究問題",
            "",
        ]
    )
    required = {
        "llama2|lambada1000",
        "llama2|wikitext2",
        "llama2|ptb1000",
        "gpt2|lambada1000",
        "gpt2|wikitext2",
        "gpt2|ptb1000",
    }
    if required.issubset(cells):
        llama_lambada = cells["llama2|lambada1000"]
        llama_wiki = cells["llama2|wikitext2"]
        llama_ptb = cells["llama2|ptb1000"]
        lines.extend(
            [
                "### 為什麼 LLaMA-2／SiLU／SwiGLU 的 LAMBADA 為負？",
                "",
                "在 purposive cohort 中，LAMBADA 的 early／middle／late "
                "contributions 分別為 "
                f"`{_scientific(llama_lambada['layer_regions']['early'])}`、"
                f"`{_scientific(llama_lambada['layer_regions']['middle'])}`、"
                f"`{_scientific(llama_lambada['layer_regions']['late'])}`。"
                "early negative mass 壓過 middle 的正向抵銷；其中 layer 1 "
                f"的 mean contribution 是 "
                f"`{_scientific(llama_lambada['layer_contribution_mean'][1])}`。"
                "因此 cohort 的負方向是早期 SiLU/SwiGLU perturbations "
                "對這批 token losses 的淨結果，不是 local activation RMSE "
                "本身的符號；這不識別 full-corpus 的 layer share。",
                "",
                "### 為什麼 LLaMA-2 的 WikiText-2 與 PTB 為正？",
                "",
                "在 purposive cohort 中，WikiText-2 的 early contribution "
                "為 "
                f"`{_scientific(llama_wiki['layer_regions']['early'])}`，"
                "大於 middle 的負向抵銷；layers 2 與 0 是主要正向 layers。"
                "PTB 更集中：early contribution 為 "
                f"`{_scientific(llama_ptb['layer_regions']['early'])}`，"
                f"layer 0 單層 mean contribution 為 "
                f"`{_scientific(llama_ptb['layer_contribution_mean'][0])}`，"
                "幾乎決定 cohort 的正向 signed mass。這是 token-specific "
                "loss sensitivity 經 early SwiGLU path 放大的局部例證，"
                "不是 population-wide layer estimator。",
                "",
                "### 為什麼 GPT-2／GELU 三個 corpora 都為負？",
                "",
                "GPT-2 的 selected examples 不是三個 corpus 都由同一層"
                "造成。LAMBADA 的 early 與 middle 都為負、late 略正；"
                "PTB 三個 regions 都為負；"
                "WikiText-2 的 early 為正，但 middle 與 late 的負向總和"
                "反超。共同點是 exact-erf GELU→Hermite perturbation 經各自 "
                "token-loss responses 後，負向 layer mass 最終都略占上風。"
                "這說明『GPT-2 都負』是三個 cancellation outcomes 的共同"
                "終點，不是一個 corpus-independent constant bias；"
                "full-corpus 貢獻比例仍未由這個 cohort 識別。",
                "",
                "### GPT-2 與 LLaMA-2 為何會不同？",
                "",
                "GPT-2 的 GELU error 經一般 MLP projection 傳播；LLaMA-2 "
                "的 SiLU error 先與 corpus-conditioned up branch 逐元素相乘，"
                "再經 down projection。相同量級的 local error 因而會取得"
                "不同符號與 gain。先前 activation-error／ΔNLL Spearman "
                "接近零，只否定單一 magnitude explanation；本次 layer "
                "intervention 則在 selected examples 中把差異定位到 early "
                "SwiGLU layers 與特定 next-token losses。",
            ]
        )
    lines.extend(
        [
            "",
            "## Top layer effects 與 order interaction",
            "",
            "| Model／Corpus | Layer | Mean contribution | "
            "Mean forward/reverse disagreement |",
            "|---|---:|---:|---:|",
        ]
    )
    for key, cell in sorted(cells.items()):
        for row in cell["top_layers_by_absolute_mean"][:3]:
            lines.append(
                f"| {key} | {int(row['layer'])} | "
                f"{_scientific(float(row['mean_contribution']))} | "
                f"{float(row['mean_order_disagreement']):.6e} |"
            )
    lines.extend(
        [
            "",
            "多個 layers 的 forward/reverse disagreement 大於其平均 "
            "contribution，表示 layer interactions 很強。endpoint causal "
            "effect 與 telescoping completeness 是精確的；分配到單一 layer "
            "的數值則依 intervention order 而變，因此只報兩路平均並保留"
            " disagreement，不作 order-free layer claim。",
            "",
            "## 最大 token effects（cohort 內）",
            "",
            "| Model／Corpus | Token | ΔNLL | Top layer |",
            "|---|---|---:|---:|",
        ]
    )
    for key, cell in sorted(cells.items()):
        for row in cell["top_tokens_by_absolute_delta_nll"][:3]:
            lines.append(
                f"| {key} | `{_markdown_token(row['token'])}` | "
                f"{_scientific(float(row['delta_nll']))} | "
                f"{int(row['top_layer'])} |"
            )
    lines.extend(
        [
            "",
            "這些 token 是 purposive driver/counter-driver cohort 中的例子，"
            "不可解讀為 vocabulary-wide lexical effects。",
            "",
            "## Validity checks",
            "",
            "| Model／Corpus | Max attribution residual | "
            "Max source ΔNLL mismatch |",
            "|---|---:|---:|",
        ]
    )
    for key, cell in sorted(cells.items()):
        lines.append(
            f"| {key} | "
            f"{float(cell['maximum_completeness_residual']):.3e} | "
            f"{float(cell['maximum_source_delta_nll_mismatch']):.3e} |"
        )
    lines.extend(
        [
            "",
            "- attribution residual 驗證每個 token 的 layers 加總精確回到 "
            "all-layer endpoint。",
            "- source mismatch 驗證 causal runner 的 all-layer endpoint "
            "重現 cohort selection 所依據的 formal signed record。",
            "- Population anchors 的既有 device 是混合的：GPT-2 全為 CPU；"
            "LLaMA WikiText-2／LAMBADA 為 MPS、PTB 為 CPU。本研究逐 cell "
            "匹配 source device。LLaMA 的 WikiText-2 與 LAMBADA 同為 MPS "
            "卻方向相反，因此 device 不是該 corpus sign flip 的充分解釋。",
            "",
            "## 限制",
            "",
            "- cohort 每格只有 drivers、counter-drivers、near-zero controls；"
            "它支持 mechanism diagnosis，不估計 full-corpus layer shares。",
            "- Bidirectional Ordered attribution 只平均兩個 layer orders，"
            "不是 exact Shapley。",
            "- corpus、model、tokenizer、activation 與 architecture 並未做"
            "完全 factorial randomization；跨模型結論仍是 "
            "architecture-conditioned。",
            "- 本研究沒有 source-token、attention-head、neuron 或 vocabulary-"
            "wide interventions。",
            "- negative ΔPPL 不代表 approximation 改善 pretrained model。",
            "",
            "## 重建",
            "",
            "```bash",
            ".venv/bin/python -m "
            "python_pipeline.formal.run_causal_attribution_study "
            "--workers 8",
            ".venv/bin/python -m "
            "python_pipeline.formal.run_causal_attribution_study "
            "--analyze-only --workers 8",
            ".venv/bin/python -m "
            "python_pipeline.formal.write_causal_attribution_report",
            "```",
            "",
            f"- records：{int(summary.get('record_count', 0))}",
            f"- recorded execution seconds："
            f"{float(summary.get('execution_seconds', 0.0)):.3f}",
            f"- protocol SHA-256：`{summary.get('protocol_sha256', 'n/a')}`",
            f"- run identity SHA-256："
            f"`{summary.get('run_identity_sha256', 'n/a')}`",
        ]
    )
    return "\n".join(lines) + "\n"
