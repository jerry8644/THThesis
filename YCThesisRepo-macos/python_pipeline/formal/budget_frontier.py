"""Join approximation, behavior, mechanism, and proof costs by budget."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    from .matched_study_protocol import canonical_json_bytes
except ImportError:
    from matched_study_protocol import canonical_json_bytes


RELATIVE_PPL_INCREASE_LIMIT = 0.001
TOP1_AGREEMENT_MINIMUM = 0.99


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _passes_model_quality_gate(cell: dict[str, Any]) -> bool:
    """Apply the one-sided non-degradation gate to one model/corpus cell."""

    return (
        float(cell["relative_perplexity_change"])
        <= RELATIVE_PPL_INCREASE_LIMIT
        and float(cell["last_token_top1_agreement"])
        >= TOP1_AGREEMENT_MINIMUM
    )


def _boundary_relative_l2(
    cell: dict[str, Any],
    *names: str,
) -> float | None:
    boundaries = cell.get("boundaries", {})
    if not isinstance(boundaries, dict):
        return None
    for name in names:
        if name in boundaries:
            return float(boundaries[name]["relative_l2"])
    return None


def run_budget_frontier(
    protocol: dict[str, Any],
    identity: str,
    output_dir: Path,
) -> None:
    controlled = _load(
        output_dir / "controlled_activation" / "summary.json"
    )
    models = _load(output_dir / "model_evaluation" / "summary.json")
    proof = _load(output_dir / "proof_cost" / "summary.json")
    rows = []
    for budget in protocol["budgets"]:
        model_cells = [
            cell for cell in models["cells"] if cell["budget"] == budget
        ]
        passes = [_passes_model_quality_gate(cell) for cell in model_cells]
        model_pass_counts = {}
        for model in sorted({str(cell["model"]) for cell in model_cells}):
            selected = [
                cell for cell in model_cells if cell["model"] == model
            ]
            model_pass_counts[model] = {
                "passed": sum(
                    _passes_model_quality_gate(cell) for cell in selected
                ),
                "total": len(selected),
            }
        proof_gelu = proof["aggregates"][f"gelu_erf|{budget}"]
        proof_silu = proof["aggregates"][f"silu|{budget}"]
        propagation_values = [
            float(value)
            for cell in model_cells
            for value in cell.get("propagation_gains", {}).values()
        ]
        local_values = [
            value
            for cell in model_cells
            if (
                value := _boundary_relative_l2(
                    cell, "gelu_local", "silu_local"
                )
            )
            is not None
        ]
        mlp_values = [
            value
            for cell in model_cells
            if (
                value := _boundary_relative_l2(cell, "mlp_output")
            )
            is not None
        ]
        logits_values = [
            value
            for cell in model_cells
            if (value := _boundary_relative_l2(cell, "logits"))
            is not None
        ]
        gelu_lut = (
            output_dir
            / "controlled_activation/gelu_erf"
            / f"budget{budget}/lut.json"
        )
        silu_lut = (
            output_dir
            / "controlled_activation/silu"
            / f"budget{budget}/lut.json"
        )
        rows.append(
            {
                "budget": budget,
                "gelu_total_rmse": controlled["activations"]["gelu_erf"][
                    "budgets"
                ][str(budget)]["errors"]["total"]["rmse"],
                "silu_total_rmse": controlled["activations"]["silu"][
                    "budgets"
                ][str(budget)]["errors"]["total"]["rmse"],
                "all_model_cells_pass_stability_gate": bool(
                    passes and all(passes)
                ),
                "model_cell_count": len(model_cells),
                "passing_model_cell_count": sum(passes),
                "model_pass_counts": model_pass_counts,
                "maximum_relative_perplexity_increase": max(
                    0.0,
                    max(
                        float(cell["relative_perplexity_change"])
                        for cell in model_cells
                    ),
                ),
                "maximum_absolute_relative_perplexity_change": max(
                    abs(float(cell["relative_perplexity_change"]))
                    for cell in model_cells
                ),
                "minimum_last_token_top1_agreement": min(
                    float(cell["last_token_top1_agreement"])
                    for cell in model_cells
                ),
                "minimum_top10_overlap": min(
                    float(cell.get("mean_top10_overlap", 1.0))
                    for cell in model_cells
                ),
                "maximum_mean_kl_fp64": max(
                    float(cell.get("mean_kl_fp64", 0.0))
                    for cell in model_cells
                ),
                "maximum_local_relative_l2": (
                    max(local_values) if local_values else 0.0
                ),
                "maximum_mlp_output_relative_l2": (
                    max(mlp_values) if mlp_values else 0.0
                ),
                "maximum_logits_relative_l2": (
                    max(logits_values) if logits_values else 0.0
                ),
                "maximum_normalized_propagation_gain": max(
                    propagation_values
                )
                if propagation_values
                else None,
                "gelu_warm_prove_seconds": proof_gelu[
                    "warm_prove_median_seconds"
                ],
                "silu_warm_prove_seconds": proof_silu[
                    "warm_prove_median_seconds"
                ],
                "gelu_warm_verify_seconds": proof_gelu[
                    "warm_verify_median_seconds"
                ]
                if "warm_verify_median_seconds" in proof_gelu
                else 0.0,
                "silu_warm_verify_seconds": proof_silu.get(
                    "warm_verify_median_seconds", 0.0
                ),
                "gelu_warm_total_prover_seconds": proof_gelu.get(
                    "warm_total_prover_median_seconds",
                    proof_gelu["warm_prove_median_seconds"],
                ),
                "silu_warm_total_prover_seconds": proof_silu.get(
                    "warm_total_prover_median_seconds",
                    proof_silu["warm_prove_median_seconds"],
                ),
                "gelu_peak_rss_bytes": proof_gelu[
                    "warm_peak_rss_median_bytes"
                ],
                "silu_peak_rss_bytes": proof_silu[
                    "warm_peak_rss_median_bytes"
                ],
                "gelu_proof_bytes": proof_gelu["proof_bytes_median"],
                "silu_proof_bytes": proof_silu["proof_bytes_median"],
                "gelu_lut_bytes": (
                    gelu_lut.stat().st_size
                    if gelu_lut.is_file()
                    else 0
                ),
                "silu_lut_bytes": (
                    silu_lut.stat().st_size
                    if silu_lut.is_file()
                    else 0
                ),
                "gelu_params_bytes": proof_gelu[
                    "params_bytes_median"
                ]
                if "params_bytes_median" in proof_gelu
                else 0.0,
                "silu_params_bytes": proof_silu.get(
                    "params_bytes_median", 0.0
                ),
                "gelu_vk_bytes": proof_gelu.get(
                    "vk_bytes_median", 0.0
                ),
                "silu_vk_bytes": proof_silu.get(
                    "vk_bytes_median", 0.0
                ),
                "gelu_public_instances_bytes": proof_gelu.get(
                    "public_instances_bytes_median", 0.0
                ),
                "silu_public_instances_bytes": proof_silu.get(
                    "public_instances_bytes_median", 0.0
                ),
            }
        )
    for index, row in enumerate(rows):
        if index:
            previous = rows[index - 1]
            row["marginal_from_previous"] = {
                "gelu_rmse_reduction": (
                    previous["gelu_total_rmse"] - row["gelu_total_rmse"]
                ),
                "silu_rmse_reduction": (
                    previous["silu_total_rmse"] - row["silu_total_rmse"]
                ),
                "gelu_prove_seconds_increase": (
                    row["gelu_warm_prove_seconds"]
                    - previous["gelu_warm_prove_seconds"]
                ),
                "silu_prove_seconds_increase": (
                    row["silu_warm_prove_seconds"]
                    - previous["silu_warm_prove_seconds"]
                ),
                "gelu_peak_rss_bytes_change": (
                    row["gelu_peak_rss_bytes"]
                    - previous["gelu_peak_rss_bytes"]
                ),
                "silu_peak_rss_bytes_change": (
                    row["silu_peak_rss_bytes"]
                    - previous["silu_peak_rss_bytes"]
                ),
                "gelu_proof_bytes_change": (
                    row["gelu_proof_bytes"]
                    - previous["gelu_proof_bytes"]
                ),
                "silu_proof_bytes_change": (
                    row["silu_proof_bytes"]
                    - previous["silu_proof_bytes"]
                ),
                "maximum_absolute_relative_ppl_change_reduction": (
                    previous[
                        "maximum_absolute_relative_perplexity_change"
                    ]
                    - row[
                        "maximum_absolute_relative_perplexity_change"
                    ]
                ),
                "maximum_kl_reduction": (
                    previous["maximum_mean_kl_fp64"]
                    - row["maximum_mean_kl_fp64"]
                ),
                "maximum_local_relative_l2_reduction": (
                    previous["maximum_local_relative_l2"]
                    - row["maximum_local_relative_l2"]
                ),
                "maximum_mlp_relative_l2_reduction": (
                    previous["maximum_mlp_output_relative_l2"]
                    - row["maximum_mlp_output_relative_l2"]
                ),
                "maximum_logits_relative_l2_reduction": (
                    previous["maximum_logits_relative_l2"]
                    - row["maximum_logits_relative_l2"]
                ),
            }
    passing = [
        row["budget"]
        for row in rows
        if row["all_model_cells_pass_stability_gate"]
    ]
    pareto_dimensions = (
        "maximum_absolute_relative_perplexity_change",
        "maximum_mean_kl_fp64",
        "maximum_local_relative_l2",
        "maximum_mlp_output_relative_l2",
        "maximum_logits_relative_l2",
        "gelu_total_rmse",
        "silu_total_rmse",
        "gelu_warm_total_prover_seconds",
        "silu_warm_total_prover_seconds",
        "gelu_peak_rss_bytes",
        "silu_peak_rss_bytes",
        "gelu_lut_bytes",
        "silu_lut_bytes",
        "gelu_public_instances_bytes",
        "silu_public_instances_bytes",
        "gelu_proof_bytes",
        "silu_proof_bytes",
    )
    non_dominated = []
    for candidate in rows:
        dominated = False
        for other in rows:
            if other is candidate:
                continue
            no_worse = all(
                float(other[key]) <= float(candidate[key])
                for key in pareto_dimensions
            )
            strictly_better = any(
                float(other[key]) < float(candidate[key])
                for key in pareto_dimensions
            )
            if no_worse and strictly_better:
                dominated = True
                break
        candidate["pareto_non_dominated"] = not dominated
        if not dominated:
            non_dominated.append(candidate["budget"])
    cost_eligible = [
        row
        for row in rows
        if row["all_model_cells_pass_stability_gate"]
    ]
    lowest_cost = (
        min(
            cost_eligible,
            key=lambda row: (
                max(
                    row["gelu_warm_total_prover_seconds"],
                    row["silu_warm_total_prover_seconds"],
                ),
                max(
                    row["gelu_peak_rss_bytes"],
                    row["silu_peak_rss_bytes"],
                ),
            ),
        )["budget"]
        if cost_eligible
        else None
    )
    result = {
        "schema_version": "budget-transferability-v4",
        "protocol_sha256": identity,
        "model_quality_gate": {
            "relative_perplexity_change_maximum": (
                RELATIVE_PPL_INCREASE_LIMIT
            ),
            "last_token_top1_agreement_minimum": TOP1_AGREEMENT_MINIMUM,
            "relative_perplexity_change_is_signed": True,
            "negative_change_interpretation": (
                "passes the non-degradation gate but is not evidence "
                "that model quality improved"
            ),
        },
        "rows": rows,
        "recommendations": {
            "smallest_stable_budget": min(passing) if passing else None,
            "highest_fidelity_budget": max(protocol["budgets"]),
            "proof_storage_priority_budget": lowest_cost,
            "pareto_non_dominated_budgets": non_dominated,
            "pareto_dimensions": list(pareto_dimensions),
            "universal_winner": None,
        },
    }
    root = output_dir / "budget_frontier"
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_bytes(canonical_json_bytes(result))
