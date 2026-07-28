#!/usr/bin/env python3
"""Assemble and validate the final two-corpus evaluation result bundle."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

try:
    from .model_evaluation_results import (
        aggregate_records,
        load_records,
        sha256_file,
        write_artifact_manifest,
        write_json,
    )
    from .evaluation_manifests import load_manifest
    from .run_silu_proof_matrix import _validate_completed_proof
except ImportError:
    from model_evaluation_results import (
        aggregate_records,
        load_records,
        sha256_file,
        write_artifact_manifest,
        write_json,
    )
    from evaluation_manifests import load_manifest
    from run_silu_proof_matrix import _validate_completed_proof


EXPECTED_CORPORA = {
    "wikitext2": 2185,
    "lambada1000": 1000,
}
EXPECTED_BUDGETS = ("512", "8192", "32768")


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _validate_artifact_manifest(directory: Path) -> None:
    manifest = _load_json(directory / "artifacts.json")
    for artifact in manifest["artifacts"]:
        path = directory / artifact["path"]
        if not path.is_file():
            raise ValueError(f"missing artifact: {path}")
        if path.stat().st_size != int(artifact["size_bytes"]):
            raise ValueError(f"artifact size mismatch: {path}")
        if sha256_file(path) != artifact["sha256"]:
            raise ValueError(f"artifact hash mismatch: {path}")


def _validated_execution(summary: dict[str, Any]) -> dict[str, Any]:
    execution = summary.get("execution")
    if not isinstance(execution, dict):
        raise ValueError("corpus summary is missing execution metrics")
    wall_time = float(execution.get("wall_time_seconds", 0.0))
    peak_rss = int(execution.get("peak_rss", 0))
    if wall_time <= 0.0:
        raise ValueError("corpus wall time must be positive")
    if peak_rss <= 0:
        raise ValueError("corpus peak RSS must be positive")
    if execution.get("peak_rss_unit") != "bytes":
        raise ValueError("corpus peak RSS must be recorded in bytes")
    return {
        "wall_time_seconds": wall_time,
        "peak_rss_bytes": peak_rss,
    }


def _validate_recomputed_summary(
    observed: dict[str, Any],
    recomputed: dict[str, Any],
) -> None:
    observed_metrics = dict(observed)
    observed_metrics.pop("execution", None)
    if observed_metrics != recomputed:
        raise ValueError(
            "corpus summary does not match validated per-sample records"
        )


def _load_corpus_result(directory: Path) -> dict[str, Any]:
    _validate_artifact_manifest(directory)
    metadata = _load_json(directory / "run_metadata.json")
    summary = _load_json(directory / "summary.json")
    corpus = summary.get("corpus_id")
    if corpus not in EXPECTED_CORPORA:
        raise ValueError(f"unexpected corpus result: {corpus}")
    if int(summary.get("sample_count", -1)) != EXPECTED_CORPORA[corpus]:
        raise ValueError(
            f"{corpus} must contain {EXPECTED_CORPORA[corpus]} samples"
        )
    if tuple(summary.get("arms", {}).keys()) != EXPECTED_BUDGETS:
        raise ValueError(f"{corpus} has an incomplete budget matrix")
    execution = _validated_execution(summary)
    manifest = load_manifest(metadata["manifest_path"])
    records = load_records(
        directory / "samples.jsonl",
        experiment_sha256=metadata["experiment_sha256"],
        samples=manifest["samples"],
    )
    if len(records) != EXPECTED_CORPORA[corpus]:
        raise ValueError(f"{corpus} per-sample records are incomplete")
    _validate_recomputed_summary(
        summary,
        aggregate_records(records, metadata),
    )
    return {
        "directory": directory,
        "metadata": metadata,
        "summary": summary,
        "execution": execution,
    }


def _proof_costs(proof_matrix: dict[str, Any]) -> dict[str, dict[str, float]]:
    if proof_matrix.get("status") != "complete":
        raise ValueError("proof matrix is not complete")
    costs: dict[str, dict[str, float]] = {}
    for result in proof_matrix["results"]:
        if result.get("status") != "complete":
            raise ValueError("one proof budget is incomplete")
        if not result.get("mock_prover", {}).get("succeeded"):
            raise ValueError("one proof budget failed MockProver")
        if not result.get("production_proof", {}).get(
            "sanity_verification_succeeded"
        ):
            raise ValueError(
                "one proof budget failed prover sanity verification"
            )
        if not result.get("independent_verification", {}).get("succeeded"):
            raise ValueError(
                "one proof budget failed independent verification"
            )
        budget = str(result["budget"])
        timings = result["production_proof"]["timings_ms"]
        sizes = result["production_proof"]["sizes_bytes"]
        costs[budget] = {
            "proof_time_seconds": float(timings["proof_time_ms"]) / 1000.0,
            "total_prover_seconds": float(timings["total_time_ms"]) / 1000.0,
            "verify_seconds": float(
                result["independent_verification"]["verify_time_ms"]
            )
            / 1000.0,
            "proof_size_bytes": float(sizes["proof_size_bytes"]),
            "params_size_bytes": float(sizes["params_size_bytes"]),
            "vk_size_bytes": float(sizes["vk_size_bytes"]),
            "public_instances_size_bytes": float(
                sizes["public_instances_size_bytes"]
            ),
            "k": float(result["mock_prover"]["k"]),
        }
    if tuple(costs) != EXPECTED_BUDGETS:
        raise ValueError("proof matrix has an incomplete budget set")
    return costs


def _validate_proof_family_binding(
    family: dict[str, Any],
    family_sha256: str,
    proof_matrix: dict[str, Any],
) -> None:
    if proof_matrix.get("family_sha256") != family_sha256:
        raise ValueError(
            "proof matrix is not bound to the supplied evaluation family"
        )
    family_experiments = {
        str(experiment["budget"]): experiment
        for experiment in family.get("experiments", [])
    }
    proof_results = {
        str(result["budget"]): result
        for result in proof_matrix.get("results", [])
    }
    if tuple(family_experiments) != EXPECTED_BUDGETS:
        raise ValueError("evaluation family proof matrix is incomplete")
    if tuple(proof_results) != EXPECTED_BUDGETS:
        raise ValueError("proof result matrix is incomplete")
    for budget in EXPECTED_BUDGETS:
        experiment = family_experiments[budget]
        hashes = proof_results[budget].get("artifact_hashes", {})
        expected_hashes = {
            "config": experiment["config_sha256"],
            "lut": experiment["lut_sha256"],
            "witness": experiment["witness_sha256"],
        }
        observed_hashes = {
            name: hashes.get(name)
            for name in expected_hashes
        }
        if observed_hashes != expected_hashes:
            raise ValueError(
                f"proof budget {budget} does not match the "
                "evaluation family artifacts"
            )


def _validate_local_proof_artifacts(
    project_root: Path,
    family: dict[str, Any],
    proof_matrix: dict[str, Any],
) -> None:
    proof_results = {
        str(result["budget"]): result
        for result in proof_matrix.get("results", [])
    }
    for experiment in family.get("experiments", []):
        budget = str(experiment["budget"])
        validated = _validate_completed_proof(project_root, experiment)
        recorded = dict(proof_results[budget])
        recorded.pop("external_command_seconds", None)
        if recorded != validated:
            raise ValueError(
                f"proof budget {budget} metadata does not match "
                "the validated local proof artifacts"
            )


def _frontier(
    corpora: dict[str, dict[str, Any]],
    costs: dict[str, dict[str, float]],
) -> list[str]:
    points: dict[str, tuple[float, float]] = {}
    for budget in EXPECTED_BUDGETS:
        worst_quality = max(
            0.0,
            max(
                float(
                    result["summary"]["arms"][budget][
                        "relative_ppl_change_percent"
                    ]
                )
                for result in corpora.values()
            ),
        )
        points[budget] = (
            worst_quality,
            costs[budget]["total_prover_seconds"],
        )
    frontier: list[str] = []
    for candidate, candidate_point in points.items():
        dominated = False
        for other, other_point in points.items():
            if other == candidate:
                continue
            no_worse = (
                other_point[0] <= candidate_point[0]
                and other_point[1] <= candidate_point[1]
            )
            strictly_better = (
                other_point[0] < candidate_point[0]
                or other_point[1] < candidate_point[1]
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)
    return frontier


def _write_combined_csv(
    path: Path,
    corpora: dict[str, dict[str, Any]],
    costs: dict[str, dict[str, float]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "corpus_id",
            "sample_count",
            "budget",
            "baseline_perplexity",
            "baseline_token_weighted_nll",
            "patched_token_weighted_nll",
            "absolute_nll_change",
            "relative_nll_change_percent",
            "patched_perplexity",
            "absolute_perplexity_change",
            "relative_ppl_change_percent",
            "relative_ppl_ci95_low",
            "relative_ppl_ci95_high",
            "last_token_top1_agreement",
            "mean_kl_divergence",
            "max_kl_divergence",
            "mean_last_token_kl_divergence",
            "mean_top10_overlap",
            "baseline_lambada_accuracy",
            "patched_lambada_accuracy",
            "stability_gate_passed",
            "proof_time_seconds",
            "total_prover_seconds",
            "verify_seconds",
            "proof_size_bytes",
            "circuit_k",
            "baseline_runtime_seconds",
            "baseline_peak_rss_bytes",
            "patched_runtime_seconds",
            "patched_peak_rss_bytes",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for corpus, result in corpora.items():
            summary = result["summary"]
            for budget in EXPECTED_BUDGETS:
                arm = summary["arms"][budget]
                interval = arm["paired_bootstrap"][
                    "relative_ppl_change_percent_ci95"
                ]
                writer.writerow(
                    {
                        "corpus_id": corpus,
                        "sample_count": summary["sample_count"],
                        "budget": budget,
                        "baseline_perplexity": summary["baseline"][
                            "perplexity"
                        ],
                        "baseline_token_weighted_nll": summary[
                            "baseline"
                        ]["token_weighted_nll"],
                        "patched_token_weighted_nll": arm[
                            "token_weighted_nll"
                        ],
                        "absolute_nll_change": arm[
                            "absolute_nll_change"
                        ],
                        "relative_nll_change_percent": arm[
                            "relative_nll_change_percent"
                        ],
                        "patched_perplexity": arm["perplexity"],
                        "absolute_perplexity_change": arm[
                            "absolute_perplexity_change"
                        ],
                        "relative_ppl_change_percent": arm[
                            "relative_ppl_change_percent"
                        ],
                        "relative_ppl_ci95_low": interval[0],
                        "relative_ppl_ci95_high": interval[1],
                        "last_token_top1_agreement": arm[
                            "last_token_top1_agreement"
                        ],
                        "mean_kl_divergence": arm[
                            "mean_kl_divergence"
                        ],
                        "max_kl_divergence": arm[
                            "max_kl_divergence"
                        ],
                        "mean_last_token_kl_divergence": arm[
                            "mean_last_token_kl_divergence"
                        ],
                        "mean_top10_overlap": arm[
                            "mean_top10_overlap"
                        ],
                        "baseline_lambada_accuracy": summary[
                            "baseline"
                        ]["lambada_last_word_accuracy"],
                        "patched_lambada_accuracy": arm[
                            "lambada_last_word_accuracy"
                        ],
                        "stability_gate_passed": arm[
                            "stability_gate"
                        ]["passed"],
                        "proof_time_seconds": costs[budget][
                            "proof_time_seconds"
                        ],
                        "total_prover_seconds": costs[budget][
                            "total_prover_seconds"
                        ],
                        "verify_seconds": costs[budget][
                            "verify_seconds"
                        ],
                        "proof_size_bytes": int(
                            costs[budget]["proof_size_bytes"]
                        ),
                        "circuit_k": int(costs[budget]["k"]),
                        "baseline_runtime_seconds": summary["baseline"][
                            "runtime_seconds"
                        ],
                        "baseline_peak_rss_bytes": summary["baseline"][
                            "peak_rss_bytes"
                        ],
                        "patched_runtime_seconds": arm[
                            "runtime_seconds"
                        ],
                        "patched_peak_rss_bytes": arm[
                            "peak_rss_bytes"
                        ],
                    }
                )


def _write_chart(
    path: Path,
    corpora: dict[str, dict[str, Any]],
) -> None:
    width = 1000
    height = 500
    colors = {
        "512": "#d95f02",
        "8192": "#1b9e77",
        "32768": "#7570b3",
    }
    values = [
        float(
            result["summary"]["arms"][budget][
                "relative_ppl_change_percent"
            ]
        )
        for result in corpora.values()
        for budget in EXPECTED_BUDGETS
    ]
    maximum = max(0.1, *(abs(value) for value in values))
    zero_y = 255
    half_height = 145
    lines = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="#fff"/>',
        (
            '<text x="40" y="45" font-family="sans-serif" font-size="24" '
            'font-weight="700">SiLU Hermite-LUT: relative perplexity change</text>'
        ),
        (
            f'<line x1="90" y1="{zero_y}" x2="940" y2="{zero_y}" '
            'stroke="#333" stroke-width="1"/>'
        ),
    ]
    corpus_names = list(corpora)
    for corpus_index, corpus in enumerate(corpus_names):
        center = 285 + corpus_index * 430
        lines.append(
            f'<text x="{center - 70}" y="450" font-family="sans-serif" '
            f'font-size="18">{corpus}</text>'
        )
        for budget_index, budget in enumerate(EXPECTED_BUDGETS):
            arm = corpora[corpus]["summary"]["arms"][budget]
            value = float(arm["relative_ppl_change_percent"])
            bar_height = abs(value) / maximum * half_height
            x = center - 105 + budget_index * 80
            y = zero_y - bar_height if value >= 0.0 else zero_y
            label_y = (
                max(82, y - 8)
                if value >= 0.0
                else min(420, y + bar_height + 16)
            )
            lines.extend(
                [
                    (
                        f'<rect x="{x}" y="{y:.2f}" width="54" '
                        f'height="{bar_height:.2f}" '
                        f'fill="{colors[budget]}"/>'
                    ),
                    (
                        f'<text x="{x}" y="430" font-family="sans-serif" '
                        f'font-size="12">{budget}</text>'
                    ),
                    (
                        f'<text x="{x - 8}" y="{label_y:.2f}" '
                        f'font-family="monospace" font-size="11">'
                        f'{float(arm["relative_ppl_change_percent"]):+.5f}%'
                        "</text>"
                    ),
                ]
            )
    lines.append(
        f'<line x1="90" y1="{zero_y - 0.1 / maximum * half_height:.2f}" '
        f'x2="940" y2="{zero_y - 0.1 / maximum * half_height:.2f}" '
        'stroke="#b94a48" stroke-dasharray="7 5"/>'
    )
    lines.append(
        '<text x="750" y="102" font-family="sans-serif" font-size="12" '
        'fill="#b94a48">0.1% gate</text>'
    )
    lines.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_quality_cost_chart(
    path: Path,
    corpora: dict[str, dict[str, Any]],
    costs: dict[str, dict[str, float]],
) -> None:
    points = {}
    for budget in EXPECTED_BUDGETS:
        worst_change = max(
            0.0,
            max(
                float(
                    result["summary"]["arms"][budget][
                        "relative_ppl_change_percent"
                    ]
                )
                for result in corpora.values()
            ),
        )
        points[budget] = (
            costs[budget]["total_prover_seconds"],
            worst_change,
        )
    x_values = [point[0] for point in points.values()]
    y_values = [point[1] for point in points.values()]
    x_min, x_max = min(x_values), max(x_values)
    y_max = max(0.1, *y_values)
    width, height = 820, 480
    left, right, top, bottom = 90, 760, 70, 400
    colors = {"512": "#d95f02", "8192": "#1b9e77", "32768": "#7570b3"}
    rows = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="#fff"/>',
        (
            '<text x="32" y="38" font-family="sans-serif" font-size="22" '
            'font-weight="700">Quality / proof-cost frontier</text>'
        ),
        (
            f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" '
            'stroke="#333"/>'
        ),
        (
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" '
            'stroke="#333"/>'
        ),
        (
            '<text x="300" y="455" font-family="sans-serif" font-size="14">'
            "total prover seconds</text>"
        ),
        (
            '<text x="18" y="240" font-family="sans-serif" font-size="14" '
            'transform="rotate(-90 18 240)">maximum PPL increase (%)</text>'
        ),
    ]
    for budget, (cost, quality) in points.items():
        x = (
            (left + right) / 2
            if x_max == x_min
            else left + (cost - x_min) / (x_max - x_min) * (right - left)
        )
        y = bottom - quality / y_max * (bottom - top)
        rows.extend(
            [
                (
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="8" '
                    f'fill="{colors[budget]}"/>'
                ),
                (
                    f'<text x="{x + 12:.2f}" y="{y - 10:.2f}" '
                    f'font-family="monospace" font-size="13">{budget}: '
                    f'{cost:.3f}s, {quality:.6f}%</text>'
                ),
            ]
        )
    rows.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _write_final_report(
    path: Path,
    bundle: dict[str, Any],
    corpora: dict[str, dict[str, Any]],
) -> None:
    lines = [
        "# SiLU／SwiGLU Hermite-LUT 完整評估結果",
        "",
        "## 結論先看",
        "",
        (
            "這份實驗把 LLaMA-2-7B 的 32 個 MLP layers 全部從原生 "
            "`SiLU(gate_proj(x))` 改成與 Halo2 circuit 相同 rounding、"
            "LUT lookup、整數 Hermite quotient 與 remainder 語義的版本，"
            "再和完全相同 weights、token IDs 與 FP32 baseline 配對比較。"
        ),
        "",
        "| corpus | budget | baseline PPL | patched PPL | 相對變化 | 95% CI | Top-1 | gate |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for corpus, result in corpora.items():
        summary = result["summary"]
        for budget in EXPECTED_BUDGETS:
            arm = summary["arms"][budget]
            interval = arm["paired_bootstrap"][
                "relative_ppl_change_percent_ci95"
            ]
            lines.append(
                f"| {corpus} | {budget} | "
                f"{summary['baseline']['perplexity']:.8f} | "
                f"{arm['perplexity']:.8f} | "
                f"{arm['relative_ppl_change_percent']:+.8f}% | "
                f"[{interval[0]:+.6f}%, {interval[1]:+.6f}%] | "
                f"{arm['last_token_top1_agreement']:.8f} | "
                f"{'PASS' if arm['stability_gate']['passed'] else 'FAIL'} |"
            )
    lines.extend(
        [
            "",
            "## NLL／PPL 差值與相對變化",
            "",
            "| corpus | budget | ΔNLL | ΔNLL% | ΔPPL | ΔPPL% |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for corpus, result in corpora.items():
        for budget in EXPECTED_BUDGETS:
            arm = result["summary"]["arms"][budget]
            lines.append(
                f"| {corpus} | {budget} | "
                f"{arm['absolute_nll_change']:+.8e} | "
                f"{arm['relative_nll_change_percent']:+.8f}% | "
                f"{arm['absolute_perplexity_change']:+.8f} | "
                f"{arm['relative_ppl_change_percent']:+.8f}% |"
            )
    lambada = corpora["lambada1000"]["summary"]
    lines.extend(
        [
            "",
            "## LAMBADA 標準 last-word accuracy",
            "",
            "| arm | accuracy |",
            "|---|---:|",
            (
                "| native | "
                f"{lambada['baseline']['lambada_last_word_accuracy']:.6f} |"
            ),
        ]
    )
    for budget in EXPECTED_BUDGETS:
        lines.append(
            f"| {budget} | "
            f"{lambada['arms'][budget]['lambada_last_word_accuracy']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## 怎麼判斷 Hermite LUT 對 SiLU／SwiGLU 的影響",
            "",
            (
                "每個 budget 都分五個觀察點：`silu_local` 只看近似本身；"
                "`silu_accumulated` 加入前層傳來的漂移；"
                "`swiglu_product` 看 gate 與 up branch 相乘後；"
                "`mlp_output` 看 down projection 後；`logits` 看完整模型輸出。"
                "各觀察點的完整統計在兩個 corpus 的 `summary.json`。"
            ),
            "",
            "| corpus | budget | local SiLU RMSE | accumulated SiLU RMSE | local SwiGLU RMSE | MLP RMSE | logits RMSE |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for corpus, result in corpora.items():
        for budget in EXPECTED_BUDGETS:
            boundaries = result["summary"]["arms"][budget]["boundaries"]
            lines.append(
                f"| {corpus} | {budget} | "
                f"{boundaries['silu_local']['rmse']:.3e} | "
                f"{boundaries['silu_accumulated']['rmse']:.3e} | "
                f"{boundaries['swiglu_product']['rmse']:.3e} | "
                f"{boundaries['mlp_output']['rmse']:.3e} | "
                f"{boundaries['logits']['rmse']:.3e} |"
            )
    lines.extend(
        [
            "",
            "## 完整模型執行成本",
            "",
            "| corpus | wall time | peak RSS |",
            "|---|---:|---:|",
        ]
    )
    for corpus, result in corpora.items():
        execution = result["execution"]
        lines.append(
            f"| {corpus} | "
            f"{execution['wall_time_seconds'] / 3600.0:.3f}h | "
            f"{execution['peak_rss_bytes'] / (1024 ** 3):.3f} GiB |"
        )
    lines.extend(
        [
            "",
            "| corpus | arm | summed forward time | peak sampled RSS |",
            "|---|---:|---:|---:|",
        ]
    )
    for corpus, result in corpora.items():
        summary = result["summary"]
        lines.append(
            f"| {corpus} | native | "
            f"{summary['baseline']['runtime_seconds']:.3f}s | "
            f"{summary['baseline']['peak_rss_bytes'] / (1024 ** 3):.3f} GiB |"
        )
        for budget in EXPECTED_BUDGETS:
            arm = summary["arms"][budget]
            lines.append(
                f"| {corpus} | {budget} | "
                f"{arm['runtime_seconds']:.3f}s | "
                f"{arm['peak_rss_bytes'] / (1024 ** 3):.3f} GiB |"
            )
    lines.extend(
        [
            "",
            "## Proof 範圍與成本",
            "",
            (
                "三個 budget 都另外執行 packed4 MockProver、production "
                "prover 內部 sanity verification，以及在另一個 process "
                "啟動的 independent verifier。這些 proof 只證明 standalone "
                "SiLU Hermite 算術；不包含 SwiGLU multiplication、projection、"
                "attention 或整個 LLaMA inference。"
            ),
            "",
            "| budget | proof generation | prover total | verify | proof bytes | k |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for budget in EXPECTED_BUDGETS:
        cost = bundle["proof_costs"][budget]
        lines.append(
            f"| {budget} | {cost['proof_time_seconds']:.3f}s | "
            f"{cost['total_prover_seconds']:.3f}s | "
            f"{cost['verify_seconds']:.3f}s | "
            f"{int(cost['proof_size_bytes']):,} | {int(cost['k'])} |"
        )
    lines.extend(
        [
            "",
            "## Quality／proof-cost frontier",
            "",
            (
                "在「兩個 corpus 中最大的 PPL 上升」與「prover total "
                "time」兩個軸上，沒有被另一個 budget 同時超越的設定為："
                + "、".join(
                    f"`{budget}`"
                    for budget in bundle["non_dominated_budgets"]
                )
                + "。這只是本次固定模型與資料的 Pareto frontier，不代表"
                "任何情境下的普遍最佳解。"
            ),
            "",
            "## 檔案導覽",
            "",
            "- `summary.json`：兩個 corpus、三個 budget 與 proof 的總索引。",
            "- `comparison.csv`：可直接匯入試算表或論文繪圖。",
            "- `charts/`：模型品質、layerwise RMSE 與 quality／proof-cost 圖。",
            "- `wikitext2/`、`lambada1000/`：baseline、三個 budgets 與完整逐筆配對結果。",
            "- `domain_scan.json`：全 evaluation suite 的 pre-SiLU domain coverage。",
            "- `proof_matrix.json`：MockProver、prover、verifier 與 artifact hashes。",
            "- `artifacts.json`：整份交付內容的 SHA-256。",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def assemble(
    output_root: Path,
    wikitext_dir: Path,
    lambada_dir: Path,
    domain_scan_path: Path,
    family_path: Path,
    proof_matrix_path: Path,
) -> dict[str, Any]:
    results = [
        _load_corpus_result(wikitext_dir),
        _load_corpus_result(lambada_dir),
    ]
    corpora = {
        result["summary"]["corpus_id"]: result for result in results
    }
    if set(corpora) != set(EXPECTED_CORPORA):
        raise ValueError("final bundle needs WikiText-2 and LAMBADA")
    domain_scan = _load_json(domain_scan_path)
    coverage = domain_scan["coverage"]
    if (
        not coverage["final_domain_covered"]
        or float(coverage["final_domain_coverage_ratio"]) != 1.0
        or int(coverage["final_domain_out_of_domain_value_count"]) != 0
    ):
        raise ValueError("final LUT domain did not cover evaluation suite")
    if int(domain_scan["execution"]["scan_input_count"]) != 4185:
        raise ValueError("domain scan is incomplete")
    family = _load_json(family_path)
    if not family.get("evaluation_domain_coverage"):
        raise ValueError("evaluation family lacks domain coverage")
    if family.get("domain_scan_sha256") != sha256_file(domain_scan_path):
        raise ValueError(
            "evaluation family is not bound to the supplied domain scan"
        )
    scan_manifests = {
        item["corpus_id"]: item["manifest_sha256"]
        for item in domain_scan["manifests"]
    }
    result_manifests = {
        corpus: result["metadata"]["manifest_sha256"]
        for corpus, result in corpora.items()
    }
    if scan_manifests != result_manifests:
        raise ValueError(
            "domain scan manifests do not match evaluated corpora"
        )
    for corpus, result in corpora.items():
        if domain_scan["model"] != result["metadata"]["model"]:
            raise ValueError(
                f"domain scan model does not match {corpus} evaluation"
            )
    family_config_hashes = {
        str(experiment["budget"]): experiment["config_sha256"]
        for experiment in family["experiments"]
    }
    if tuple(family_config_hashes) != EXPECTED_BUDGETS:
        raise ValueError("evaluation family config matrix is incomplete")
    for corpus, result in corpora.items():
        observed_hashes = {
            str(config["budget"]): config["config_sha256"]
            for config in result["metadata"]["configs"]
        }
        if observed_hashes != family_config_hashes:
            raise ValueError(
                f"{corpus} was not evaluated with the proof family configs"
            )
    bundled_family_path = output_root / "evaluation_family.json"
    write_json(bundled_family_path, family)
    proof_matrix = _load_json(proof_matrix_path)
    _validate_proof_family_binding(
        family,
        sha256_file(family_path),
        proof_matrix,
    )
    project_root = family_path.resolve().parents[2]
    _validate_local_proof_artifacts(
        project_root,
        family,
        proof_matrix,
    )
    costs = _proof_costs(proof_matrix)
    frontier = _frontier(corpora, costs)
    bundle = {
        "schema_version": "silu-swiglu-final-result-bundle-v2",
        "status": "complete",
        "experimental_completion": True,
        "research_outcomes": {
            corpus: {
                budget: result["summary"]["arms"][budget][
                    "stability_gate"
                ]
                for budget in EXPECTED_BUDGETS
            }
            for corpus, result in corpora.items()
        },
        "corpora": {
            corpus: {
                "sample_count": result["summary"]["sample_count"],
                "summary_path": (
                    result["directory"] / "summary.json"
                ).relative_to(output_root).as_posix(),
                "summary_sha256": sha256_file(
                    result["directory"] / "summary.json"
                ),
                "samples_path": (
                    result["directory"] / "samples.jsonl"
                ).relative_to(output_root).as_posix(),
                "samples_sha256": sha256_file(
                    result["directory"] / "samples.jsonl"
                ),
                "execution": result["execution"],
            }
            for corpus, result in corpora.items()
        },
        "domain": {
            "global_extrema": domain_scan["global_extrema"],
            "shared_domain": family["shared_domain"],
            "coverage": True,
            "total_value_count": coverage["total_value_count"],
            "in_domain_value_count": coverage["total_value_count"],
            "out_of_domain_value_count": 0,
            "coverage_ratio": 1.0,
            "scan_path": domain_scan_path.relative_to(
                output_root
            ).as_posix(),
            "scan_sha256": sha256_file(domain_scan_path),
        },
        "proof_matrix": {
            "path": proof_matrix_path.relative_to(output_root).as_posix(),
            "sha256": sha256_file(proof_matrix_path),
            "scope": proof_matrix["proof_scope"],
        },
        "proof_costs": costs,
        "non_dominated_budgets": frontier,
        "interpretation": (
            "gate failure is a preserved research outcome and does not "
            "make an otherwise complete experiment incomplete"
        ),
    }
    write_json(output_root / "summary.json", bundle)
    _write_combined_csv(
        output_root / "comparison.csv",
        corpora,
        costs,
    )
    _write_chart(
        output_root / "charts" / "model_quality.svg",
        corpora,
    )
    _write_quality_cost_chart(
        output_root / "charts" / "quality_proof_cost.svg",
        corpora,
        costs,
    )
    _write_final_report(
        output_root / "REPORT.zh-TW.md",
        bundle,
        corpora,
    )
    write_artifact_manifest(
        output_root,
        (
            "summary.json",
            "comparison.csv",
            "charts/model_quality.svg",
            "charts/quality_proof_cost.svg",
            "REPORT.zh-TW.md",
            domain_scan_path.relative_to(output_root).as_posix(),
            bundled_family_path.relative_to(output_root).as_posix(),
            proof_matrix_path.relative_to(output_root).as_posix(),
            (
                wikitext_dir / "summary.json"
            ).relative_to(output_root).as_posix(),
            (
                wikitext_dir / "artifacts.json"
            ).relative_to(output_root).as_posix(),
            (
                wikitext_dir / "samples.jsonl"
            ).relative_to(output_root).as_posix(),
            (
                lambada_dir / "summary.json"
            ).relative_to(output_root).as_posix(),
            (
                lambada_dir / "artifacts.json"
            ).relative_to(output_root).as_posix(),
            (
                lambada_dir / "samples.jsonl"
            ).relative_to(output_root).as_posix(),
        ),
    )
    _validate_artifact_manifest(output_root)
    return bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Assemble the audited SiLU/SwiGLU final result bundle."
    )
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--wikitext-dir", required=True)
    parser.add_argument("--lambada-dir", required=True)
    parser.add_argument("--domain-scan", required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--proof-matrix", required=True)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    bundle = assemble(
        Path(args.output_root),
        Path(args.wikitext_dir),
        Path(args.lambada_dir),
        Path(args.domain_scan),
        Path(args.family),
        Path(args.proof_matrix),
    )
    print(
        json.dumps(
            {
                "status": bundle["status"],
                "experimental_completion": bundle[
                    "experimental_completion"
                ],
                "non_dominated_budgets": bundle[
                    "non_dominated_budgets"
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
