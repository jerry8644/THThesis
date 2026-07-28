"""Aggregate, render, and validate SiLU/SwiGLU evaluation results."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Iterable

try:
    from .evaluation_metrics import (
        BOUNDARY_NAMES,
        LAYER_BOUNDARY_NAMES,
        json_finite,
        merge_error_states,
        summarize_error_state,
        unpack_layer_error_states,
    )
except ImportError:
    from evaluation_metrics import (
        BOUNDARY_NAMES,
        LAYER_BOUNDARY_NAMES,
        json_finite,
        merge_error_states,
        summarize_error_state,
        unpack_layer_error_states,
    )


RECORD_SCHEMA_VERSION = "silu-swiglu-sample-v2"
SUMMARY_SCHEMA_VERSION = "silu-swiglu-summary-v2"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return sha256_bytes(encoded)


def _stored_record(record: dict[str, Any]) -> dict[str, Any]:
    unsigned = dict(record)
    unsigned.pop("record_sha256", None)
    unsigned["arms"] = {
        budget: {
            key: value
            for key, value in arm.items()
            if key != "layer_boundaries"
        }
        for budget, arm in record.get("arms", {}).items()
    }
    return unsigned


def finish_record(record: dict[str, Any]) -> dict[str, Any]:
    unsigned = _stored_record(record)
    record["record_sha256"] = sha256_json(unsigned)
    return record


def validate_record(
    record: dict[str, Any],
    *,
    experiment_sha256: str | None = None,
    expected_sample: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if record.get("schema_version") != RECORD_SCHEMA_VERSION:
        raise ValueError("unsupported sample record schema_version")
    unsigned = _stored_record(record)
    observed_hash = unsigned.pop("record_sha256", None)
    if observed_hash is None:
        observed_hash = record.get("record_sha256")
    if observed_hash != sha256_json(unsigned):
        raise ValueError("record_sha256 mismatch")
    if (
        experiment_sha256 is not None
        and record.get("experiment_sha256") != experiment_sha256
    ):
        raise ValueError("resume record experiment identity mismatch")
    if expected_sample is not None:
        for key in ("manifest_index", "sample_id", "text_sha256"):
            if record.get(key) != expected_sample.get(key):
                raise ValueError(
                    f"resume record {key} does not match manifest"
                )
    boundaries = set(BOUNDARY_NAMES)
    for budget, arm in record.get("arms", {}).items():
        if set(arm.get("boundaries", {})) != boundaries:
            raise ValueError(
                f"arm {budget} is missing required metric boundaries"
            )
        if "layer_boundaries" in arm:
            expected_layers = {
                str(index) for index in record.get("patched_layers", [])
            }
            if set(arm["layer_boundaries"]) != expected_layers:
                raise ValueError(
                    f"arm {budget} is missing per-layer boundaries"
                )
            for layer, layer_metrics in arm["layer_boundaries"].items():
                if set(layer_metrics) != set(LAYER_BOUNDARY_NAMES):
                    raise ValueError(
                        f"arm {budget} layer {layer} "
                        "has incomplete boundaries"
                    )
        elif "layer_boundaries_ref" not in arm:
            raise ValueError(
                f"arm {budget} has no per-layer metric reference"
            )
    json_finite(record)
    return record


def load_records(
    path: str | Path,
    *,
    experiment_sha256: str,
    samples: list[dict[str, Any]],
    layer_metric_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.is_file():
        return []
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_number, raw_line in enumerate(
        source.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not raw_line.strip():
            continue
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"invalid JSONL at line {line_number}"
            ) from error
        index = int(record.get("manifest_index", -1))
        if index < 0 or index >= len(samples):
            raise ValueError(
                f"resume record has invalid manifest_index {index}"
            )
        validate_record(
            record,
            experiment_sha256=experiment_sha256,
            expected_sample=samples[index],
        )
        root = (
            Path(layer_metric_root)
            if layer_metric_root is not None
            else source.parent
        )
        for budget, arm in record["arms"].items():
            if "layer_boundaries" in arm:
                continue
            reference = arm["layer_boundaries_ref"]
            expected_name = f"layer_metrics_budget{budget}.bin"
            if reference.get("path") != expected_name:
                raise ValueError(
                    f"arm {budget} has invalid layer metric path"
                )
            blob_path = root / expected_name
            offset = int(reference["offset"])
            length = int(reference["length"])
            if offset < 0 or length <= 0:
                raise ValueError("invalid layer metric byte range")
            with blob_path.open("rb") as handle:
                handle.seek(offset)
                payload = handle.read(length)
            if len(payload) != length:
                raise ValueError("layer metric payload is truncated")
            if sha256_bytes(payload) != reference["sha256"]:
                raise ValueError("layer metric payload hash mismatch")
            layers = unpack_layer_error_states(payload)
            arm["layer_boundaries"] = {
                str(index): layer
                for index, layer in enumerate(layers)
            }
            if len(layers) != len(record["patched_layers"]):
                raise ValueError("layer metric layer count mismatch")
        sample_id = record["sample_id"]
        if sample_id in seen:
            raise ValueError(f"duplicate resume sample: {sample_id}")
        seen.add(sample_id)
        records.append(record)
    expected_indices = list(range(len(records)))
    observed_indices = [
        int(record["manifest_index"]) for record in records
    ]
    if observed_indices != expected_indices:
        raise ValueError(
            "resume records must be one contiguous manifest prefix"
        )
    return records


def _paired_bootstrap_relative_ppl(
    records: list[dict[str, Any]],
    budget: str,
    *,
    repetitions: int = 2000,
    seed: int = 20260727,
) -> dict[str, Any]:
    if not records:
        raise ValueError("bootstrap requires sample records")
    random_source = random.Random(seed)
    estimates: list[float] = []
    count = len(records)
    for _ in range(repetitions):
        baseline_loss = 0.0
        patched_loss = 0.0
        label_count = 0
        for _sample in range(count):
            record = records[random_source.randrange(count)]
            labels = int(record["baseline"]["label_count"])
            baseline_loss += float(record["baseline"]["loss_sum"])
            patched_loss += float(record["arms"][budget]["loss_sum"])
            label_count += labels
        if label_count:
            baseline_ppl = math.exp(baseline_loss / label_count)
            patched_ppl = math.exp(patched_loss / label_count)
            estimates.append(
                (patched_ppl / baseline_ppl - 1.0) * 100.0
            )
    estimates.sort()
    lower_index = int(0.025 * (len(estimates) - 1))
    upper_index = int(0.975 * (len(estimates) - 1))
    return {
        "method": "paired nonparametric sample bootstrap",
        "repetitions": repetitions,
        "seed": seed,
        "relative_ppl_change_percent_ci95": [
            estimates[lower_index],
            estimates[upper_index],
        ],
    }


def _mean_boolean(
    records: Iterable[dict[str, Any]],
    getter,
) -> float | None:
    values = [1.0 if getter(record) else 0.0 for record in records]
    return sum(values) / len(values) if values else None


def _mean_kl_divergence(kl_sum: float, kl_count: int) -> float:
    if kl_count <= 0:
        raise ValueError("KL observations must be positive")
    if kl_sum < 0.0:
        raise ValueError("physical KL sum cannot be negative")
    return kl_sum / kl_count


def aggregate_records(
    records: list[dict[str, Any]],
    run_metadata: dict[str, Any],
) -> dict[str, Any]:
    if not records:
        raise ValueError("cannot aggregate zero records")
    budgets = [str(item["budget"]) for item in run_metadata["configs"]]
    expected = set(budgets)
    config_identity = {
        str(item["budget"]): (
            item["config_sha256"],
            item["lut_sha256"],
        )
        for item in run_metadata["configs"]
    }
    for record in records:
        validate_record(
            record,
            experiment_sha256=run_metadata["experiment_sha256"],
        )
        if set(record["arms"]) != expected:
            raise ValueError("sample record arm set mismatch")
        for budget, arm in record["arms"].items():
            if (
                arm.get("config_sha256"),
                arm.get("lut_sha256"),
            ) != config_identity[budget]:
                raise ValueError(
                    f"sample record arm {budget} artifact identity mismatch"
                )

    baseline_loss = sum(
        float(record["baseline"]["loss_sum"]) for record in records
    )
    label_count = sum(
        int(record["baseline"]["label_count"]) for record in records
    )
    if label_count <= 0:
        raise ValueError("evaluation has no next-token labels")
    baseline_nll = baseline_loss / label_count
    baseline_ppl = math.exp(baseline_nll)
    lambada_enabled = all(
        record.get("lambada_task") is not None for record in records
    )
    baseline_primary_runtime = sum(
        float(record["baseline"]["runtime_seconds"])
        for record in records
    )
    baseline_task_runtime = (
        sum(
            float(record["lambada_task"]["baseline"]["runtime_seconds"])
            for record in records
        )
        if lambada_enabled
        else 0.0
    )
    baseline_peak_rss = max(
        *(
            int(record["baseline"]["peak_rss_bytes"])
            for record in records
        ),
        *(
            (
                int(record["lambada_task"]["baseline"]["peak_rss_bytes"])
                for record in records
            )
            if lambada_enabled
            else (0,)
        ),
    )
    summary: dict[str, Any] = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "experiment_sha256": run_metadata["experiment_sha256"],
        "corpus_id": run_metadata["corpus_id"],
        "sample_count": len(records),
        "next_token_count": label_count,
        "baseline": {
            "token_weighted_nll": baseline_nll,
            "perplexity": baseline_ppl,
            "lambada_last_word_accuracy": (
                _mean_boolean(
                    records,
                    lambda record: record["lambada_task"]["baseline"][
                        "exact_match"
                    ],
                )
                if lambada_enabled
                else None
            ),
            "primary_runtime_seconds": baseline_primary_runtime,
            "lambada_task_runtime_seconds": baseline_task_runtime,
            "runtime_seconds": (
                baseline_primary_runtime + baseline_task_runtime
            ),
            "peak_rss_bytes": baseline_peak_rss,
            "peak_memory_measurement": (
                "maximum process RSS sampled every 10 ms during an arm call"
            ),
        },
        "stability_gate": {
            "absolute_relative_ppl_change_percent_max": 0.1,
            "last_token_top1_agreement_min": 0.99,
            "source": "YCRepo inherited inference-stability gate",
        },
        "arms": {},
    }
    for budget in budgets:
        patched_loss = sum(
            float(record["arms"][budget]["loss_sum"])
            for record in records
        )
        patched_nll = patched_loss / label_count
        patched_ppl = math.exp(patched_nll)
        absolute_nll = patched_nll - baseline_nll
        relative_nll = (patched_nll / baseline_nll - 1.0) * 100.0
        absolute_ppl = patched_ppl - baseline_ppl
        relative_ppl = (patched_ppl / baseline_ppl - 1.0) * 100.0
        top1_agreement = _mean_boolean(
            records,
            lambda record: record["arms"][budget][
                "last_token_top1_match"
            ],
        )
        assert top1_agreement is not None
        kl_count = sum(
            int(record["arms"][budget]["kl_count"])
            for record in records
        )
        kl_sum = sum(
            float(record["arms"][budget]["kl_sum"])
            for record in records
        )
        top10_count = sum(
            int(record["arms"][budget]["top10_overlap_count"])
            for record in records
        )
        top10_sum = sum(
            float(record["arms"][budget]["top10_overlap_sum"])
            for record in records
        )
        boundary_summary = {
            boundary: summarize_error_state(
                merge_error_states(
                    record["arms"][budget]["boundaries"][boundary]
                    for record in records
                )
            )
            for boundary in BOUNDARY_NAMES
        }
        layer_indices = [
            list(record["arms"][budget]["layer_boundaries"].keys())
            for record in records
        ]
        expected_layers = sorted(
            records[0]["arms"][budget]["layer_boundaries"].keys(),
            key=int,
        )
        if any(
            sorted(indices, key=int) != expected_layers
            for indices in layer_indices
        ):
            raise ValueError(f"arm {budget} per-layer identities differ")
        layer_boundary_summary = {
            layer: {
                boundary: summarize_error_state(
                    merge_error_states(
                        record["arms"][budget]["layer_boundaries"][
                            layer
                        ][boundary]
                        for record in records
                    )
                )
                for boundary in LAYER_BOUNDARY_NAMES
            }
            for layer in expected_layers
        }
        for layer_summary in layer_boundary_summary.values():
            local_rmse = float(layer_summary["silu_local"]["rmse"])
            product_rmse = float(
                layer_summary["swiglu_product"]["rmse"]
            )
            layer_summary["swiglu_multiplication_effect"] = {
                "product_to_local_silu_rmse_ratio": (
                    product_rmse / local_rmse
                    if local_rmse
                    else (0.0 if product_rmse == 0.0 else None)
                )
            }
        primary_runtime = sum(
            float(record["arms"][budget]["runtime_seconds"])
            for record in records
        )
        task_runtime = (
            sum(
                float(
                    record["lambada_task"]["arms"][budget][
                        "runtime_seconds"
                    ]
                )
                for record in records
            )
            if lambada_enabled
            else 0.0
        )
        peak_rss = max(
            *(
                int(record["arms"][budget]["peak_rss_bytes"])
                for record in records
            ),
            *(
                (
                    int(
                        record["lambada_task"]["arms"][budget][
                            "peak_rss_bytes"
                        ]
                    )
                    for record in records
                )
                if lambada_enabled
                else (0,)
            ),
        )
        pass_ppl = abs(relative_ppl) <= 0.1
        pass_top1 = top1_agreement >= 0.99
        arm_summary = {
            "budget": int(budget),
            "token_weighted_nll": patched_nll,
            "absolute_nll_change": absolute_nll,
            "relative_nll_change_percent": relative_nll,
            "perplexity": patched_ppl,
            "absolute_perplexity_change": absolute_ppl,
            "relative_ppl_change_percent": relative_ppl,
            "last_token_top1_agreement": top1_agreement,
            "mean_kl_divergence": _mean_kl_divergence(
                kl_sum,
                kl_count,
            ),
            "max_kl_divergence": max(
                float(record["arms"][budget]["kl_max"])
                for record in records
            ),
            "mean_last_token_kl_divergence": (
                sum(
                    float(record["arms"][budget]["last_token_kl"])
                    for record in records
                )
                / len(records)
            ),
            "minimum_raw_kl_divergence": min(
                float(record["arms"][budget]["kl_raw_minimum"])
                for record in records
            ),
            "negative_kl_roundoff_count": sum(
                int(
                    record["arms"][budget][
                        "kl_negative_roundoff_count"
                    ]
                )
                for record in records
            ),
            "mean_top10_overlap": top10_sum / top10_count,
            "lambada_last_word_accuracy": (
                _mean_boolean(
                    records,
                    lambda record: record["lambada_task"]["arms"][
                        budget
                    ]["exact_match"],
                )
                if lambada_enabled
                else None
            ),
            "paired_bootstrap": _paired_bootstrap_relative_ppl(
                records,
                budget,
            ),
            "boundaries": boundary_summary,
            "swiglu_multiplication_effect": {
                "product_to_local_silu_rmse_ratio": (
                    boundary_summary["swiglu_product"]["rmse"]
                    / boundary_summary["silu_local"]["rmse"]
                    if boundary_summary["silu_local"]["rmse"]
                    else (
                        0.0
                        if boundary_summary["swiglu_product"]["rmse"] == 0.0
                        else None
                    )
                )
            },
            "layer_boundaries": layer_boundary_summary,
            "stability_gate": {
                "perplexity_pass": pass_ppl,
                "top1_pass": pass_top1,
                "passed": pass_ppl and pass_top1,
            },
            "primary_runtime_seconds": primary_runtime,
            "lambada_task_runtime_seconds": task_runtime,
            "runtime_seconds": primary_runtime + task_runtime,
            "peak_rss_bytes": peak_rss,
            "peak_memory_measurement": (
                "maximum process RSS sampled every 10 ms during an arm call"
            ),
        }
        summary["arms"][budget] = arm_summary
    json_finite(summary)
    return summary


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def write_comparison_csv(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "corpus_id",
                "budget",
                "baseline_perplexity",
                "baseline_token_weighted_nll",
                "patched_token_weighted_nll",
                "absolute_nll_change",
                "relative_nll_change_percent",
                "patched_perplexity",
                "absolute_perplexity_change",
                "relative_ppl_change_percent",
                "last_token_top1_agreement",
                "mean_kl_divergence",
                "max_kl_divergence",
                "mean_last_token_kl_divergence",
                "mean_top10_overlap",
                "baseline_lambada_accuracy",
                "patched_lambada_accuracy",
                "stability_gate_passed",
                "baseline_runtime_seconds",
                "baseline_peak_rss_bytes",
                "patched_runtime_seconds",
                "patched_peak_rss_bytes",
            ],
        )
        writer.writeheader()
        for budget, arm in summary["arms"].items():
            writer.writerow(
                {
                    "corpus_id": summary["corpus_id"],
                    "budget": budget,
                    "baseline_perplexity": summary["baseline"][
                        "perplexity"
                    ],
                    "baseline_token_weighted_nll": summary["baseline"][
                        "token_weighted_nll"
                    ],
                    "patched_token_weighted_nll": arm[
                        "token_weighted_nll"
                    ],
                    "absolute_nll_change": arm["absolute_nll_change"],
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
                    "mean_top10_overlap": arm["mean_top10_overlap"],
                    "baseline_lambada_accuracy": summary["baseline"][
                        "lambada_last_word_accuracy"
                    ],
                    "patched_lambada_accuracy": arm[
                        "lambada_last_word_accuracy"
                    ],
                    "stability_gate_passed": arm["stability_gate"][
                        "passed"
                    ],
                    "baseline_runtime_seconds": summary["baseline"][
                        "runtime_seconds"
                    ],
                    "baseline_peak_rss_bytes": summary["baseline"][
                        "peak_rss_bytes"
                    ],
                    "patched_runtime_seconds": arm["runtime_seconds"],
                    "patched_peak_rss_bytes": arm["peak_rss_bytes"],
                }
            )


def _svg_escape(text: object) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def write_quality_chart(path: Path, summary: dict[str, Any]) -> None:
    arms = list(summary["arms"].items())
    width = 920
    height = 160 + 88 * len(arms)
    maximum = max(
        0.1,
        *(abs(float(arm["relative_ppl_change_percent"])) for _, arm in arms),
    )
    rows: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        (
            '<text x="36" y="42" font-family="sans-serif" font-size="22" '
            'font-weight="700">Hermite-LUT model-quality comparison</text>'
        ),
        (
            f'<text x="36" y="70" font-family="sans-serif" font-size="14" '
            f'fill="#555">Corpus: {_svg_escape(summary["corpus_id"])}; '
            'bars show relative perplexity change</text>'
        ),
    ]
    x_zero = 420
    half_width = 300
    rows.append(
        f'<line x1="{x_zero}" y1="90" x2="{x_zero}" '
        f'y2="{height - 30}" stroke="#222"/>'
    )
    for row_index, (budget, arm) in enumerate(arms):
        y = 118 + row_index * 88
        value = float(arm["relative_ppl_change_percent"])
        bar_width = abs(value) / maximum * half_width
        x = x_zero if value >= 0 else x_zero - bar_width
        color = "#207567" if arm["stability_gate"]["passed"] else "#b94a48"
        rows.extend(
            [
                (
                    f'<text x="36" y="{y + 18}" font-family="sans-serif" '
                    f'font-size="16">budget {budget}</text>'
                ),
                (
                    f'<rect x="{x:.2f}" y="{y}" width="{bar_width:.2f}" '
                    f'height="24" fill="{color}"/>'
                ),
                (
                    f'<text x="742" y="{y + 18}" font-family="monospace" '
                    f'font-size="14">{value:+.6f}% | top1 '
                    f'{float(arm["last_token_top1_agreement"]):.6f}</text>'
                ),
            ]
        )
    rows.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_layerwise_chart(path: Path, summary: dict[str, Any]) -> None:
    budgets = ("512", "8192", "32768")
    boundaries = ("silu_local", "swiglu_product", "mlp_output")
    colors = {"512": "#d95f02", "8192": "#1b9e77", "32768": "#7570b3"}
    dashes = {
        "silu_local": "",
        "swiglu_product": "8 4",
        "mlp_output": "2 4",
    }
    values = [
        float(summary["arms"][budget]["layer_boundaries"][layer][boundary]["rmse"])
        for budget in budgets
        for layer in summary["arms"][budget]["layer_boundaries"]
        for boundary in boundaries
    ]
    positive = [value for value in values if value > 0.0]
    if not positive:
        raise ValueError("layerwise chart requires positive RMSE values")
    log_min = math.floor(math.log10(min(positive)))
    log_max = math.ceil(math.log10(max(positive)))
    if log_min == log_max:
        log_max += 1
    width, height = 1040, 620
    left, right, top, bottom = 90, 990, 90, 500
    rows = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="#fff"/>',
        (
            '<text x="36" y="42" font-family="sans-serif" font-size="22" '
            f'font-weight="700">{_svg_escape(summary["corpus_id"])} '
            "layerwise Hermite drift (RMSE)</text>"
        ),
        (
            f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" '
            'stroke="#333"/>'
        ),
        (
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" '
            'stroke="#333"/>'
        ),
    ]
    for exponent in range(log_min, log_max + 1):
        y = bottom - (
            (exponent - log_min) / (log_max - log_min)
        ) * (bottom - top)
        rows.extend(
            [
                (
                    f'<line x1="{left}" y1="{y:.2f}" x2="{right}" '
                    f'y2="{y:.2f}" stroke="#ddd"/>'
                ),
                (
                    f'<text x="28" y="{y + 5:.2f}" '
                    f'font-family="monospace" font-size="12">1e{exponent}</text>'
                ),
            ]
        )
    for budget in budgets:
        layers = summary["arms"][budget]["layer_boundaries"]
        layer_ids = sorted(layers, key=int)
        for boundary in boundaries:
            points = []
            for layer in layer_ids:
                value = max(
                    float(layers[layer][boundary]["rmse"]),
                    10.0**log_min,
                )
                x = left + int(layer) / max(1, len(layer_ids) - 1) * (
                    right - left
                )
                y = bottom - (
                    (math.log10(value) - log_min)
                    / (log_max - log_min)
                ) * (bottom - top)
                points.append(f"{x:.2f},{y:.2f}")
            dash = (
                f' stroke-dasharray="{dashes[boundary]}"'
                if dashes[boundary]
                else ""
            )
            rows.append(
                f'<polyline points="{" ".join(points)}" fill="none" '
                f'stroke="{colors[budget]}" stroke-width="2"{dash}/>'
            )
    for index, budget in enumerate(budgets):
        rows.append(
            f'<text x="{110 + index * 130}" y="548" '
            f'font-family="sans-serif" font-size="13" '
            f'fill="{colors[budget]}">budget {budget}</text>'
        )
    for index, boundary in enumerate(boundaries):
        rows.append(
            f'<text x="{510 + index * 160}" y="580" '
            f'font-family="sans-serif" font-size="13">'
            f'{_svg_escape(boundary)}</text>'
        )
    rows.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_chinese_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# LLaMA-2 SiLU／SwiGLU Hermite-LUT 完整模型評估",
        "",
        "## 這份結果回答什麼",
        "",
        (
            "這份評估在相同模型、tokenizer 與輸入上，比較原生精確 SiLU "
            "和把所有 MLP layer 的 SiLU 換成 circuit-faithful "
            "Hermite-LUT 後的差異。Halo2 proof 的範圍仍只包含單獨 SiLU；"
            "SwiGLU、projection 與完整 LLaMA 推論是實測，不是被 proof 覆蓋。"
        ),
        "",
        "## 資料與基準",
        "",
        f"- corpus：`{summary['corpus_id']}`",
        f"- 樣本數：{summary['sample_count']:,}",
        f"- next-token labels：{summary['next_token_count']:,}",
        (
            "- 原生 baseline perplexity："
            f"{summary['baseline']['perplexity']:.8f}"
        ),
        (
            "- 判定門檻：`|相對 PPL 變化| ≤ 0.1%` 且 "
            "`last-token Top-1 agreement ≥ 0.99`"
        ),
        "",
        "## 主要結果",
        "",
        (
            "| budget | ΔNLL | ΔNLL% | ΔPPL | ΔPPL% | Top-1 | "
            "mean／max／last KL | Top-10 | gate |"
        ),
        "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for budget, arm in summary["arms"].items():
        lines.append(
            f"| {budget} | {arm['absolute_nll_change']:+.8e} | "
            f"{arm['relative_nll_change_percent']:+.8f}% | "
            f"{arm['absolute_perplexity_change']:+.8f} | "
            f"{arm['relative_ppl_change_percent']:+.8f}% | "
            f"{arm['last_token_top1_agreement']:.8f} | "
            f"{arm['mean_kl_divergence']:.3e}／"
            f"{arm['max_kl_divergence']:.3e}／"
            f"{arm['mean_last_token_kl_divergence']:.3e} | "
            f"{arm['mean_top10_overlap']:.8f} | "
            f"{'PASS' if arm['stability_gate']['passed'] else 'FAIL'} |"
        )
    if summary["baseline"]["lambada_last_word_accuracy"] is not None:
        lines.extend(
            [
                "",
                "## LAMBADA 最後一個詞準確率",
                "",
                (
                    "- baseline："
                    f"{summary['baseline']['lambada_last_word_accuracy']:.6f}"
                ),
            ]
        )
        for budget, arm in summary["arms"].items():
            lines.append(
                f"- budget {budget}："
                f"{arm['lambada_last_word_accuracy']:.6f}"
            )
    lines.extend(
        [
            "",
            "## Baseline／patched 執行成本",
            "",
            "| arm | summed forward time | peak sampled RSS |",
            "|---|---:|---:|",
            (
                f"| native | {summary['baseline']['runtime_seconds']:.3f}s | "
                f"{summary['baseline']['peak_rss_bytes'] / (1024 ** 3):.3f} GiB |"
            ),
        ]
    )
    for budget, arm in summary["arms"].items():
        lines.append(
            f"| {budget} | {arm['runtime_seconds']:.3f}s | "
            f"{arm['peak_rss_bytes'] / (1024 ** 3):.3f} GiB |"
        )
    lines.extend(
        [
            "",
            "## 誤差邊界怎麼看",
            "",
            (
                "`silu_local` 是同一份 patched gate input 上的 Hermite 與"
                "精確 SiLU 差異；`silu_accumulated` 再包含前面 layers "
                "累積造成的輸入漂移；`swiglu_product`、`mlp_output`、"
                "`logits` 依序顯示誤差向模型輸出傳遞後的結果。完整的 "
                "mean／median／max／RMSE／P95／P99／P99.9／relative L2／"
                "cosine 數字在 `summary.json`。"
            ),
            "",
            "## 統計與重現",
            "",
            (
                "相對 PPL 的 95% CI 使用固定 seed 的 paired sample "
                "bootstrap。每筆輸入與每個 budget 的資料都在 "
                "`samples.jsonl`，而 `artifacts.json` 記錄可交付檔案的 "
                "SHA-256。即使某個 budget 沒通過 gate，該結果也會原樣保留。"
            ),
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_artifact_manifest(
    output_dir: Path,
    relative_paths: Iterable[str],
) -> dict[str, Any]:
    artifacts: list[dict[str, Any]] = []
    for relative in relative_paths:
        path = output_dir / relative
        if not path.is_file():
            raise ValueError(f"missing result artifact: {relative}")
        artifacts.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    manifest = {
        "schema_version": "silu-swiglu-artifacts-v1",
        "artifacts": artifacts,
    }
    write_json(output_dir / "artifacts.json", manifest)
    return manifest


def _write_split_record_file(
    path: Path,
    rows: Iterable[dict[str, Any]],
) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            value = dict(row)
            value["row_sha256"] = sha256_json(value)
            handle.write(
                json.dumps(
                    value,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )


def write_split_result_records(
    output_dir: Path,
    records: list[dict[str, Any]],
) -> None:
    common_keys = (
        "experiment_sha256",
        "manifest_index",
        "sample_id",
        "text_sha256",
        "input_ids_sha256",
        "token_count",
        "record_sha256",
    )
    _write_split_record_file(
        output_dir / "baseline.jsonl",
        (
            {
                "schema_version": "silu-swiglu-split-baseline-v1",
                **{key: record[key] for key in common_keys},
                "baseline": record["baseline"],
                "lambada_task": (
                    record["lambada_task"]["baseline"]
                    if record["lambada_task"] is not None
                    else None
                ),
            }
            for record in records
        ),
    )
    for budget in ("512", "8192", "32768"):
        _write_split_record_file(
            output_dir / f"budget{budget}.jsonl",
            (
                {
                    "schema_version": "silu-swiglu-split-arm-v1",
                    **{key: record[key] for key in common_keys},
                    "budget": int(budget),
                    "arm": {
                        key: value
                        for key, value in record["arms"][budget].items()
                        if key != "layer_boundaries"
                    },
                    "lambada_task": (
                        record["lambada_task"]["arms"][budget]
                        if record["lambada_task"] is not None
                        else None
                    ),
                }
                for record in records
            ),
        )


def write_result_files(
    output_dir: Path,
    summary: dict[str, Any],
    records: list[dict[str, Any]],
) -> None:
    write_split_result_records(output_dir, records)
    write_json(output_dir / "summary.json", summary)
    write_comparison_csv(output_dir / "comparison.csv", summary)
    write_quality_chart(
        output_dir / "charts" / "model_quality.svg",
        summary,
    )
    write_layerwise_chart(
        output_dir / "charts" / "layerwise_rmse.svg",
        summary,
    )
    write_chinese_report(output_dir / "report.zh-TW.md", summary)
    write_artifact_manifest(
        output_dir,
        (
            "run_metadata.json",
            "samples.jsonl",
            "baseline.jsonl",
            "budget512.jsonl",
            "budget8192.jsonl",
            "budget32768.jsonl",
            "layer_metrics_budget512.bin",
            "layer_metrics_budget8192.bin",
            "layer_metrics_budget32768.bin",
            "summary.json",
            "comparison.csv",
            "charts/model_quality.svg",
            "charts/layerwise_rmse.svg",
            "report.zh-TW.md",
        ),
    )
