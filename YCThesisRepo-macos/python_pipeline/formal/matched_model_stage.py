"""Model-evaluation stage orchestration and aligned artifact contract."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .capture_llama_up_branch import (
        capture_implementation_identity,
    )
    from .hermite_batch_evaluator import (
        native_evaluator_runtime_identity,
    )
    from .matched_study_protocol import canonical_json_bytes
except ImportError:
    from capture_llama_up_branch import capture_implementation_identity
    from hermite_batch_evaluator import native_evaluator_runtime_identity
    from matched_study_protocol import canonical_json_bytes


MODEL_BOUNDARIES = {
    "gpt2": ("gelu_local", "gelu_accumulated", "mlp_output", "logits"),
    "llama2": (
        "silu_local",
        "silu_accumulated",
        "swiglu_product",
        "mlp_output",
        "logits",
    ),
}


def _paired_relative_ppl_ci(
    baseline_loss_sums: list[float],
    candidate_loss_sums: list[float],
    label_counts: list[int],
    *,
    seed: int,
    repetitions: int = 2000,
) -> list[float]:
    baseline = np.asarray(baseline_loss_sums, dtype=np.float64)
    candidate = np.asarray(candidate_loss_sums, dtype=np.float64)
    labels = np.asarray(label_counts, dtype=np.float64)
    generator = np.random.default_rng(seed)
    values = []
    for _ in range(repetitions):
        indices = generator.integers(0, baseline.size, size=baseline.size)
        denominator = float(np.sum(labels[indices]))
        baseline_nll = float(np.sum(baseline[indices]) / denominator)
        candidate_nll = float(np.sum(candidate[indices]) / denominator)
        values.append(math.exp(candidate_nll - baseline_nll) - 1.0)
    return [
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
    ]


def _aggregate_summarized_errors(
    summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    count = sum(int(summary["count"]) for summary in summaries)
    squared_error = sum(
        float(summary["rmse"]) ** 2 * int(summary["count"])
        for summary in summaries
    )
    reference_squared = 0.0
    for summary in summaries:
        relative = float(summary["relative_l2"])
        local_squared = (
            float(summary["rmse"]) ** 2 * int(summary["count"])
        )
        if relative:
            reference_squared += local_squared / relative**2
    relative_l2 = (
        math.sqrt(squared_error / reference_squared)
        if reference_squared
        else 0.0
    )
    return {
        "count": count,
        "rmse": math.sqrt(squared_error / count) if count else 0.0,
        "reference_rms": (
            math.sqrt(reference_squared / count) if count else 0.0
        ),
        "mean_abs": float(
            np.average(
                [summary["mean_abs"] for summary in summaries],
                weights=[summary["count"] for summary in summaries],
            )
        ),
        "max_abs": max(float(summary["max_abs"]) for summary in summaries),
        "p95_abs": float(
            np.average(
                [summary["p95_abs"] for summary in summaries],
                weights=[summary["count"] for summary in summaries],
            )
        ),
        "p99_abs": float(
            np.average(
                [summary["p99_abs"] for summary in summaries],
                weights=[summary["count"] for summary in summaries],
            )
        ),
        "relative_l2": relative_l2,
        "cosine_similarity": float(
            np.average(
                [summary["cosine_similarity"] for summary in summaries],
                weights=[summary["count"] for summary in summaries],
            )
        ),
        "cosine_aggregation": (
            "count-weighted sample/layer mean; relative_l2 is exact "
            "from additive squared norms"
        ),
        "percentile_aggregation": (
            "count-weighted mean of per-sample/per-layer histogram "
            "percentiles; max_abs is the exact aggregate maximum"
        ),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_gpt2_resume_identity(
    existing_identity: dict[str, Any],
    current_identity: dict[str, Any],
) -> None:
    if existing_identity != current_identity:
        raise ValueError("GPT-2 run identity does not match resume data")


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                value,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _record_sha256(record: dict[str, Any]) -> str:
    unsigned = dict(record)
    unsigned.pop("record_sha256", None)
    return hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()


def _llama_split_row_sha256(record: dict[str, Any]) -> str:
    unsigned = dict(record)
    unsigned.pop("row_sha256", None)
    encoded = json.dumps(
        unsigned,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _gpt2_cells(
    protocol: dict[str, Any],
    protocol_identity: str,
    output_dir: Path,
    root: Path,
    settings: dict[str, Any],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    import torch
    from huggingface_hub import try_to_load_from_cache
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        from .evaluation_manifests import load_manifest
        from .hermite_batch_evaluator import CircuitFaithfulHermiteEvaluator
        from .matched_gpt2_evaluator import (
            evaluate_encoded_sample,
            evaluate_lambada_encoded_sample,
        )
    except ImportError:
        from evaluation_manifests import load_manifest
        from hermite_batch_evaluator import CircuitFaithfulHermiteEvaluator
        from matched_gpt2_evaluator import (
            evaluate_encoded_sample,
            evaluate_lambada_encoded_sample,
        )

    entry = protocol["models"]["gpt2"]
    cache_dir = settings.get("cache_dir")
    tokenizer = AutoTokenizer.from_pretrained(
        entry["tokenizer"],
        cache_dir=cache_dir,
        local_files_only=bool(settings.get("local_files_only", True)),
    )
    model = AutoModelForCausalLM.from_pretrained(
        entry["model"],
        cache_dir=cache_dir,
        local_files_only=bool(settings.get("local_files_only", True)),
        dtype=torch.float32,
    ).eval()
    model.config.use_cache = False
    tokenizer_cache_file = try_to_load_from_cache(
        entry["tokenizer"],
        "tokenizer.json",
        cache_dir=cache_dir,
        revision=entry.get("tokenizer_revision"),
    )
    tokenizer_revision = None
    if isinstance(tokenizer_cache_file, str):
        cache_parts = Path(tokenizer_cache_file).parts
        if "snapshots" in cache_parts:
            tokenizer_revision = cache_parts[
                cache_parts.index("snapshots") + 1
            ]
    model_identity = {
        "requested_model": entry["model"],
        "requested_tokenizer": entry["tokenizer"],
        "resolved_model_revision": getattr(
            model.config, "_commit_hash", None
        ),
        "resolved_tokenizer_revision": tokenizer_revision,
        "model_config_sha256": hashlib.sha256(
            json.dumps(
                model.config.to_dict(),
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        ).hexdigest(),
        "layer_count": len(model.transformer.h),
        "activation_function": model.config.activation_function,
        "dtype": str(model.dtype),
    }
    controlled = output_dir / "controlled_activation" / "gelu_erf"
    evaluator_entries = []
    for budget in protocol["budgets"]:
        arm = controlled / f"budget{budget}"
        evaluator_entries.append(
            {
                "budget": budget,
                "config_sha256": _sha256(arm / "config.json"),
                "lut_sha256": _sha256(arm / "lut.json"),
                "evaluator": CircuitFaithfulHermiteEvaluator.from_files(
                    arm / "config.json"
                ),
            }
        )
    manifest_identities = {}
    for corpus_id, corpus in protocol["corpora"].items():
        manifest_value = load_manifest(corpus["manifest"])
        if (
            corpus.get("manifest_sha256")
            and corpus["manifest_sha256"]
            != manifest_value["manifest_sha256"]
        ):
            raise ValueError(
                f"protocol manifest hash mismatch for {corpus_id}"
            )
        manifest_identities[corpus_id] = {
            "manifest_sha256": manifest_value["manifest_sha256"],
            "sample_count": manifest_value["sample_count"],
        }
    project_root = Path(__file__).resolve().parents[2]
    implementation_paths = (
        Path(__file__).resolve(),
        project_root / "python_pipeline/formal/matched_gpt2_evaluator.py",
        project_root / "python_pipeline/formal/cross_model_metrics.py",
        project_root / "python_pipeline/formal/evaluation_metrics.py",
        project_root / "python_pipeline/formal/evaluation_manifests.py",
        project_root / "python_pipeline/formal/hermite_batch_evaluator.py",
        project_root / "python_pipeline/formal/activation_spec.py",
        project_root / "python_pipeline/formal/gen_activation_params.py",
        project_root / "python_pipeline/formal/zk_activation_config.py",
        project_root / "python_pipeline/formal/zk_gelu_config.py",
        project_root / "python_pipeline/native/hermite_eval.cpp",
    )
    run_identity = {
        "schema_version": "matched-gpt2-run-identity-v5",
        "protocol_sha256": protocol_identity,
        "model": model_identity,
        "manifests": manifest_identities,
        "precision": protocol["model_precision"],
        "max_length": int(protocol["max_length"]),
        "metric_schema": "matched-cross-model-metrics-v1",
        "layer_boundaries": [
            "gelu_local",
            "gelu_accumulated",
            "mlp_output",
            "logits",
        ],
        "evaluators": [
            {
                key: entry_value[key]
                for key in ("budget", "config_sha256", "lut_sha256")
            }
            for entry_value in evaluator_entries
        ],
        "implementation": {
            path.relative_to(project_root).as_posix(): _sha256(path)
            for path in implementation_paths
        },
        "runtime": native_evaluator_runtime_identity(),
    }
    run_identity_sha256 = hashlib.sha256(
        canonical_json_bytes(run_identity)
    ).hexdigest()
    identity_path = root / "gpt2-run-identity.json"
    if identity_path.is_file():
        existing_identity = json.loads(
            identity_path.read_text(encoding="utf-8")
        )
        _validate_gpt2_resume_identity(existing_identity, run_identity)
    else:
        identity_path.write_bytes(canonical_json_bytes(run_identity))
    if (
        entry.get("model_revision")
        and model_identity["resolved_model_revision"]
        != entry["model_revision"]
    ):
        raise ValueError("GPT-2 resolved model revision mismatch")
    if (
        entry.get("tokenizer_revision")
        and model_identity["resolved_tokenizer_revision"]
        != entry["tokenizer_revision"]
    ):
        raise ValueError("GPT-2 resolved tokenizer revision mismatch")
    cells = []
    signed_records = []
    native_sensitivity = []
    maximum = settings.get("max_samples_per_corpus")
    for corpus_id, corpus in protocol["corpora"].items():
        manifest = load_manifest(corpus["manifest"])
        samples = manifest["samples"]
        if maximum is not None:
            samples = samples[: int(maximum)]
        records_path = root / f"gpt2-{corpus_id}.jsonl"
        records = _load_jsonl(records_path)
        if len(records) > len(samples):
            raise ValueError(f"GPT-2 {corpus_id} has excess resume records")
        for position, record in enumerate(records):
            sample = samples[position]
            if (
                record.get("run_identity_sha256")
                != run_identity_sha256
                or record.get("sample_id") != sample["sample_id"]
                or record.get("manifest_index") != sample["manifest_index"]
                or record.get("text_sha256") != sample["text_sha256"]
            ):
                raise ValueError(
                    f"GPT-2 {corpus_id} resume record {position} "
                    "does not match the manifest prefix"
                )
            if not record.get("skipped") and set(
                record.get("arms", {})
            ) != {
                str(budget) for budget in protocol["budgets"]
            }:
                raise ValueError(
                    f"GPT-2 {corpus_id} resume record has incomplete arms"
                )
            if record.get("record_sha256") != _record_sha256(record):
                raise ValueError(
                    f"GPT-2 {corpus_id} resume record hash mismatch"
                )
            for entry_value in evaluator_entries:
                if record.get("skipped"):
                    break
                arm = record["arms"][str(entry_value["budget"])]
                if (
                    arm.get("config_sha256")
                    != entry_value["config_sha256"]
                    or arm.get("lut_sha256") != entry_value["lut_sha256"]
                ):
                    raise ValueError(
                        f"GPT-2 {corpus_id} resume LUT identity mismatch"
                    )
        for position in range(len(records), len(samples)):
            sample = samples[position]
            original_side = tokenizer.truncation_side
            try:
                tokenizer.truncation_side = manifest.get(
                    "truncation_side", "right"
                )
                encoded = tokenizer(
                    sample["text"],
                    return_tensors="pt",
                    truncation=True,
                    max_length=int(protocol["max_length"]),
                )
            finally:
                tokenizer.truncation_side = original_side
            if int(encoded["input_ids"].shape[1]) < 2:
                record = {
                    "schema_version": "matched-gpt2-skipped-sample-v1",
                    "sample_id": sample["sample_id"],
                    "manifest_index": sample["manifest_index"],
                    "text_sha256": sample["text_sha256"],
                    "token_count": int(encoded["input_ids"].shape[1]),
                    "skipped": True,
                    "skip_reason": "fewer than two tokenizer tokens",
                    "run_identity_sha256": run_identity_sha256,
                }
            else:
                result = evaluate_encoded_sample(
                    model, encoded, evaluator_entries
                )
                record = {
                    "run_identity_sha256": run_identity_sha256,
                    "sample_id": sample["sample_id"],
                    "manifest_index": sample["manifest_index"],
                    "text_sha256": sample["text_sha256"],
                    "skipped": False,
                    **result,
                }
            record["record_sha256"] = _record_sha256(record)
            _append_jsonl(records_path, record)
            records.append(record)
            if position == 0 or (position + 1) % 25 == 0:
                print(
                    f"[GPT-2] {corpus_id} {position + 1}/{len(samples)}",
                    flush=True,
                )
        if len(records) != len(samples):
            raise ValueError(f"GPT-2 {corpus_id} record count mismatch")
        evaluated_records = [
            row for row in records if not row.get("skipped")
        ]
        if not evaluated_records:
            raise ValueError(f"GPT-2 {corpus_id} has no usable samples")
        baseline_loss = sum(
            row["exact_erf_baseline"]["loss_sum"]
            for row in evaluated_records
        )
        baseline_count = sum(
            row["exact_erf_baseline"]["label_count"]
            for row in evaluated_records
        )
        baseline_nll = baseline_loss / baseline_count
        native_rows = [
            row["native_tanh_sensitivity"] for row in evaluated_records
        ]
        native_nll = (
            sum(row["loss_sum"] for row in native_rows)
            / sum(row["label_count"] for row in native_rows)
        )
        native_boundaries = {
            boundary: _aggregate_summarized_errors(
                [
                    layer[boundary]
                    for row in native_rows
                    for layer in row["layers"]
                ]
            )
            for boundary in (
                "gelu_local",
                "gelu_accumulated",
                "mlp_output",
            )
        }
        native_boundaries["logits"] = _aggregate_summarized_errors(
            [row["logits"] for row in native_rows]
        )
        native_layer_boundaries = {
            str(layer_index): {
                boundary: _aggregate_summarized_errors(
                    [
                        row["layers"][layer_index][boundary]
                        for row in native_rows
                    ]
                )
                for boundary in (
                    "gelu_local",
                    "gelu_accumulated",
                    "mlp_output",
                )
            }
            for layer_index in range(len(native_rows[0]["layers"]))
        }
        native_local_relative = native_boundaries["gelu_local"][
            "relative_l2"
        ]
        native_sensitivity.append(
            {
                "corpus": corpus_id,
                "source_sample_count": len(records),
                "evaluated_sample_count": len(evaluated_records),
                "reference": "exact-erf GELU",
                "candidate": "native tanh-approximate GELU",
                "relative_perplexity_change": (
                    math.exp(native_nll - baseline_nll) - 1.0
                ),
                "last_token_top1_agreement": float(
                    np.mean(
                        [
                            row["last_token_top1_match"]
                            for row in native_rows
                        ]
                    )
                ),
                "mean_kl_fp64": (
                    sum(row["kl_sum"] for row in native_rows)
                    / sum(row["kl_count"] for row in native_rows)
                ),
                "mean_top10_overlap": (
                    sum(row["top10_overlap_sum"] for row in native_rows)
                    / sum(row["top10_overlap_count"] for row in native_rows)
                ),
                "boundaries": native_boundaries,
                "layer_boundaries": native_layer_boundaries,
                "propagation_gains": {
                    boundary: (
                        native_boundaries[boundary]["relative_l2"]
                        / native_local_relative
                        if native_local_relative
                        else 0.0
                    )
                    for boundary in (
                        "gelu_accumulated",
                        "mlp_output",
                        "logits",
                    )
                },
            }
        )
        lambada_records: list[dict[str, Any]] = []
        if corpus_id == "lambada1000":
            task_path = root / "gpt2-lambada1000-task.jsonl"
            lambada_records = _load_jsonl(task_path)
            if len(lambada_records) > len(samples):
                raise ValueError("GPT-2 LAMBADA task has excess records")
            for position, record in enumerate(lambada_records):
                if (
                    record.get("run_identity_sha256")
                    != run_identity_sha256
                    or record.get("sample_id")
                    != samples[position]["sample_id"]
                    or record.get("record_sha256")
                    != _record_sha256(record)
                ):
                    raise ValueError(
                        "GPT-2 LAMBADA task resume record mismatch"
                    )
            for position in range(len(lambada_records), len(samples)):
                sample = samples[position]
                original_side = tokenizer.truncation_side
                try:
                    tokenizer.truncation_side = "left"
                    encoded = tokenizer(
                        sample["text"],
                        return_tensors="pt",
                        truncation=True,
                        max_length=int(protocol["max_length"]),
                    )
                finally:
                    tokenizer.truncation_side = original_side
                target_ids = None
                suffix = encoded["input_ids"][0].tolist()
                for candidate in (
                    " " + sample["target"],
                    sample["target"],
                ):
                    candidate_ids = tokenizer(
                        candidate, add_special_tokens=False
                    )["input_ids"]
                    if candidate_ids and suffix[-len(candidate_ids) :] == list(
                        candidate_ids
                    ):
                        target_ids = [int(value) for value in candidate_ids]
                        break
                if target_ids is None:
                    raise ValueError(
                        "GPT-2 LAMBADA target is not retained after encoding"
                    )
                task = evaluate_lambada_encoded_sample(
                    model,
                    encoded,
                    target_ids,
                    evaluator_entries,
                )
                task_record = {
                    "run_identity_sha256": run_identity_sha256,
                    "sample_id": sample["sample_id"],
                    "manifest_index": sample["manifest_index"],
                    **task,
                }
                task_record["record_sha256"] = _record_sha256(
                    task_record
                )
                _append_jsonl(task_path, task_record)
                lambada_records.append(task_record)
                if position == 0 or (position + 1) % 25 == 0:
                    print(
                        "[GPT-2 LAMBADA task] "
                        f"{position + 1}/{len(samples)}",
                        flush=True,
                    )
        for budget in protocol["budgets"]:
            arms = [
                row["arms"][str(budget)] for row in evaluated_records
            ]
            candidate_nll = (
                sum(arm["loss_sum"] for arm in arms)
                / sum(arm["label_count"] for arm in arms)
            )
            relative_ppl = math.exp(candidate_nll - baseline_nll) - 1.0
            boundary_summaries = {
                boundary: _aggregate_summarized_errors(
                    [
                        layer[boundary]
                        for arm in arms
                        for layer in arm["layers"]
                    ]
                )
                for boundary in (
                    "gelu_local",
                    "gelu_accumulated",
                    "mlp_output",
                )
            }
            boundary_summaries["logits"] = _aggregate_summarized_errors(
                [arm["logits"] for arm in arms]
            )
            layer_boundaries = {
                str(layer_index): {
                    boundary: _aggregate_summarized_errors(
                        [
                            arm["layers"][layer_index][boundary]
                            for arm in arms
                        ]
                    )
                    for boundary in (
                        "gelu_local",
                        "gelu_accumulated",
                        "mlp_output",
                    )
                }
                for layer_index in range(len(arms[0]["layers"]))
            }
            local_relative = boundary_summaries["gelu_local"][
                "relative_l2"
            ]
            cell = {
                "model": "gpt2",
                "corpus": corpus_id,
                "budget": budget,
                "source_sample_count": len(records),
                "sample_count": len(evaluated_records),
                "skipped_sample_count": (
                    len(records) - len(evaluated_records)
                ),
                "relative_perplexity_change": relative_ppl,
                "relative_perplexity_change_ci95": _paired_relative_ppl_ci(
                    [
                        row["exact_erf_baseline"]["loss_sum"]
                        for row in evaluated_records
                    ],
                    [arm["loss_sum"] for arm in arms],
                    [int(arm["label_count"]) for arm in arms],
                    seed=20260728 + int(budget),
                ),
                "paired_bootstrap": {
                    "repetitions": 2000,
                    "aggregation": "paired samples, token-weighted NLL",
                },
                "last_token_top1_agreement": float(
                    np.mean(
                        [
                            arm["last_token_top1_match"]
                            for arm in arms
                        ]
                    )
                ),
                "mean_kl_fp64": (
                    sum(arm["kl_sum"] for arm in arms)
                    / sum(arm["kl_count"] for arm in arms)
                ),
                "mean_top10_overlap": (
                    sum(arm["top10_overlap_sum"] for arm in arms)
                    / sum(arm["top10_overlap_count"] for arm in arms)
                ),
                "boundaries": boundary_summaries,
                "layer_boundaries": layer_boundaries,
                "propagation_gains": {
                    boundary: (
                        boundary_summaries[boundary]["relative_l2"]
                        / local_relative
                        if local_relative
                        else 0.0
                    )
                    for boundary in (
                        "gelu_accumulated",
                        "mlp_output",
                        "logits",
                    )
                },
                "result_kind": "production",
            }
            if lambada_records:
                cell["lambada_last_word_accuracy"] = float(
                    np.mean(
                        [
                            row["arms"][str(budget)]["exact_match"]
                            for row in lambada_records
                        ]
                    )
                )
                cell["lambada_baseline_last_word_accuracy"] = float(
                    np.mean(
                        [
                            row["baseline_exact_match"]
                            for row in lambada_records
                        ]
                    )
                )
            cells.append(cell)
            for record, arm in zip(evaluated_records, arms):
                local_rows = [
                    layer["gelu_local"] for layer in arm["layers"]
                ]
                label_count = arm["label_count"]
                signed_records.append(
                    {
                        "model": "gpt2",
                        "corpus": corpus_id,
                        "budget": budget,
                        "sample_index": record["manifest_index"],
                        "delta_nll": (
                            arm["loss_sum"]
                            - record["exact_erf_baseline"]["loss_sum"]
                        )
                        / label_count,
                        "sequence_length": record["token_count"],
                        "label_count": int(label_count),
                        "baseline_nll": (
                            record["exact_erf_baseline"]["loss_sum"]
                            / label_count
                        ),
                        "signed_activation_error": float(
                            np.mean(
                                [
                                    row["signed_mean"]
                                    for row in local_rows
                                ]
                            )
                        ),
                        "absolute_activation_error": float(
                            np.mean([row["mean_abs"] for row in local_rows])
                        ),
                        "layer_activation_errors": {
                            str(layer_index): {
                                "signed_mean": float(
                                    layer_row["signed_mean"]
                                ),
                                "mean_abs": float(layer_row["mean_abs"]),
                            }
                            for layer_index, layer_row in enumerate(
                                local_rows
                            )
                        },
                    }
                )
    return cells, signed_records, native_sensitivity, model_identity


def _llama_source_cells(
    protocol: dict[str, Any],
    identity: str,
    sources: dict[str, str],
    output_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cells = []
    signed_records = []
    signed_sources = protocol["model_evaluation"].get(
        "signed_activation_sources", {}
    )
    signed_sampling = protocol["model_evaluation"][
        "signed_activation_sampling"
    ]
    for corpus_id, value in sorted(sources.items()):
        path = Path(value)
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("corpus_id") != corpus_id:
            raise ValueError(f"LLaMA source corpus mismatch: {path}")
        metadata = json.loads(
            (path.parent / "run_metadata.json").read_text(encoding="utf-8")
        )
        source_identity = metadata["identity"]
        artifact_manifest_path = path.parent / "artifacts.json"
        artifact_manifest = json.loads(
            artifact_manifest_path.read_text(encoding="utf-8")
        )
        artifact_hashes = {
            row["path"]: row["sha256"]
            for row in artifact_manifest.get("artifacts", [])
        }
        required_source_files = {
            "summary.json",
            "baseline.jsonl",
            *(f"budget{budget}.jsonl" for budget in protocol["budgets"]),
        }
        if not required_source_files.issubset(artifact_hashes):
            raise ValueError(
                f"LLaMA artifact manifest is incomplete: {path.parent}"
            )
        for relative in required_source_files:
            if _sha256(path.parent / relative) != artifact_hashes[relative]:
                raise ValueError(
                    f"LLaMA artifact hash mismatch: {path.parent / relative}"
                )
        manifest_path = Path(
            protocol["corpora"][corpus_id]["manifest"]
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            protocol["corpora"][corpus_id].get("manifest_sha256")
            != manifest.get("manifest_sha256")
        ):
            raise ValueError(
                f"protocol manifest hash mismatch for {corpus_id}"
            )
        if (
            source_identity.get("manifest_sha256")
            != manifest.get("manifest_sha256")
            or int(source_identity.get("selected_sample_count", -1))
            != int(manifest.get("sample_count", -2))
            or int(summary.get("sample_count", -1))
            != int(manifest.get("sample_count", -2))
        ):
            raise ValueError(
                f"LLaMA source manifest identity mismatch: {path}"
            )
        signed_metadata_path = Path(signed_sources.get(corpus_id, ""))
        if not signed_metadata_path.is_file():
            raise ValueError(
                f"LLaMA signed activation source is missing: {corpus_id}"
            )
        signed_metadata = json.loads(
            signed_metadata_path.read_text(encoding="utf-8")
        )
        signed_records_path = Path(signed_metadata["records_path"])
        signed_identity_path = Path(
            signed_metadata["run_identity_path"]
        )
        signed_identity = json.loads(
            signed_identity_path.read_text(encoding="utf-8")
        )
        signed_identity_sha256 = _sha256(signed_identity_path)
        if (
            signed_metadata.get("schema_version")
            != "llama-signed-activation-capture-v2"
            or signed_metadata.get("corpus_id") != corpus_id
            or signed_metadata.get("manifest_sha256")
            != manifest["manifest_sha256"]
            or int(signed_metadata.get("sample_count", -1))
            != int(manifest["sample_count"])
            or _sha256(signed_records_path)
            != signed_metadata.get("records_sha256")
            or signed_identity_sha256
            != signed_metadata.get("run_identity_sha256")
            or signed_identity.get("manifest_sha256")
            != manifest["manifest_sha256"]
            or signed_identity.get("corpus_id") != corpus_id
            or int(signed_identity.get("sample_count", -1))
            != int(manifest["sample_count"])
            or int(
                signed_identity.get(
                    "values_per_layer_per_sample", -1
                )
            )
            != int(signed_sampling["values_per_layer_per_sample"])
            or signed_identity.get("sampling")
            != signed_sampling["method"]
            or signed_identity.get("capture_mode")
            != "signed-sample-metrics"
            or signed_identity.get("schema_version")
            != "llama-activation-capture-run-identity-v4"
            or signed_identity.get("protocol_sha256") != identity
            or signed_identity.get("metric_schema_version")
            != "llama-signed-activation-sample-v2"
            or signed_identity.get("capture_implementation")
            != capture_implementation_identity()
            or signed_identity.get("runtime")
            != native_evaluator_runtime_identity()
            or int(
                signed_metadata.get(
                    "values_per_layer_per_sample", -1
                )
            )
            != int(signed_sampling["values_per_layer_per_sample"])
            or signed_metadata.get("sampling")
            != signed_sampling["method"]
        ):
            raise ValueError(
                f"LLaMA signed activation identity mismatch: {corpus_id}"
            )
        signed_model = signed_metadata.get("model", {})
        if (
            signed_identity.get("model") != signed_model
            or signed_identity.get("evaluators")
            != signed_metadata.get("evaluators")
            or signed_model.get("requested_id")
            != protocol["models"]["llama2"]["model"]
            or signed_model.get("tokenizer_requested_id")
            != protocol["models"]["llama2"]["tokenizer"]
            or signed_model.get("resolved_revision")
            != protocol["models"]["llama2"]["model_revision"]
            or signed_model.get("tokenizer_resolved_revision")
            != protocol["models"]["llama2"]["tokenizer_revision"]
        ):
            raise ValueError(
                f"LLaMA signed activation model mismatch: {corpus_id}"
            )
        expected_signed_evaluators = []
        for budget in protocol["budgets"]:
            arm_dir = (
                output_dir
                / "controlled_activation/silu"
                / f"budget{budget}"
            )
            expected_signed_evaluators.append(
                {
                    "budget": int(budget),
                    "config_sha256": _sha256(arm_dir / "config.json"),
                    "lut_sha256": _sha256(arm_dir / "lut.json"),
                }
            )
        if signed_metadata.get("evaluators") != expected_signed_evaluators:
            raise ValueError(
                f"LLaMA signed activation evaluator mismatch: {corpus_id}"
            )
        signed_capture_rows = _load_jsonl(signed_records_path)
        if len(signed_capture_rows) != len(manifest["samples"]):
            raise ValueError(
                f"LLaMA signed activation record count mismatch: {corpus_id}"
            )
        signed_capture = {}
        for expected_sample, row in zip(
            manifest["samples"], signed_capture_rows
        ):
            unsigned = dict(row)
            observed_hash = unsigned.pop("record_sha256", None)
            if (
                row.get("schema_version")
                != "llama-signed-activation-sample-v2"
                or row.get("capture_run_identity_sha256")
                != signed_identity_sha256
                or int(row["manifest_index"])
                != int(expected_sample["manifest_index"])
                or row["sample_id"] != expected_sample["sample_id"]
                or row["text_sha256"] != expected_sample["text_sha256"]
                or observed_hash
                != hashlib.sha256(
                    canonical_json_bytes(unsigned)
                ).hexdigest()
            ):
                raise ValueError(
                    f"LLaMA signed activation row mismatch: {corpus_id}"
                )
            for budget, metrics in row["budgets"].items():
                signed_capture[
                    (int(row["manifest_index"]), int(budget))
                ] = metrics
        if (
            source_identity["model"]["requested_id"]
            != protocol["models"]["llama2"]["model"]
            or source_identity["model"]["resolved_revision"]
            != protocol["models"]["llama2"].get("model_revision")
            or source_identity["model"]["tokenizer_resolved_revision"]
            != protocol["models"]["llama2"].get("tokenizer_revision")
            or int(source_identity["max_length"]) != protocol["max_length"]
            or source_identity["precision"] != "float32"
            or source_identity["patch_layers"] != "all"
            or source_identity["metric_schema_version"]
            != "silu-swiglu-metrics-v2"
        ):
            raise ValueError(f"incompatible LLaMA source identity: {path}")
        source_configs = {
            int(config["budget"]): config
            for config in source_identity["configs"]
        }
        for budget in protocol["budgets"]:
            controlled_config = json.loads(
                (
                    output_dir
                    / "controlled_activation"
                    / "silu"
                    / f"budget{budget}"
                    / "config.json"
                ).read_text(encoding="utf-8")
            )
            source_config = source_configs.get(budget)
            expected_values = {
                "domain": controlled_config["input_range"],
                "scale_in": controlled_config["scale_in"],
                "scale_step": controlled_config["scale_step"],
                "scale_coeff": controlled_config["scale_coeff"],
                "bias": controlled_config["bias"],
            }
            if source_config is None or any(
                source_config[key] != value
                for key, value in expected_values.items()
            ):
                raise ValueError(
                    f"LLaMA source numerical config mismatch: {path}"
                )
        for budget in protocol["budgets"]:
            arm = summary["arms"].get(str(budget))
            if arm is None:
                raise ValueError(f"LLaMA source lacks budget {budget}: {path}")
            boundaries = json.loads(json.dumps(arm["boundaries"]))
            for boundary in boundaries.values():
                if "reference_rms" not in boundary:
                    relative = float(boundary["relative_l2"])
                    boundary["reference_rms"] = (
                        float(boundary["rmse"]) / relative
                        if relative
                        else 0.0
                    )
            layer_boundaries = json.loads(
                json.dumps(arm["layer_boundaries"])
            )
            for layer in layer_boundaries.values():
                for boundary in layer.values():
                    if "relative_l2" not in boundary:
                        continue
                    if "reference_rms" not in boundary:
                        relative = float(boundary["relative_l2"])
                        boundary["reference_rms"] = (
                            float(boundary["rmse"]) / relative
                            if relative
                            else 0.0
                        )
            cell = {
                "model": "llama2",
                "corpus": corpus_id,
                "budget": budget,
                "sample_count": int(summary["sample_count"]),
                "relative_perplexity_change": (
                    float(arm["relative_ppl_change_percent"]) / 100.0
                ),
                "relative_perplexity_change_ci95": [
                    float(value) / 100.0
                    for value in arm["paired_bootstrap"][
                        "relative_ppl_change_percent_ci95"
                    ]
                ],
                "paired_bootstrap": {
                    "repetitions": int(
                        arm["paired_bootstrap"]["repetitions"]
                    ),
                    "aggregation": (
                        "paired samples, token-weighted NLL"
                    ),
                },
                "last_token_top1_agreement": float(
                    arm["last_token_top1_agreement"]
                ),
                "mean_kl_fp64": float(
                    arm["mean_kl_divergence"]
                ),
                "mean_top10_overlap": float(
                    arm["mean_top10_overlap"]
                ),
                "boundaries": boundaries,
                "layer_boundaries": layer_boundaries,
                "propagation_gains": {
                    boundary: (
                        float(
                            boundaries[boundary][
                                "relative_l2"
                            ]
                        )
                        / float(
                            boundaries["silu_local"][
                                "relative_l2"
                            ]
                        )
                    )
                    for boundary in (
                        "silu_accumulated",
                        "swiglu_product",
                        "mlp_output",
                        "logits",
                    )
                },
                "result_kind": "compatible-existing-production",
                "source_path": path.as_posix(),
                "source_sha256": _sha256(path),
                "source_artifacts_path": (
                    artifact_manifest_path.as_posix()
                ),
            }
            if corpus_id == "lambada1000":
                cell["lambada_last_word_accuracy"] = float(
                    arm["lambada_last_word_accuracy"]
                )
                cell["lambada_baseline_last_word_accuracy"] = float(
                    summary["baseline"]["lambada_last_word_accuracy"]
                )
            cells.append(cell)
            baseline_rows = _load_jsonl(path.parent / "baseline.jsonl")
            arm_rows = _load_jsonl(
                path.parent / f"budget{budget}.jsonl"
            )
            if len(baseline_rows) != len(arm_rows):
                raise ValueError(
                    f"LLaMA split record count mismatch: {path.parent}"
                )
            manifest_samples = manifest["samples"]
            if len(baseline_rows) != len(manifest_samples):
                raise ValueError(
                    f"LLaMA source record count does not match manifest: {path}"
                )
            for baseline_row, arm_row in zip(baseline_rows, arm_rows):
                baseline = baseline_row["baseline"]
                arm_record = arm_row["arm"]
                if baseline_row["sample_id"] != arm_row["sample_id"]:
                    raise ValueError("LLaMA split record identity mismatch")
                if (
                    baseline_row.get("row_sha256")
                    != _llama_split_row_sha256(baseline_row)
                    or arm_row.get("row_sha256")
                    != _llama_split_row_sha256(arm_row)
                    or baseline_row.get("record_sha256")
                    != arm_row.get("record_sha256")
                ):
                    raise ValueError(
                        "LLaMA split record hash mismatch"
                    )
                expected_sample = manifest_samples[
                    int(baseline_row["manifest_index"])
                ]
                if (
                    baseline_row["sample_id"] != expected_sample["sample_id"]
                    or baseline_row["text_sha256"]
                    != expected_sample["text_sha256"]
                ):
                    raise ValueError(
                        "LLaMA split record does not match protocol manifest"
                    )
                local = arm_record["boundaries"]["silu_local"]
                label_count = int(arm_record["label_count"])
                signed_metric = signed_capture.get(
                    (int(baseline_row["manifest_index"]), int(budget))
                )
                if signed_metric is None:
                    raise ValueError(
                        "LLaMA signed activation sample/budget is missing"
                    )
                signed_records.append(
                    {
                        "model": "llama2",
                        "corpus": corpus_id,
                        "budget": budget,
                        "sample_index": baseline_row["manifest_index"],
                        "delta_nll": (
                            float(arm_record["loss_sum"])
                            - float(baseline["loss_sum"])
                        )
                        / label_count,
                        "sequence_length": int(baseline_row["token_count"]),
                        "label_count": label_count,
                        "baseline_nll": (
                            float(baseline["loss_sum"]) / label_count
                        ),
                        "signed_activation_error": float(
                            signed_metric["signed_mean"]
                        ),
                        "signed_activation_error_status": (
                            f"{signed_sampling['method']}; "
                            f"{signed_sampling['values_per_layer_per_sample']} "
                            "positions per layer"
                        ),
                        "absolute_activation_error": (
                            float(signed_metric["mean_abs"])
                        ),
                        "layer_activation_errors": (
                            signed_metric["layers"]
                        ),
                        "full_record_absolute_activation_error": (
                            float(local["sum_abs"]) / int(local["count"])
                        ),
                    }
                )
    return cells, signed_records


def run_matched_model_stage(
    protocol: dict[str, Any],
    identity: str,
    output_dir: Path,
) -> None:
    """Bind compatible production sources or emit a deterministic tiny fixture.

    Real GPT-2 execution enters through ``evaluate_encoded_sample`` in
    ``matched_gpt2_evaluator.py``.  Existing LLaMA execution enters through
    ``evaluate_llama_swiglu.py``.  This stage refuses to call historical data
    "matched" unless a protocol explicitly binds the source artifacts.
    """

    root = output_dir / "model_evaluation"
    root.mkdir(parents=True, exist_ok=True)
    settings = protocol.get("model_evaluation", {})

    execute_gpt2 = bool(settings.get("execute_gpt2", False))
    llama_sources = settings.get("llama_sources", {})
    production = execute_gpt2 or bool(llama_sources)
    fixture = not production
    cells = []
    signed_records = []
    native_sensitivity = []
    gpt2_model_identity = None
    if execute_gpt2:
        (
            gpt2_cells,
            gpt2_signed,
            gpt2_native,
            gpt2_model_identity,
        ) = _gpt2_cells(
            protocol, identity, output_dir, root, settings
        )
        cells.extend(gpt2_cells)
        signed_records.extend(gpt2_signed)
        native_sensitivity.extend(gpt2_native)
    if llama_sources:
        llama_cells, llama_signed = _llama_source_cells(
            protocol, identity, llama_sources, output_dir
        )
        cells.extend(llama_cells)
        signed_records.extend(llama_signed)
    generator = np.random.default_rng(
        int(protocol["factorial_mlp"]["seeds"][0])
    )
    fixture_count = max(
        8, min(64, int(protocol["factorial_mlp"]["input_count"]))
    )
    for model_id in (() if production else ("gpt2", "llama2")):
        for corpus_id in protocol["corpora"]:
            for budget in protocol["budgets"]:
                scale = 1.0 / budget
                relative_ppl = float(
                    generator.normal(0.0, scale / 100)
                )
                cells.append(
                    {
                        "model": model_id,
                        "corpus": corpus_id,
                        "budget": budget,
                        "sample_count": fixture_count,
                        "relative_perplexity_change": relative_ppl,
                        "relative_perplexity_change_ci95": [
                            relative_ppl,
                            relative_ppl,
                        ],
                        "last_token_top1_agreement": float(
                            1.0 - min(0.01, scale)
                        ),
                        "mean_kl_fp64": float(scale**2),
                        "mean_top10_overlap": float(
                            1.0 - min(0.1, scale)
                        ),
                        "boundaries": list(MODEL_BOUNDARIES[model_id]),
                        "propagation_gains": {
                            "mlp_output": 1.0,
                            "logits": 1.0,
                        },
                        "layer_boundaries": {
                            "0": {
                                "mlp_output": {
                                    "count": fixture_count,
                                    "rmse": scale,
                                    "reference_rms": 1.0,
                                    "relative_l2": scale,
                                    "cosine_similarity": 1.0,
                                }
                            }
                        },
                        "result_kind": (
                            "fixture" if fixture else "bound-production-source"
                        ),
                    }
                )
                for sample_index in range(fixture_count):
                    activation_error = float(generator.normal(0, scale))
                    signed_records.append(
                        {
                            "model": model_id,
                            "corpus": corpus_id,
                            "budget": budget,
                            "sample_index": sample_index,
                            "delta_nll": float(
                                activation_error * 0.1
                                + generator.normal(0, scale)
                            ),
                            "sequence_length": int(8 + sample_index % 57),
                            "baseline_nll": float(
                                2.5 + generator.normal(0, 0.1)
                            ),
                            "signed_activation_error": activation_error,
                            "absolute_activation_error": abs(
                                activation_error
                            ),
                        }
                    )
    if production:
        expected = {
            (model, corpus, budget)
            for model in ("gpt2", "llama2")
            for corpus in protocol["corpora"]
            for budget in protocol["budgets"]
        }
        observed = {
            (cell["model"], cell["corpus"], cell["budget"])
            for cell in cells
        }
        if observed != expected:
            missing = sorted(expected - observed)
            raise ValueError(
                "production model matrix is incomplete; missing "
                + ", ".join(map(str, missing))
            )
    result = {
        "schema_version": "matched-model-evaluation-index-v1",
        "protocol_sha256": identity,
        "execution_kind": "fixture" if fixture else "production",
        "gpt2_model_identity": gpt2_model_identity,
        "metric_definition": {
            "kl": "explicit FP64 log-softmax",
            "quality": "token-weighted NLL and own-baseline relative PPL",
            "cross_model_propagation": "relative L2 and cosine only",
        },
        "cells": cells,
        "gpt2_native_tanh_sensitivity": native_sensitivity,
        "llama_signed_activation_sources": (
            protocol.get("model_evaluation", {}).get(
                "signed_activation_sources", {}
            )
            if production
            else {}
        ),
    }
    (root / "summary.json").write_bytes(canonical_json_bytes(result))
    (root / "signed_bias_records.json").write_bytes(
        canonical_json_bytes(signed_records)
    )
