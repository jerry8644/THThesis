#!/usr/bin/env python3
"""Capture real LLaMA gate-error/up-projection pairs for mechanism analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

CAPTURE_IMPLEMENTATION_RELATIVES = (
    "python_pipeline/formal/capture_llama_up_branch.py",
    "python_pipeline/formal/evaluate_llama_swiglu.py",
    "python_pipeline/formal/evaluation_manifests.py",
    "python_pipeline/formal/evaluation_metrics.py",
    "python_pipeline/formal/hermite_batch_evaluator.py",
    "python_pipeline/formal/model_evaluation_results.py",
    "python_pipeline/formal/research_result_invariance.py",
    "python_pipeline/formal/activation_spec.py",
    "python_pipeline/formal/gen_activation_params.py",
    "python_pipeline/formal/zk_activation_config.py",
    "python_pipeline/formal/zk_gelu_config.py",
    "python_pipeline/native/hermite_eval.cpp",
)

try:
    from .evaluate_llama_swiglu import (
        _encode,
        _load_evaluators,
        _load_model_and_tokenizer,
        _model_metadata,
        _remove_handles,
        _to_numpy,
        load_manifest,
    )
    from .matched_study_protocol import (
        canonical_json_bytes,
        load_protocol,
        protocol_sha256,
    )
    from .hermite_batch_evaluator import (
        native_evaluator_runtime_identity,
    )
except ImportError:
    from evaluate_llama_swiglu import (
        _encode,
        _load_evaluators,
        _load_model_and_tokenizer,
        _model_metadata,
        _remove_handles,
        _to_numpy,
        load_manifest,
    )
    from matched_study_protocol import (
        canonical_json_bytes,
        load_protocol,
        protocol_sha256,
    )
    from hermite_batch_evaluator import native_evaluator_runtime_identity


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_implementation_identity() -> dict[str, Any]:
    """Bind a capture to every source file that can change its values."""

    project_root = Path(__file__).resolve().parents[2]
    hashes = {
        relative: _sha256(project_root / relative)
        for relative in CAPTURE_IMPLEMENTATION_RELATIVES
    }
    return {
        "schema_version": "llama-activation-capture-implementation-v1",
        "files": hashes,
        "sha256": hashlib.sha256(
            canonical_json_bytes(hashes)
        ).hexdigest(),
    }


def _capture_run_identity(
    *,
    manifest_path: Path,
    manifest: dict[str, Any],
    samples: list[dict[str, Any]],
    model_identity: dict[str, Any],
    evaluator_entries: list[dict[str, Any]],
    values_per_layer: int,
    sample_metrics_only: bool,
    protocol_identity: str,
) -> dict[str, Any]:
    return {
        "schema_version": "llama-activation-capture-run-identity-v4",
        "protocol_sha256": protocol_identity,
        "metric_schema_version": (
            "llama-signed-activation-sample-v2"
            if sample_metrics_only
            else "llama-up-branch-real-trace-v1"
        ),
        "manifest_path": manifest_path.as_posix(),
        "manifest_sha256": manifest["manifest_sha256"],
        "corpus_id": manifest["corpus_id"],
        "sample_count": len(samples),
        "max_length": int(manifest["max_length"]),
        "values_per_layer_per_sample": values_per_layer,
        "sampling": (
            "deterministic evenly spaced activation positions per layer"
        ),
        "capture_mode": (
            "signed-sample-metrics"
            if sample_metrics_only
            else "pooled-up-branch-trace"
        ),
        "capture_implementation": capture_implementation_identity(),
        "runtime": native_evaluator_runtime_identity(),
        "model": model_identity,
        "evaluators": [
            {
                key: entry[key]
                for key in ("budget", "config_sha256", "lut_sha256")
            }
            for entry in evaluator_entries
        ],
    }


def _legacy_metadata_matches_identity(
    metadata: dict[str, Any],
    identity: dict[str, Any],
    metrics_path: Path,
) -> bool:
    return (
        metadata.get("schema_version")
        == "llama-signed-activation-capture-v1"
        and metadata.get("manifest_sha256")
        == identity["manifest_sha256"]
        and metadata.get("corpus_id") in (None, identity["corpus_id"])
        and int(metadata.get("sample_count", -1))
        == identity["sample_count"]
        and int(metadata.get("values_per_layer_per_sample", -1))
        == identity["values_per_layer_per_sample"]
        and metadata.get("sampling") == identity["sampling"]
        and metadata.get("model") == identity["model"]
        and metadata.get("evaluators") == identity["evaluators"]
        and metadata.get("records_sha256") == _sha256(metrics_path)
    )


def _upgrade_legacy_signed_records(
    metrics_path: Path,
    rows: list[dict[str, Any]],
    run_identity_sha256: str,
) -> list[dict[str, Any]]:
    upgraded = []
    for row in rows:
        value = dict(row)
        observed_hash = value.pop("record_sha256", None)
        if observed_hash != hashlib.sha256(
            canonical_json_bytes(value)
        ).hexdigest():
            raise ValueError("legacy signed activation row hash mismatch")
        value["schema_version"] = "llama-signed-activation-sample-v2"
        value["capture_run_identity_sha256"] = run_identity_sha256
        value["record_sha256"] = hashlib.sha256(
            canonical_json_bytes(value)
        ).hexdigest()
        upgraded.append(value)
    temporary = metrics_path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in upgraded:
            handle.write(
                json.dumps(
                    row,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
    os.replace(temporary, metrics_path)
    return upgraded


def _rebind_completed_signed_records(
    metrics_path: Path,
    rows: list[dict[str, Any]],
    *,
    old_identity_sha256: str,
    new_identity_sha256: str,
    transaction_path: Path | None = None,
    old_identity: dict[str, Any] | None = None,
    new_identity: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rebound = []
    for row in rows:
        value = dict(row)
        observed_hash = value.pop("record_sha256", None)
        if (
            value.get("schema_version")
            != "llama-signed-activation-sample-v2"
            or value.get("capture_run_identity_sha256")
            != old_identity_sha256
            or observed_hash
            != hashlib.sha256(
                canonical_json_bytes(value)
            ).hexdigest()
        ):
            raise ValueError(
                "completed signed capture cannot be safely rebound"
            )
        value["capture_run_identity_sha256"] = new_identity_sha256
        value["record_sha256"] = hashlib.sha256(
            canonical_json_bytes(value)
        ).hexdigest()
        rebound.append(value)
    encoded = b"".join(
        canonical_json_bytes(row) for row in rebound
    )
    if transaction_path is not None:
        if old_identity is None or new_identity is None:
            raise ValueError("rebind transaction requires both identities")
        transaction = {
            "schema_version": "signed-capture-rebind-transaction-v1",
            "old_identity": old_identity,
            "old_identity_sha256": old_identity_sha256,
            "new_identity_sha256": new_identity_sha256,
            "old_records_sha256": _sha256(metrics_path),
            "new_records_sha256": hashlib.sha256(encoded).hexdigest(),
        }
        temporary_transaction = transaction_path.with_suffix(".json.tmp")
        temporary_transaction.write_bytes(
            canonical_json_bytes(transaction)
        )
        os.replace(temporary_transaction, transaction_path)
    temporary = metrics_path.with_suffix(".jsonl.tmp")
    with temporary.open("wb") as handle:
        for row in rebound:
            handle.write(canonical_json_bytes(row))
    os.replace(temporary, metrics_path)
    return rebound


def _recover_rebind_transaction(
    transaction_path: Path,
    metrics_path: Path,
    identity_path: Path,
    current_identity: dict[str, Any],
    current_identity_sha256: str,
) -> bool:
    """Recover a crash between row, identity, and metadata promotion."""

    if not transaction_path.is_file():
        return False
    transaction = json.loads(
        transaction_path.read_text(encoding="utf-8")
    )
    if (
        transaction.get("schema_version")
        != "signed-capture-rebind-transaction-v1"
        or transaction.get("new_identity_sha256")
        != current_identity_sha256
    ):
        raise ValueError("signed capture rebind transaction mismatch")
    records_sha256 = _sha256(metrics_path)
    identity_sha256 = _sha256(identity_path)
    old_identity_sha256 = transaction["old_identity_sha256"]
    if (
        records_sha256 == transaction["old_records_sha256"]
        and identity_sha256 == old_identity_sha256
    ):
        transaction_path.unlink()
        return False
    if (
        records_sha256 == transaction["new_records_sha256"]
        and identity_sha256
        in (old_identity_sha256, current_identity_sha256)
    ):
        if identity_sha256 == old_identity_sha256:
            identity_path.write_bytes(
                canonical_json_bytes(current_identity)
            )
        return True
    raise ValueError("signed capture rebind transaction is unrecoverable")


def _identity_rebind_is_safe(
    prior: dict[str, Any],
    current: dict[str, Any],
) -> bool:
    """Allow rebinding only bookkeeping fields, never measured inputs."""

    permitted_changes = {
        "schema_version",
        "protocol_sha256",
        "metric_schema_version",
    }
    prior_bound = {
        key: value
        for key, value in prior.items()
        if key not in permitted_changes
    }
    current_bound = {
        key: value
        for key, value in current.items()
        if key not in permitted_changes
    }
    return prior_bound == current_bound


def capture_sample(
    model,
    tokenizer,
    sample: dict[str, Any],
    evaluator_entries: list[dict[str, Any]],
    *,
    max_length: int,
    values_per_layer: int,
    device: torch.device,
) -> tuple[
    dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]],
    dict[int, dict[str, float | int]],
]:
    """Return sampled (local error, shared up, observed product error)."""

    pending: list[dict[str, Any] | None] = [
        None
    ] * len(model.model.layers)
    captured: dict[
        tuple[int, int],
        tuple[np.ndarray, np.ndarray, np.ndarray],
    ] = {}
    metric_sums = {
        int(entry["budget"]): {
            "count": 0,
            "signed_error_sum": 0.0,
            "absolute_error_sum": 0.0,
            "layers": {
                layer_index: {
                    "count": 0,
                    "signed_error_sum": 0.0,
                    "absolute_error_sum": 0.0,
                }
                for layer_index in range(len(model.model.layers))
            },
        }
        for entry in evaluator_entries
    }
    handles = []
    for layer_index, layer in enumerate(model.model.layers):

        def activation_hook(index: int):
            def hook(_module, inputs, exact_output):
                gate = _to_numpy(inputs[0]).reshape(-1)
                exact = _to_numpy(exact_output).reshape(-1)
                count = min(values_per_layer, gate.size)
                sample_indices = np.linspace(
                    0,
                    gate.size - 1,
                    num=count,
                    dtype=np.int64,
                )
                rows = {}
                for entry in evaluator_entries:
                    candidate = entry["evaluator"].evaluate_numpy(
                        gate[sample_indices]
                    ).reshape(-1)
                    exact_sample = exact[sample_indices]
                    error = (
                        candidate.astype(np.float64)
                        - exact_sample.astype(np.float64)
                    )
                    budget = int(entry["budget"])
                    metric_sums[budget]["count"] += int(error.size)
                    metric_sums[budget]["signed_error_sum"] += float(
                        np.sum(error)
                    )
                    metric_sums[budget]["absolute_error_sum"] += float(
                        np.sum(np.abs(error))
                    )
                    layer_metrics = metric_sums[budget]["layers"][index]
                    layer_metrics["count"] += int(error.size)
                    layer_metrics["signed_error_sum"] += float(np.sum(error))
                    layer_metrics["absolute_error_sum"] += float(
                        np.sum(np.abs(error))
                    )
                    rows[budget] = (
                        candidate.astype(np.float32),
                        exact_sample.astype(np.float32),
                    )
                pending[index] = {
                    "rows": rows,
                    "sample_indices": sample_indices,
                }

            return hook

        def up_hook(index: int):
            def hook(_module, _inputs, output):
                state = pending[index]
                if state is None:
                    raise RuntimeError("up projection preceded activation capture")
                up = _to_numpy(output).reshape(-1)
                state["sampled_up"] = up[
                    state["sample_indices"]
                ].astype(np.float32)

            return hook

        def product_hook(index: int):
            def hook(_module, inputs):
                state = pending[index]
                if state is None or "sampled_up" not in state:
                    raise RuntimeError("product preceded complete gate/up capture")
                exact_product = _to_numpy(inputs[0]).reshape(-1)[
                    state["sample_indices"]
                ].astype(np.float32)
                sampled_up = state["sampled_up"]
                for budget, (candidate, exact) in state["rows"].items():
                    local_error = candidate - exact
                    product_error = (
                        candidate * sampled_up - exact_product
                    ).astype(np.float32)
                    captured[(budget, index)] = (
                        local_error,
                        sampled_up,
                        product_error,
                    )
                pending[index] = None

            return hook

        handles.append(
            layer.mlp.act_fn.register_forward_hook(
                activation_hook(layer_index)
            )
        )
        handles.append(
            layer.mlp.up_proj.register_forward_hook(up_hook(layer_index))
        )
        handles.append(
            layer.mlp.down_proj.register_forward_pre_hook(
                product_hook(layer_index)
            )
        )
    encoded = _encode(
        tokenizer,
        sample["text"],
        max_length=max_length,
        truncation_side="right",
        device=device,
    )
    try:
        with torch.inference_mode():
            model(**encoded, use_cache=False)
    finally:
        _remove_handles(handles)
    if any(value is not None for value in pending):
        raise RuntimeError("incomplete LLaMA up-branch capture")
    return captured, metric_sums


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer")
    parser.add_argument("--config", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional manifest prefix limit; 0 uses the full manifest.",
    )
    parser.add_argument("--values-per-layer", type=int, default=2048)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument(
        "--sample-metrics-only",
        action="store_true",
        help=(
            "Write resumable per-sample signed/absolute local-error metrics "
            "without retaining the pooled NPZ trace."
        ),
    )
    parser.add_argument(
        "--rebind-completed-identity",
        action="store_true",
        help=(
            "Explicitly migrate a fully hashed completed capture to a "
            "new run-identity schema without recomputing signed metrics."
        ),
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    study_protocol = load_protocol(args.protocol)
    study_identity = protocol_sha256(study_protocol)
    manifest_path = Path(args.manifest)
    manifest = load_manifest(manifest_path)
    samples = (
        manifest["samples"][: args.max_samples]
        if args.max_samples > 0
        else manifest["samples"]
    )
    if not samples:
        raise ValueError("capture requires at least one sample")
    entries = _load_evaluators(args.config, workers=1)
    tokenizer_id = args.tokenizer or args.model
    model, tokenizer = _load_model_and_tokenizer(
        args.model,
        tokenizer_id,
        args.device,
    )
    model_identity = _model_metadata(
        args.model,
        tokenizer_id,
        model,
        tokenizer,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "signed_activation_metrics.jsonl"
    metadata_path = output_dir / "signed_capture_metadata.json"
    run_identity = _capture_run_identity(
        manifest_path=manifest_path,
        manifest=manifest,
        samples=samples,
        model_identity=model_identity,
        evaluator_entries=entries,
        values_per_layer=args.values_per_layer,
        sample_metrics_only=args.sample_metrics_only,
        protocol_identity=study_identity,
    )
    run_identity_sha256 = hashlib.sha256(
        canonical_json_bytes(run_identity)
    ).hexdigest()
    identity_path = output_dir / "capture_run_identity.json"
    transaction_path = output_dir / "capture_rebind_transaction.json"
    if (
        args.sample_metrics_only
        and identity_path.is_file()
        and metrics_path.is_file()
    ):
        _recover_rebind_transaction(
            transaction_path,
            metrics_path,
            identity_path,
            run_identity,
            run_identity_sha256,
        )
    legacy_migration_allowed = False
    rebind_from_identity_sha256 = None
    if identity_path.is_file():
        prior_identity = json.loads(
            identity_path.read_text(encoding="utf-8")
        )
        prior_identity_sha256 = _sha256(identity_path)
        if prior_identity != run_identity:
            if not args.rebind_completed_identity:
                raise ValueError("capture run identity mismatch")
            if not _identity_rebind_is_safe(
                prior_identity, run_identity
            ):
                raise ValueError(
                    "capture identity rebind may only change schema, "
                    "protocol, or metric-schema bookkeeping"
                )
            if args.sample_metrics_only:
                prior_metadata = (
                    json.loads(metadata_path.read_text(encoding="utf-8"))
                    if metadata_path.is_file()
                    else {}
                )
                if (
                    prior_metadata.get("schema_version")
                    != "llama-signed-activation-capture-v2"
                    or prior_metadata.get("run_identity_sha256")
                    != prior_identity_sha256
                    or prior_metadata.get("records_sha256")
                    != _sha256(metrics_path)
                    or int(prior_metadata.get("sample_count", -1))
                    != len(samples)
                ):
                    raise ValueError(
                        "completed capture cannot be safely rebound"
                    )
                rebind_from_identity_sha256 = prior_identity_sha256
            else:
                identity_path.write_bytes(
                    canonical_json_bytes(run_identity)
                )
        if metrics_path.is_file() and metadata_path.is_file():
            legacy_migration_allowed = _legacy_metadata_matches_identity(
                json.loads(metadata_path.read_text(encoding="utf-8")),
                run_identity,
                metrics_path,
            )
    else:
        if metrics_path.is_file() and metrics_path.stat().st_size:
            if not metadata_path.is_file() or not _legacy_metadata_matches_identity(
                json.loads(metadata_path.read_text(encoding="utf-8")),
                run_identity,
                metrics_path,
            ):
                raise ValueError(
                    "legacy signed capture lacks a matching completed identity"
                )
            legacy_migration_allowed = True
        identity_path.write_bytes(canonical_json_bytes(run_identity))
    existing_metrics = []
    if args.sample_metrics_only and metrics_path.is_file():
        existing_metrics = [
            json.loads(line)
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if rebind_from_identity_sha256 is not None:
            existing_metrics = _rebind_completed_signed_records(
                metrics_path,
                existing_metrics,
                old_identity_sha256=rebind_from_identity_sha256,
                new_identity_sha256=run_identity_sha256,
                transaction_path=transaction_path,
                old_identity=prior_identity,
                new_identity=run_identity,
            )
            # The old metadata remains the commit marker while rows are
            # rewritten. Replace the identity only after every row validates;
            # final metadata is written last below.
            identity_path.write_bytes(canonical_json_bytes(run_identity))
        legacy_rows = [
            "capture_run_identity_sha256" not in row
            for row in existing_metrics
        ]
        if any(legacy_rows):
            if not all(legacy_rows) or not legacy_migration_allowed:
                raise ValueError(
                    "signed activation capture contains mixed run identities"
                )
            existing_metrics = _upgrade_legacy_signed_records(
                metrics_path,
                existing_metrics,
                run_identity_sha256,
            )
        for index, row in enumerate(existing_metrics):
            unsigned = dict(row)
            observed_hash = unsigned.pop("record_sha256", None)
            if (
                index >= len(samples)
                or row.get("schema_version")
                != "llama-signed-activation-sample-v2"
                or row.get("capture_run_identity_sha256")
                != run_identity_sha256
                or int(row["manifest_index"])
                != int(samples[index]["manifest_index"])
                or row["sample_id"] != samples[index]["sample_id"]
                or row["text_sha256"] != samples[index]["text_sha256"]
                or observed_hash
                != hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()
            ):
                raise ValueError("signed activation capture resume mismatch")
    chunks: dict[tuple[int, int, str], list[np.ndarray]] = {}
    mode = "a" if existing_metrics else "w"
    metrics_handle = (
        metrics_path.open(mode, encoding="utf-8")
        if args.sample_metrics_only
        else None
    )
    for sample_index in range(len(existing_metrics), len(samples)):
        sample = samples[sample_index]
        sample_rows, sample_metrics = capture_sample(
            model,
            tokenizer,
            sample,
            entries,
            max_length=int(manifest["max_length"]),
            values_per_layer=args.values_per_layer,
            device=torch.device(args.device),
        )
        if metrics_handle is not None:
            record = {
                "schema_version": "llama-signed-activation-sample-v2",
                "capture_run_identity_sha256": run_identity_sha256,
                "manifest_index": int(sample["manifest_index"]),
                "sample_id": sample["sample_id"],
                "text_sha256": sample["text_sha256"],
                "budgets": {
                    str(budget): {
                        "count": int(values["count"]),
                        "signed_error_sum": float(
                            values["signed_error_sum"]
                        ),
                        "absolute_error_sum": float(
                            values["absolute_error_sum"]
                        ),
                        "signed_mean": (
                            float(values["signed_error_sum"])
                            / int(values["count"])
                        ),
                        "mean_abs": (
                            float(values["absolute_error_sum"])
                            / int(values["count"])
                        ),
                        "layers": {
                            str(layer): {
                                "count": int(layer_values["count"]),
                                "signed_mean": (
                                    float(
                                        layer_values["signed_error_sum"]
                                    )
                                    / int(layer_values["count"])
                                ),
                                "mean_abs": (
                                    float(
                                        layer_values[
                                            "absolute_error_sum"
                                        ]
                                    )
                                    / int(layer_values["count"])
                                ),
                            }
                            for layer, layer_values in sorted(
                                values["layers"].items()
                            )
                        },
                    }
                    for budget, values in sample_metrics.items()
                },
            }
            record["record_sha256"] = hashlib.sha256(
                canonical_json_bytes(record)
            ).hexdigest()
            metrics_handle.write(
                json.dumps(
                    record,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
            metrics_handle.flush()
        else:
            for (budget, layer), (error, up, product) in sample_rows.items():
                chunks.setdefault((budget, layer, "error"), []).append(error)
                chunks.setdefault((budget, layer, "up"), []).append(up)
                chunks.setdefault((budget, layer, "product"), []).append(product)
        if (
            sample_index == 0
            or sample_index + 1 == len(samples)
            or (
                args.progress_every > 0
                and (sample_index + 1) % args.progress_every == 0
            )
        ):
            print(
                f"[Up capture] {sample_index + 1}/{len(samples)}",
                flush=True,
            )
    if metrics_handle is not None:
        metrics_handle.close()
    arrays = {
        f"budget{budget}_layer{layer}_{kind}": np.concatenate(values)
        for (budget, layer, kind), values in chunks.items()
    }
    if args.sample_metrics_only:
        metadata = {
            "schema_version": "llama-signed-activation-capture-v2",
            "manifest_path": manifest_path.as_posix(),
            "manifest_sha256": manifest["manifest_sha256"],
            "corpus_id": manifest["corpus_id"],
            "sample_count": len(samples),
            "values_per_layer_per_sample": args.values_per_layer,
            "sampling": (
                "deterministic evenly spaced activation positions per layer"
            ),
            "model": model_identity,
            "evaluators": [
                {
                    key: entry[key]
                    for key in (
                        "budget",
                        "config_sha256",
                        "lut_sha256",
                    )
                }
                for entry in entries
            ],
            "records_path": metrics_path.as_posix(),
            "records_sha256": _sha256(metrics_path),
            "run_identity_path": identity_path.as_posix(),
            "run_identity_sha256": run_identity_sha256,
        }
        metadata_path.write_bytes(canonical_json_bytes(metadata))
        if transaction_path.is_file():
            transaction_path.unlink()
        return 0
    trace_path = output_dir / "real_trace.npz"
    np.savez_compressed(trace_path, **arrays)
    metadata = {
        "schema_version": "llama-up-branch-real-trace-v1",
        "manifest_path": manifest_path.as_posix(),
        "manifest_sha256": manifest["manifest_sha256"],
        "corpus_id": manifest["corpus_id"],
        "sample_count": len(samples),
        "sample_ids": [sample["sample_id"] for sample in samples],
        "values_per_layer_per_sample": args.values_per_layer,
        "sampling": (
            "deterministic evenly spaced activation positions per layer"
        ),
        "model": model_identity,
        "budgets": sorted(int(entry["budget"]) for entry in entries),
        "evaluators": [
            {
                key: entry[key]
                for key in ("budget", "config_sha256", "lut_sha256")
            }
            for entry in entries
        ],
        "layer_count": len(model.model.layers),
        "trace_path": trace_path.as_posix(),
        "trace_sha256": _sha256(trace_path),
        "run_identity_path": identity_path.as_posix(),
        "run_identity_sha256": run_identity_sha256,
    }
    (output_dir / "real_trace_metadata.json").write_bytes(
        canonical_json_bytes(metadata)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
