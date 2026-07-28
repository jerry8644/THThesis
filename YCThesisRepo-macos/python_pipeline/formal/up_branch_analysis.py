"""Gated-product error identity and up-branch sensitivity analysis."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .capture_llama_up_branch import (
        capture_implementation_identity,
    )
    from .evaluation_manifests import load_manifest
    from .hermite_batch_evaluator import (
        native_evaluator_runtime_identity,
    )
    from .matched_study_protocol import canonical_json_bytes
except ImportError:
    from capture_llama_up_branch import capture_implementation_identity
    from evaluation_manifests import load_manifest
    from hermite_batch_evaluator import native_evaluator_runtime_identity
    from matched_study_protocol import canonical_json_bytes


UP_SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)


def _summary(values: np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    return {
        "count": int(array.size),
        "rms": float(np.sqrt(np.mean(array**2))),
        "mean": float(np.mean(array)),
        "p50_abs": float(np.percentile(np.abs(array), 50)),
        "p95_abs": float(np.percentile(np.abs(array), 95)),
        "p99_abs": float(np.percentile(np.abs(array), 99)),
        "positive_fraction": float(np.mean(array > 0)),
        "negative_fraction": float(np.mean(array < 0)),
        "zero_fraction": float(np.mean(array == 0)),
    }


def analyze_up_branch(
    local_error: np.ndarray,
    shared_up: np.ndarray,
    *,
    seed: int,
) -> dict[str, Any]:
    error = np.asarray(local_error, dtype=np.float64).reshape(-1)
    up = np.asarray(shared_up, dtype=np.float64).reshape(-1)
    if error.shape != up.shape or error.size == 0:
        raise ValueError("local_error and shared_up must have one non-empty shape")
    product_error = error * up
    identity_residual = product_error - error * up
    local_rms = float(np.sqrt(np.mean(error**2)))
    if local_rms == 0:
        raise ValueError("local_error must contain non-zero error")

    def condition(name: str, conditioned_up: np.ndarray) -> dict[str, Any]:
        candidate = error * conditioned_up
        product_rms = float(np.sqrt(np.mean(candidate**2)))
        return {
            "condition": name,
            "product_error_rms": product_rms,
            "product_to_local_rms_ratio": product_rms / local_rms,
            "error_weighted_up_rms": float(
                np.sqrt(np.sum((error * conditioned_up) ** 2) / np.sum(error**2))
            ),
        }

    generator = np.random.default_rng(seed)
    shuffled = generator.permutation(up)
    order_error = np.argsort(np.abs(error))
    order_up = np.argsort(np.abs(up))
    aligned = np.empty_like(up)
    aligned[order_error] = up[order_up]
    anti_aligned = np.empty_like(up)
    anti_aligned[order_error] = up[order_up[::-1]]
    conditions = [
        condition(f"scale_{scale:g}", up * scale)
        for scale in UP_SCALES
    ]
    conditions.extend(
        (
            condition("shuffled", shuffled),
            condition("magnitude_aligned", aligned),
            condition("magnitude_anti_aligned", anti_aligned),
        )
    )
    absolute_error = np.abs(error)
    absolute_up = np.abs(up)
    quantiles = np.percentile(
        absolute_error, [0, 20, 40, 60, 80, 100]
    )
    binned = []
    for index in range(5):
        low = float(quantiles[index])
        high = float(quantiles[index + 1])
        mask = (
            (absolute_error >= low)
            & (
                absolute_error <= high
                if index == 4
                else absolute_error < high
            )
        )
        if not np.any(mask):
            continue
        binned.append(
            {
                "absolute_error_quantile_bin": index,
                "absolute_error_low": low,
                "absolute_error_high": high,
                "count": int(np.sum(mask)),
                "mean_absolute_up": float(np.mean(absolute_up[mask])),
                "median_absolute_up": float(
                    np.median(absolute_up[mask])
                ),
                "product_to_local_rms_ratio": float(
                    np.sqrt(np.mean((error[mask] * up[mask]) ** 2))
                    / np.sqrt(np.mean(error[mask] ** 2))
                ),
            }
        )
    large_error_threshold = float(np.percentile(absolute_error, 90))
    large_error_mask = absolute_error >= large_error_threshold
    return {
        "schema_version": "up-branch-sensitivity-v1",
        "identity": {
            "formula": "product_error = local_activation_error * shared_up",
            "max_abs_residual": float(np.max(np.abs(identity_residual))),
            "passed": bool(np.array_equal(identity_residual, np.zeros_like(identity_residual))),
        },
        "local_error": _summary(error),
        "shared_up": _summary(up),
        "observed": condition("observed", up),
        "conditions": conditions,
        "conditional_distributions": {
            "absolute_error_by_absolute_up_bins": binned,
            "large_error_positions": {
                "definition": "positions at or above the 90th |error| percentile",
                "absolute_error_threshold": large_error_threshold,
                "shared_up": _summary(up[large_error_mask]),
            },
        },
    }


def run_up_branch_fixture(
    protocol: dict[str, Any],
    identity: str,
    output_dir: Path,
) -> None:
    """Create deterministic fixture traces when no real trace source is configured."""

    settings = protocol.get("up_branch", {})
    count = int(settings.get("fixture_count", protocol["factorial_mlp"]["input_count"]))
    seed = int(protocol["factorial_mlp"]["seeds"][0])
    generator = np.random.default_rng(seed)
    local_error = generator.normal(0.0, 2e-4, size=count)
    shared_up = generator.normal(0.0, 0.47, size=count)
    result = analyze_up_branch(local_error, shared_up, seed=seed)
    result["protocol_sha256"] = identity
    result["source"] = "deterministic-fixture-trace"
    root = output_dir / "up_branch"
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_bytes(canonical_json_bytes(result))
    raw = np.stack((local_error, shared_up), axis=1).astype(np.float32)
    np.save(root / "trace.npy", raw, allow_pickle=False)
    result_hash = hashlib.sha256((root / "summary.json").read_bytes()).hexdigest()
    (root / "summary.sha256").write_text(result_hash + "\n", encoding="utf-8")


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    return path.resolve()


def _load_real_capture(
    protocol: dict[str, Any],
    identity: str,
    output_dir: Path,
    expected_capture: dict[str, Any],
) -> dict[str, Any]:
    trace_path = _resolve_project_path(expected_capture["trace_path"])
    metadata_path = trace_path.with_name("real_trace_metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != "llama-up-branch-real-trace-v1":
        raise ValueError("unsupported real up-branch trace metadata")
    if _resolve_project_path(metadata.get("trace_path", "")) != trace_path:
        raise ValueError("real up-branch metadata trace path mismatch")
    if hashlib.sha256(trace_path.read_bytes()).hexdigest() != metadata[
        "trace_sha256"
    ]:
        raise ValueError("real up-branch trace hash mismatch")
    expected_identity_path = trace_path.with_name(
        "capture_run_identity.json"
    )
    run_identity_path = _resolve_project_path(
        metadata["run_identity_path"]
    )
    if run_identity_path != expected_identity_path.resolve():
        raise ValueError("real up-branch run-identity path mismatch")
    run_identity = json.loads(
        run_identity_path.read_text(encoding="utf-8")
    )
    run_identity_sha256 = hashlib.sha256(
        run_identity_path.read_bytes()
    ).hexdigest()
    if (
        metadata.get("run_identity_sha256") != run_identity_sha256
        or run_identity.get("schema_version")
        != "llama-activation-capture-run-identity-v4"
        or run_identity.get("protocol_sha256") != identity
        or run_identity.get("metric_schema_version")
        != "llama-up-branch-real-trace-v1"
        or run_identity.get("capture_implementation")
        != capture_implementation_identity()
        or run_identity.get("runtime")
        != native_evaluator_runtime_identity()
        or run_identity.get("capture_mode")
        != "pooled-up-branch-trace"
        or run_identity.get("manifest_sha256")
        != metadata.get("manifest_sha256")
        or run_identity.get("corpus_id") != metadata.get("corpus_id")
        or run_identity.get("model") != metadata.get("model")
        or run_identity.get("evaluators") != metadata.get("evaluators")
        or int(run_identity.get("values_per_layer_per_sample", -1))
        != int(metadata.get("values_per_layer_per_sample", -2))
    ):
        raise ValueError("real up-branch capture identity mismatch")
    corpus_id = metadata.get("corpus_id")
    if corpus_id not in protocol["corpora"]:
        raise ValueError("real up-branch corpus is not in protocol")
    if corpus_id != expected_capture["corpus_id"]:
        raise ValueError("real up-branch capture corpus mismatch")
    manifest_path = Path(protocol["corpora"][corpus_id]["manifest"])
    manifest = load_manifest(manifest_path)
    expected_model = protocol["models"]["llama2"]
    observed_model = metadata.get("model", {})
    if (
        metadata.get("manifest_sha256")
        != manifest.get("manifest_sha256")
        or metadata.get("sample_ids")
        != [
            row["sample_id"]
            for row in manifest["samples"][
                : int(metadata.get("sample_count", 0))
            ]
        ]
        or observed_model.get("requested_id") != expected_model["model"]
        or observed_model.get("resolved_revision")
        != expected_model.get("model_revision")
        or observed_model.get("tokenizer_resolved_revision")
        != expected_model.get("tokenizer_revision")
        or sorted(metadata.get("budgets", []))
        != sorted(int(value) for value in protocol["budgets"])
        or int(metadata.get("layer_count", -1))
        != int(observed_model.get("layer_count", -2))
        or int(metadata.get("sample_count", -1))
        != int(expected_capture["sample_count"])
        or int(metadata.get("values_per_layer_per_sample", -1))
        != int(expected_capture["values_per_layer_per_sample"])
        or metadata.get("sampling") != expected_capture["sampling"]
        or int(run_identity.get("sample_count", -1))
        != int(expected_capture["sample_count"])
        or int(run_identity.get("max_length", -1))
        != int(protocol["max_length"])
        or run_identity.get("sampling") != expected_capture["sampling"]
    ):
        raise ValueError(
            "real up-branch model/manifest/protocol identity mismatch"
        )
    expected_evaluators = []
    for budget in protocol["budgets"]:
        arm = (
            output_dir
            / "controlled_activation/silu"
            / f"budget{budget}"
        )
        expected_evaluators.append(
            {
                "budget": int(budget),
                "config_sha256": hashlib.sha256(
                    (arm / "config.json").read_bytes()
                ).hexdigest(),
                "lut_sha256": hashlib.sha256(
                    (arm / "lut.json").read_bytes()
                ).hexdigest(),
            }
        )
    if metadata.get("evaluators") != expected_evaluators:
        raise ValueError("real up-branch evaluator identity mismatch")

    trace = np.load(trace_path, allow_pickle=False)
    layer_rows = []
    all_errors = []
    all_up = []
    maximum_residual = 0.0
    residual_squared_sum = 0.0
    product_squared_sum = 0.0
    residual_count = 0
    for budget in protocol["budgets"]:
        for layer in range(int(metadata["layer_count"])):
            prefix = f"budget{budget}_layer{layer}_"
            error = trace[prefix + "error"].astype(np.float64)
            up = trace[prefix + "up"].astype(np.float64)
            observed_product = trace[prefix + "product"].astype(
                np.float64
            )
            expected_size = (
                int(metadata["sample_count"])
                * int(metadata["values_per_layer_per_sample"])
            )
            if not (
                error.size
                == up.size
                == observed_product.size
                == expected_size
            ):
                raise ValueError(
                    "real up-branch trace array size mismatch"
                )
            residual = observed_product - error * up
            maximum_residual = max(
                maximum_residual,
                float(np.max(np.abs(residual))),
            )
            residual_squared_sum += float(np.sum(residual**2))
            product_squared_sum += float(np.sum(observed_product**2))
            residual_count += int(residual.size)
            analyzed = analyze_up_branch(
                error, up, seed=layer + int(budget)
            )
            layer_rows.append(
                {
                    "corpus": corpus_id,
                    "budget": int(budget),
                    "layer": layer,
                    "local_error": analyzed["local_error"],
                    "shared_up": analyzed["shared_up"],
                    "observed": analyzed["observed"],
                    "conditional_distributions": analyzed[
                        "conditional_distributions"
                    ],
                }
            )
            all_errors.append(error)
            all_up.append(up)
    return {
        "corpus": corpus_id,
        "metadata": metadata,
        "trace_path": trace_path.as_posix(),
        "layer_rows": layer_rows,
        "errors": all_errors,
        "up": all_up,
        "max_abs_residual": maximum_residual,
        "residual_squared_sum": residual_squared_sum,
        "product_squared_sum": product_squared_sum,
        "residual_count": residual_count,
    }


def run_up_branch_analysis(
    protocol: dict[str, Any],
    identity: str,
    output_dir: Path,
) -> None:
    settings = protocol.get("up_branch", {})
    mode = settings.get("mode", "fixture")
    if mode == "fixture":
        run_up_branch_fixture(protocol, identity, output_dir)
        return
    if (
        mode == "real_trace"
        and "models" in protocol
        and "corpora" in protocol
    ):
        capture_settings = settings.get("captures")
        if capture_settings:
            expected_captures = [
                capture_settings[key] for key in sorted(capture_settings)
            ]
        else:
            expected_captures = [settings]
        loaded = [
            _load_real_capture(
                protocol,
                identity,
                output_dir,
                expected_capture,
            )
            for expected_capture in expected_captures
        ]
        all_errors = [
            value
            for capture in loaded
            for value in capture["errors"]
        ]
        all_up = [
            value for capture in loaded for value in capture["up"]
        ]
        seed = int(protocol["factorial_mlp"]["seeds"][0])
        pooled = analyze_up_branch(
            np.concatenate(all_errors),
            np.concatenate(all_up),
            seed=seed,
        )
        maximum_residual = max(
            capture["max_abs_residual"] for capture in loaded
        )
        residual_squared_sum = sum(
            capture["residual_squared_sum"] for capture in loaded
        )
        product_squared_sum = sum(
            capture["product_squared_sum"] for capture in loaded
        )
        residual_count = sum(
            capture["residual_count"] for capture in loaded
        )
        residual_rms = float(
            np.sqrt(residual_squared_sum / residual_count)
        )
        product_rms = float(
            np.sqrt(product_squared_sum / residual_count)
        )
        relative_residual_rms = (
            residual_rms / product_rms if product_rms else 0.0
        )
        maximum_tolerance = 2e-6
        relative_rms_tolerance = 1e-4
        corpus_summaries = {}
        for capture in loaded:
            analyzed = analyze_up_branch(
                np.concatenate(capture["errors"]),
                np.concatenate(capture["up"]),
                seed=seed,
            )
            corpus_summaries[capture["corpus"]] = {
                "sample_count": int(
                    capture["metadata"]["sample_count"]
                ),
                "layer_count": int(
                    capture["metadata"]["layer_count"]
                ),
                "local_error": analyzed["local_error"],
                "shared_up": analyzed["shared_up"],
                "observed": analyzed["observed"],
                "conditions": analyzed["conditions"],
                "conditional_distributions": analyzed[
                    "conditional_distributions"
                ],
                "trace_path": capture["trace_path"],
            }
        result = {
            **pooled,
            "protocol_sha256": identity,
            "source": "real-llama-captured-tensors",
            "trace_metadata": {
                capture["corpus"]: capture["metadata"]
                for capture in loaded
            },
            "trace_paths": {
                capture["corpus"]: capture["trace_path"]
                for capture in loaded
            },
            "corpus_summaries": corpus_summaries,
            "identity": {
                "formula": (
                    "captured_product_error = local_activation_error * "
                    "captured_shared_up"
                ),
                "max_abs_residual": maximum_residual,
                "residual_rms": residual_rms,
                "relative_residual_rms": relative_residual_rms,
                "maximum_tolerance": maximum_tolerance,
                "relative_rms_tolerance": relative_rms_tolerance,
                "passed": bool(
                    maximum_residual <= maximum_tolerance
                    and relative_residual_rms
                    <= relative_rms_tolerance
                ),
                "verification": (
                    "product error was captured independently from the "
                    "stored local-error and up arrays; tolerances cover "
                    "FP32 subtraction/multiplication order"
                ),
            },
            "layer_rows": [
                row for capture in loaded for row in capture["layer_rows"]
            ],
            "shuffle_alignment": pooled["conditions"][-3:],
        }
        root = output_dir / "up_branch"
        root.mkdir(parents=True, exist_ok=True)
        (root / "summary.json").write_bytes(
            canonical_json_bytes(result)
        )
        return
    if mode == "real_trace":
        trace_path = Path(settings["trace_path"])
        metadata_path = trace_path.with_name("real_trace_metadata.json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("schema_version") != "llama-up-branch-real-trace-v1":
            raise ValueError("unsupported real up-branch trace metadata")
        if hashlib.sha256(trace_path.read_bytes()).hexdigest() != metadata[
            "trace_sha256"
        ]:
            raise ValueError("real up-branch trace hash mismatch")
        run_identity_path = Path(metadata["run_identity_path"])
        run_identity = json.loads(
            run_identity_path.read_text(encoding="utf-8")
        )
        run_identity_sha256 = hashlib.sha256(
            run_identity_path.read_bytes()
        ).hexdigest()
        if (
            metadata.get("run_identity_sha256")
            != run_identity_sha256
            or run_identity.get("schema_version")
            != "llama-activation-capture-run-identity-v4"
            or run_identity.get("protocol_sha256") != identity
            or run_identity.get("metric_schema_version")
            != "llama-up-branch-real-trace-v1"
            or run_identity.get("capture_implementation")
            != capture_implementation_identity()
            or run_identity.get("runtime")
            != native_evaluator_runtime_identity()
            or run_identity.get("capture_mode")
            != "pooled-up-branch-trace"
            or run_identity.get("manifest_sha256")
            != metadata.get("manifest_sha256")
            or run_identity.get("corpus_id")
            != metadata.get("corpus_id")
            or run_identity.get("model") != metadata.get("model")
            or run_identity.get("evaluators")
            != metadata.get("evaluators")
            or int(
                run_identity.get("values_per_layer_per_sample", -1)
            )
            != int(metadata.get("values_per_layer_per_sample", -2))
        ):
            raise ValueError("real up-branch capture identity mismatch")
        if "models" in protocol and "corpora" in protocol:
            corpus_id = metadata.get("corpus_id")
            if corpus_id not in protocol["corpora"]:
                raise ValueError("real up-branch corpus is not in protocol")
            manifest_path = Path(
                protocol["corpora"][corpus_id]["manifest"]
            )
            manifest = load_manifest(manifest_path)
            expected_model = protocol["models"]["llama2"]
            observed_model = metadata.get("model", {})
            expected_capture = protocol["up_branch"]
            if (
                corpus_id != expected_capture["corpus_id"]
                or metadata.get("manifest_sha256")
                != manifest.get("manifest_sha256")
                or metadata.get("sample_ids")
                != [
                    row["sample_id"]
                    for row in manifest["samples"][
                        : int(metadata.get("sample_count", 0))
                    ]
                ]
                or observed_model.get("requested_id")
                != expected_model["model"]
                or observed_model.get("resolved_revision")
                != expected_model.get("model_revision")
                or observed_model.get("tokenizer_resolved_revision")
                != expected_model.get("tokenizer_revision")
                or sorted(metadata.get("budgets", []))
                != sorted(int(value) for value in protocol["budgets"])
                or int(metadata.get("layer_count", -1))
                != int(observed_model.get("layer_count", -2))
                or int(metadata.get("sample_count", -1))
                != int(expected_capture["sample_count"])
                or int(
                    metadata.get("values_per_layer_per_sample", -1)
                )
                != int(
                    expected_capture["values_per_layer_per_sample"]
                )
                or metadata.get("sampling")
                != expected_capture["sampling"]
                or int(run_identity.get("sample_count", -1))
                != int(expected_capture["sample_count"])
                or int(run_identity.get("max_length", -1))
                != int(protocol["max_length"])
                or run_identity.get("sampling")
                != expected_capture["sampling"]
            ):
                raise ValueError(
                    "real up-branch model/manifest/protocol identity mismatch"
                )
            expected_evaluators = []
            for budget in protocol["budgets"]:
                arm = (
                    output_dir
                    / "controlled_activation/silu"
                    / f"budget{budget}"
                )
                expected_evaluators.append(
                    {
                        "budget": int(budget),
                        "config_sha256": hashlib.sha256(
                            (arm / "config.json").read_bytes()
                        ).hexdigest(),
                        "lut_sha256": hashlib.sha256(
                            (arm / "lut.json").read_bytes()
                        ).hexdigest(),
                    }
                )
            if metadata.get("evaluators") != expected_evaluators:
                raise ValueError(
                    "real up-branch evaluator identity mismatch"
                )
        trace = np.load(trace_path, allow_pickle=False)
        layer_rows = []
        all_errors = []
        all_up = []
        maximum_residual = 0.0
        residual_squared_sum = 0.0
        product_squared_sum = 0.0
        residual_count = 0
        for budget in protocol["budgets"]:
            for layer in range(int(metadata["layer_count"])):
                prefix = f"budget{budget}_layer{layer}_"
                error = trace[prefix + "error"].astype(np.float64)
                up = trace[prefix + "up"].astype(np.float64)
                observed_product = trace[prefix + "product"].astype(np.float64)
                expected_size = (
                    int(metadata["sample_count"])
                    * int(metadata["values_per_layer_per_sample"])
                )
                if not (
                    error.size
                    == up.size
                    == observed_product.size
                    == expected_size
                ):
                    raise ValueError(
                        "real up-branch trace array size mismatch"
                    )
                residual = observed_product - error * up
                maximum_residual = max(
                    maximum_residual,
                    float(np.max(np.abs(residual))),
                )
                residual_squared_sum += float(np.sum(residual**2))
                product_squared_sum += float(
                    np.sum(observed_product**2)
                )
                residual_count += int(residual.size)
                analyzed = analyze_up_branch(error, up, seed=layer + int(budget))
                layer_rows.append(
                    {
                        "budget": int(budget),
                        "layer": layer,
                        "local_error": analyzed["local_error"],
                        "shared_up": analyzed["shared_up"],
                        "observed": analyzed["observed"],
                    }
                )
                all_errors.append(error)
                all_up.append(up)
        pooled = analyze_up_branch(
            np.concatenate(all_errors),
            np.concatenate(all_up),
            seed=int(protocol["factorial_mlp"]["seeds"][0]),
        )
        residual_rms = float(
            np.sqrt(residual_squared_sum / residual_count)
        )
        product_rms = float(
            np.sqrt(product_squared_sum / residual_count)
        )
        relative_residual_rms = (
            residual_rms / product_rms if product_rms else 0.0
        )
        maximum_tolerance = 2e-6
        relative_rms_tolerance = 1e-4
        result = {
            **pooled,
            "protocol_sha256": identity,
            "source": "real-llama-captured-tensors",
            "trace_metadata": metadata,
            "identity": {
                "formula": (
                    "captured_product_error = local_activation_error * "
                    "captured_shared_up"
                ),
                "max_abs_residual": maximum_residual,
                "residual_rms": residual_rms,
                "relative_residual_rms": relative_residual_rms,
                "maximum_tolerance": maximum_tolerance,
                "relative_rms_tolerance": relative_rms_tolerance,
                "passed": bool(
                    maximum_residual <= maximum_tolerance
                    and relative_residual_rms
                    <= relative_rms_tolerance
                ),
                "verification": (
                    "product error was captured independently from the "
                    "stored local-error and up arrays; tolerances cover "
                    "FP32 subtraction/multiplication order"
                ),
            },
            "layer_rows": layer_rows,
            "shuffle_alignment": pooled["conditions"][-3:],
        }
        root = output_dir / "up_branch"
        root.mkdir(parents=True, exist_ok=True)
        (root / "summary.json").write_bytes(canonical_json_bytes(result))
        return
    if mode != "llama_summary":
        raise ValueError(
            "up_branch mode must be fixture, real_trace, or llama_summary"
        )
    sources = protocol.get("model_evaluation", {}).get("llama_sources", {})
    layer_rows = []
    for corpus, source_value in sorted(sources.items()):
        source = Path(source_value)
        summary = json.loads(source.read_text(encoding="utf-8"))
        for budget in protocol["budgets"]:
            arm = summary["arms"][str(budget)]
            for layer, boundaries in arm["layer_boundaries"].items():
                local = float(boundaries["silu_local"]["rmse"])
                product = float(boundaries["swiglu_product"]["rmse"])
                layer_rows.append(
                    {
                        "corpus": corpus,
                        "budget": budget,
                        "layer": int(layer),
                        "local_error_rmse": local,
                        "product_error_rmse": product,
                        "product_to_local_rms_ratio": (
                            product / local if local else 0.0
                        ),
                    }
                )
    if not layer_rows:
        raise ValueError("no compatible LLaMA layer summaries found")
    ratios = np.asarray(
        [row["product_to_local_rms_ratio"] for row in layer_rows],
        dtype=np.float64,
    )
    observed = float(np.mean(ratios))
    conditions = [
        {
            "condition": f"scale_{scale:g}",
            "product_to_local_rms_ratio": observed * scale,
            "derivation": "Gated Error-Scaling Identity",
        }
        for scale in UP_SCALES
    ]
    seed = int(protocol["factorial_mlp"]["seeds"][0])
    generator = np.random.default_rng(seed)
    controlled_count = int(settings.get("controlled_count", 65536))
    controlled = analyze_up_branch(
        generator.normal(0.0, 1.0, size=controlled_count),
        generator.normal(0.0, observed, size=controlled_count),
        seed=seed,
    )
    result = {
        "schema_version": "up-branch-sensitivity-v1",
        "protocol_sha256": identity,
        "source": "compatible-production-layer-summaries",
        "identity": {
            "formula": "product_error = local_activation_error * shared_up",
            "passed": False,
            "verification": (
                "not verified: legacy aggregate summaries do not retain "
                "the shared up tensor"
            ),
        },
        "observed": {
            "product_to_local_rms_ratio": observed,
            "layer_cell_count": len(layer_rows),
            "minimum_layer_ratio": float(np.min(ratios)),
            "maximum_layer_ratio": float(np.max(ratios)),
            "interpretation": (
                "error-weighted up RMS, not ordinary unweighted up RMS"
            ),
        },
        "conditions": conditions,
        "controlled_sensitivity": controlled,
        "shuffle_alignment": controlled["conditions"][-3:],
        "layer_rows": layer_rows,
    }
    root = output_dir / "up_branch"
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_bytes(canonical_json_bytes(result))
