#!/usr/bin/env python3
"""Evaluate exact and circuit-faithful Hermite SiLU in LLaMA SwiGLU."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
from importlib import metadata as importlib_metadata
import json
import os
from pathlib import Path
import platform
import random
import resource
import sys
import threading
import time
from typing import Any, Callable, Iterator

import numpy as np
import psutil
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, LlamaForCausalLM

try:
    from .evaluation_manifests import load_manifest
    from .evaluation_metrics import (
        BOUNDARY_NAMES,
        LAYER_BOUNDARY_NAMES,
        METRIC_SCHEMA_VERSION,
        empty_error_state,
        merge_error_states,
        pack_layer_error_states,
        update_error_state,
    )
    from .hermite_batch_evaluator import (
        CircuitFaithfulHermiteEvaluator,
    )
    from .model_evaluation_results import (
        RECORD_SCHEMA_VERSION,
        _stored_record,
        aggregate_records,
        finish_record,
        load_records,
        sha256_bytes,
        sha256_file,
        sha256_json,
        write_json,
        write_result_files,
    )
    from .research_result_invariance import (
        compare_result_directories,
        load_accepted_reference,
        validate_candidate_output,
    )
except ImportError:
    from evaluation_manifests import load_manifest
    from evaluation_metrics import (
        BOUNDARY_NAMES,
        LAYER_BOUNDARY_NAMES,
        METRIC_SCHEMA_VERSION,
        empty_error_state,
        merge_error_states,
        pack_layer_error_states,
        update_error_state,
    )
    from hermite_batch_evaluator import CircuitFaithfulHermiteEvaluator
    from model_evaluation_results import (
        RECORD_SCHEMA_VERSION,
        _stored_record,
        aggregate_records,
        finish_record,
        load_records,
        sha256_bytes,
        sha256_file,
        sha256_json,
        write_json,
        write_result_files,
    )
    from research_result_invariance import (
        compare_result_directories,
        load_accepted_reference,
        validate_candidate_output,
    )


CANONICAL_MODEL_ID = "meta-llama/Llama-2-7b-hf"
EXPECTED_BUDGETS = (512, 8192, 32768)
FORMAL_WORKERS = 8
EXECUTION_CHECKPOINT_SCHEMA_VERSION = "evaluation-execution-checkpoint-v1"
FORMAL_IMPLEMENTATION_PATHS = tuple(
    path
    for path in (
        Path(__file__).resolve(),
        Path(__file__).with_name("hermite_batch_evaluator.py"),
        Path(__file__).with_name("evaluation_metrics.py"),
        Path(__file__).with_name("model_evaluation_results.py"),
        Path(__file__).with_name("cross_model_metrics.py"),
        Path(__file__).resolve().parents[1] / "native" / "hermite_eval.cpp",
        Path(__file__).resolve().parents[1] / "native" / "error_metrics.cpp",
    )
    if path.is_file()
)


def _measure_call(call: Callable[[], Any]) -> tuple[Any, dict[str, Any]]:
    process = psutil.Process(os.getpid())
    peak_rss = [int(process.memory_info().rss)]
    stopped = threading.Event()

    def sample_memory() -> None:
        while not stopped.wait(0.01):
            try:
                peak_rss[0] = max(
                    peak_rss[0],
                    int(process.memory_info().rss),
                )
            except psutil.Error:
                return

    monitor = threading.Thread(target=sample_memory, daemon=True)
    monitor.start()
    started = time.perf_counter()
    try:
        result = call()
    finally:
        elapsed = time.perf_counter() - started
        stopped.set()
        monitor.join()
        try:
            peak_rss[0] = max(
                peak_rss[0],
                int(process.memory_info().rss),
            )
        except psutil.Error:
            pass
    return result, {
        "runtime_seconds": elapsed,
        "peak_rss_bytes": peak_rss[0],
        "peak_memory_measurement": (
            "maximum process RSS sampled every 10 ms during this call"
        ),
    }


def _merge_execution_checkpoint(
    previous: dict[str, Any] | None,
    *,
    formal_run_sha256: str,
    wall_time_seconds: float,
    setup_and_warmup_seconds: float,
    peak_rss: int,
    peak_rss_unit: str,
) -> dict[str, Any]:
    if previous is not None:
        if (
            previous.get("schema_version")
            != EXECUTION_CHECKPOINT_SCHEMA_VERSION
            or previous.get("formal_run_sha256") != formal_run_sha256
            or previous.get("peak_rss_unit") != peak_rss_unit
        ):
            raise ValueError("execution checkpoint identity mismatch")
    return {
        "schema_version": EXECUTION_CHECKPOINT_SCHEMA_VERSION,
        "formal_run_sha256": formal_run_sha256,
        "wall_time_seconds": float(
            (previous or {}).get("wall_time_seconds", 0.0)
        )
        + wall_time_seconds,
        "setup_and_warmup_seconds": float(
            (previous or {}).get("setup_and_warmup_seconds", 0.0)
        )
        + setup_and_warmup_seconds,
        "peak_rss": max(
            int((previous or {}).get("peak_rss", 0)),
            peak_rss,
        ),
        "peak_rss_unit": peak_rss_unit,
    }


def _load_execution_checkpoint(
    path: Path,
    *,
    formal_run_sha256: str,
    peak_rss_unit: str,
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    return _merge_execution_checkpoint(
        value,
        formal_run_sha256=formal_run_sha256,
        wall_time_seconds=0.0,
        setup_and_warmup_seconds=0.0,
        peak_rss=0,
        peak_rss_unit=peak_rss_unit,
    )


def _checkpoint_to_execution(
    checkpoint: dict[str, Any],
) -> dict[str, Any]:
    return {
        key: checkpoint[key]
        for key in (
            "wall_time_seconds",
            "setup_and_warmup_seconds",
            "peak_rss",
            "peak_rss_unit",
        )
    }


@contextmanager
def _execution_checkpoint_context(
    path: Path,
    *,
    previous: dict[str, Any] | None,
    formal_run_sha256: str,
    measurement_started: float,
    setup_and_warmup_seconds: float,
    peak_rss_unit: str,
    enabled: bool,
) -> Iterator[Callable[[], None]]:
    checkpoint = previous
    segment_started = measurement_started
    setup_remaining = setup_and_warmup_seconds

    def save() -> None:
        nonlocal checkpoint, segment_started, setup_remaining
        if not enabled:
            return
        now = time.perf_counter()
        checkpoint = _merge_execution_checkpoint(
            checkpoint,
            formal_run_sha256=formal_run_sha256,
            wall_time_seconds=now - segment_started,
            setup_and_warmup_seconds=setup_remaining,
            peak_rss=int(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            ),
            peak_rss_unit=peak_rss_unit,
        )
        setup_remaining = 0.0
        segment_started = now
        write_json(path, checkpoint)

    try:
        yield save
    finally:
        save()


def _package_version(name: str) -> str:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return "not-installed"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _load_model_and_tokenizer(
    model_reference: str,
    tokenizer_reference: str,
    device_name: str,
):
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_reference,
        local_files_only=True,
    )
    model_kwargs: dict[str, Any] = {
        "local_files_only": True,
        "dtype": torch.float32,
        "low_cpu_mem_usage": True,
    }
    if device_name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
        model_kwargs["device_map"] = {"": "mps"}
    model = LlamaForCausalLM.from_pretrained(
        model_reference,
        **model_kwargs,
    )
    if device_name == "cpu":
        model.to(torch.device("cpu"))
    model.eval()
    model.config.use_cache = False
    if str(model.config.hidden_act).lower() not in {"silu", "swish"}:
        raise ValueError(
            f"model hidden_act must be SiLU, got {model.config.hidden_act}"
        )
    return model, tokenizer


def _load_evaluators(
    config_paths: list[str],
    *,
    workers: int = 1,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    budgets: set[int] = set()
    for config_value in config_paths:
        config_path = Path(config_value)
        evaluator = CircuitFaithfulHermiteEvaluator.from_files(
            config_path,
            workers=workers,
        )
        budget = int(evaluator.config["budget"])
        if budget in budgets:
            raise ValueError(f"duplicate Hermite budget: {budget}")
        budgets.add(budget)
        lut_path = Path(
            evaluator.config.get("python_lut_path")
            or evaluator.config["lut_path"]
        )
        entries.append(
            {
                "budget": budget,
                "config_path": config_path,
                "config_sha256": sha256_file(config_path),
                "lut_path": lut_path,
                "lut_sha256": sha256_file(lut_path),
                "domain": evaluator.config["input_range"],
                "scale_in": int(evaluator.config["scale_in"]),
                "scale_step": int(evaluator.config["scale_step"]),
                "scale_coeff": int(evaluator.config["scale_coeff"]),
                "bias": int(evaluator.config["bias"]),
                "evaluator": evaluator,
            }
        )
    entries.sort(key=lambda entry: int(entry["budget"]))
    _validate_evaluator_matrix(entries)
    return entries


def _validate_evaluator_matrix(entries: list[dict[str, Any]]) -> None:
    budgets = tuple(int(entry["budget"]) for entry in entries)
    if budgets != EXPECTED_BUDGETS:
        raise ValueError(
            "Hermite evaluator matrix must contain exactly "
            "budgets 512, 8192, and 32768"
        )
    domains = {
        tuple(float(value) for value in entry["domain"])
        for entry in entries
    }
    if len(domains) != 1:
        raise ValueError(
            "Hermite evaluator budgets must share one input domain"
        )
    lower, upper = next(iter(domains))
    width = upper - lower
    if lower != -upper or width <= 0:
        raise ValueError(
            "Hermite evaluator domain must be symmetric and non-empty"
        )
    for entry in entries:
        budget = int(entry["budget"])
        expected_square = budget**2
        if (
            int(entry["scale_step"]) != budget
            or int(entry["scale_coeff"]) != expected_square
            or int(entry["scale_in"]) * width != expected_square
            or int(entry["bias"]) != int(upper * entry["scale_in"])
        ):
            raise ValueError(
                f"Hermite evaluator budget {budget} does not use the "
                "shared fixed-point scaling family"
            )


def _model_metadata(
    requested_model: str,
    requested_tokenizer: str,
    model,
    tokenizer,
) -> dict[str, Any]:
    model_revision = getattr(model.config, "_commit_hash", None)
    tokenizer_revision = getattr(tokenizer, "init_kwargs", {}).get(
        "_commit_hash"
    )
    if tokenizer_revision is None and requested_model == requested_tokenizer:
        tokenizer_revision = model_revision
    return {
        "requested_id": requested_model,
        "resolved_revision": model_revision,
        "config_sha256": sha256_json(model.config.to_dict()),
        "tokenizer_requested_id": requested_tokenizer,
        "tokenizer_resolved_revision": tokenizer_revision,
        "local_files_only": True,
        "layer_count": len(model.model.layers),
        "hidden_act": model.config.hidden_act,
        "dtype": "float32",
    }


def _environment_metadata(device: str, seed: int) -> dict[str, Any]:
    peak_unit = "bytes" if platform.system() == "Darwin" else "kibibytes"
    return {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": _package_version("datasets"),
        "numpy": np.__version__,
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "device": device,
        "seed": seed,
        "ru_maxrss_unit": peak_unit,
    }


def _build_run_metadata(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    model_metadata: dict[str, Any],
    evaluator_entries: list[dict[str, Any]],
    selected_count: int,
) -> dict[str, Any]:
    configs = [
        {
            key: entry[key]
            for key in (
                "budget",
                "config_sha256",
                "lut_sha256",
                "domain",
                "scale_in",
                "scale_step",
                "scale_coeff",
                "bias",
            )
        }
        | {
            "config_path": entry["config_path"].as_posix(),
            "lut_path": entry["lut_path"].as_posix(),
        }
        for entry in evaluator_entries
    ]
    identity = {
        "manifest_sha256": manifest["manifest_sha256"],
        "corpus_id": manifest["corpus_id"],
        "selected_sample_count": selected_count,
        "model": model_metadata,
        "configs": configs,
        "max_length": int(manifest["max_length"]),
        "precision": "float32",
        "patch_layers": "all",
        "metric_schema_version": METRIC_SCHEMA_VERSION,
        "lambada_task_protocol": (
            "left-truncated full text with retained final-word target"
            if manifest["corpus_id"] == "lambada1000"
            else None
        ),
    }
    environment = _environment_metadata(args.device, args.seed)
    formal_run_identity = {
        "experiment_sha256": sha256_json(identity),
        "formal": bool(args.formal),
        "workers": int(args.workers or 1),
        "evaluator_mode": args.activation_path,
        "diagnostics": "all-layer-silu-swiglu-v2",
        "warmup": bool(args.warmup),
        "environment": environment,
        "implementation_sha256": {
            path.relative_to(Path(__file__).resolve().parents[2]).as_posix():
                sha256_file(path)
            for path in FORMAL_IMPLEMENTATION_PATHS
        },
    }
    return {
        "schema_version": "silu-swiglu-run-v2",
        "experiment_sha256": sha256_json(identity),
        "formal_run_sha256": sha256_json(formal_run_identity),
        "formal_run_identity": formal_run_identity,
        "identity": identity,
        "corpus_id": manifest["corpus_id"],
        "manifest_path": Path(args.manifest).as_posix(),
        "manifest_sha256": manifest["manifest_sha256"],
        "sample_count": selected_count,
        "model": model_metadata,
        "configs": configs,
        "environment": environment,
        "claim_scope": {
            "model_evaluation": (
                "all-layer LLaMA SiLU/SwiGLU empirical evaluation"
            ),
            "proof": "standalone SiLU only",
        },
    }


def _load_or_write_metadata(
    path: Path,
    expected: dict[str, Any],
) -> dict[str, Any]:
    if path.is_file():
        observed = json.loads(path.read_text(encoding="utf-8"))
        if observed.get("formal_run_sha256") != expected[
            "formal_run_sha256"
        ]:
            raise ValueError("existing run metadata identity mismatch")
        return observed
    write_json(path, expected)
    return expected


def _encode(
    tokenizer,
    text: str,
    *,
    max_length: int,
    truncation_side: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    original_side = tokenizer.truncation_side
    try:
        tokenizer.truncation_side = truncation_side
        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
    finally:
        tokenizer.truncation_side = original_side
    return {key: value.to(device) for key, value in encoded.items()}


def _to_numpy(value: torch.Tensor) -> np.ndarray:
    return (
        value.detach()
        .to(device="cpu", dtype=torch.float32)
        .contiguous()
        .numpy()
    )


def _remove_handles(handles: list[Any]) -> None:
    for handle in handles:
        handle.remove()


def _model_activation(
    evaluator: CircuitFaithfulHermiteEvaluator,
    values: np.ndarray,
    activation_path: str,
):
    if activation_path == "model":
        return evaluator.evaluate_model(values)
    if activation_path == "witness-compatible":
        return evaluator.evaluate_model_via_witness(values)
    raise ValueError(f"unsupported activation path: {activation_path}")


def _baseline_forward(
    model,
    encoded: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, list[np.ndarray]]]:
    layer_count = len(model.model.layers)
    captures: dict[str, list[np.ndarray | None]] = {
        "silu": [None] * layer_count,
        "mlp_output": [None] * layer_count,
    }
    handles = []
    for layer_index, layer in enumerate(model.model.layers):

        def activation_hook(index: int):
            def hook(_module, _inputs, output):
                captures["silu"][index] = _to_numpy(output)

            return hook

        def output_hook(index: int):
            def hook(_module, _inputs, output):
                captures["mlp_output"][index] = _to_numpy(output)

            return hook

        handles.append(
            layer.mlp.act_fn.register_forward_hook(
                activation_hook(layer_index)
            )
        )
        handles.append(
            layer.mlp.down_proj.register_forward_hook(
                output_hook(layer_index)
            )
        )
    try:
        with torch.inference_mode():
            logits = model(**encoded, use_cache=False).logits
            logits_cpu = logits.detach().to(
                device="cpu",
                dtype=torch.float32,
            )
    finally:
        _remove_handles(handles)

    typed: dict[str, list[np.ndarray]] = {}
    for boundary, values in captures.items():
        if any(value is None for value in values):
            raise RuntimeError(
                f"baseline did not capture every {boundary} layer"
            )
        typed[boundary] = [
            value for value in values if value is not None
        ]
    return logits_cpu, typed


def _patched_forward(
    model,
    encoded: dict[str, torch.Tensor],
    evaluator: CircuitFaithfulHermiteEvaluator,
    baseline: dict[str, list[np.ndarray]],
    *,
    activation_path: str,
) -> tuple[
    torch.Tensor,
    dict[str, Any],
    list[dict[str, Any]],
]:
    states = {
        boundary: empty_error_state() for boundary in BOUNDARY_NAMES
    }
    layer_states = [
        {
            boundary: empty_error_state()
            for boundary in LAYER_BOUNDARY_NAMES
        }
        for _ in model.model.layers
    ]
    local_activations: list[
        tuple[np.ndarray, np.ndarray] | None
    ] = [None] * len(
        model.model.layers
    )
    shared_up_projections: list[torch.Tensor | None] = [None] * len(
        model.model.layers
    )
    handles = []
    for layer_index, layer in enumerate(model.model.layers):

        def activation_hook(index: int):
            def hook(_module, inputs, exact_output):
                gate_and_exact = _to_numpy(
                    torch.stack((inputs[0], exact_output), dim=0)
                )
                gate_cpu = gate_and_exact[0]
                model_activation = _model_activation(
                    evaluator,
                    gate_cpu,
                    activation_path,
                )
                exact_cpu = gate_and_exact[1]
                local_activations[index] = (
                    model_activation.output,
                    exact_cpu,
                )
                update_error_state(
                    layer_states[index]["silu_local"],
                    model_activation.output,
                    exact_cpu,
                    workers=evaluator.workers,
                )
                update_error_state(
                    layer_states[index]["silu_accumulated"],
                    model_activation.output,
                    baseline["silu"][index],
                    workers=evaluator.workers,
                )
                return torch.from_numpy(model_activation.output).to(
                    device=inputs[0].device,
                    dtype=torch.float32,
                )

            return hook

        def up_projection_hook(index: int):
            def hook(_module, _inputs, output):
                shared_up_projections[index] = output

            return hook

        def product_hook(index: int):
            def hook(_module, inputs):
                local_activation = local_activations[index]
                shared_up = shared_up_projections[index]
                if local_activation is None or shared_up is None:
                    raise RuntimeError(
                        "local SwiGLU inputs were not captured"
                    )
                fixed_activation, exact_activation = local_activation
                up_cpu = _to_numpy(shared_up)
                candidate_product = np.asarray(
                    fixed_activation * up_cpu,
                    dtype=np.float32,
                )
                reference_product = np.asarray(
                    exact_activation * up_cpu,
                    dtype=np.float32,
                )
                update_error_state(
                    layer_states[index]["swiglu_product"],
                    candidate_product,
                    reference_product,
                    workers=evaluator.workers,
                )
                local_activations[index] = None
                shared_up_projections[index] = None

            return hook

        def output_hook(index: int):
            def hook(_module, _inputs, output):
                output_cpu = _to_numpy(output)
                update_error_state(
                    layer_states[index]["mlp_output"],
                    output_cpu,
                    baseline["mlp_output"][index],
                    workers=evaluator.workers,
                )

            return hook

        handles.append(
            layer.mlp.act_fn.register_forward_hook(
                activation_hook(layer_index)
            )
        )
        handles.append(
            layer.mlp.up_proj.register_forward_hook(
                up_projection_hook(layer_index)
            )
        )
        handles.append(
            layer.mlp.down_proj.register_forward_pre_hook(
                product_hook(layer_index)
            )
        )
        handles.append(
            layer.mlp.down_proj.register_forward_hook(
                output_hook(layer_index)
            )
        )
    try:
        with torch.inference_mode():
            logits = model(**encoded, use_cache=False).logits
            logits_cpu = logits.detach().to(
                device="cpu",
                dtype=torch.float32,
            )
    finally:
        _remove_handles(handles)
    if any(value is not None for value in local_activations):
        raise RuntimeError("unused exact SiLU capture after patched forward")
    if any(value is not None for value in shared_up_projections):
        raise RuntimeError("unused up-projection capture after patched forward")
    for boundary in LAYER_BOUNDARY_NAMES:
        states[boundary] = merge_error_states(
            layer[boundary] for layer in layer_states
        )
    return logits_cpu, states, layer_states


@contextmanager
def _hermite_activation_hooks(
    model,
    evaluator: CircuitFaithfulHermiteEvaluator,
    *,
    activation_path: str,
) -> Iterator[None]:
    handles = []
    for layer in model.model.layers:

        def hook(_module, inputs, _output):
            cpu_values = _to_numpy(inputs[0])
            evaluated = _model_activation(
                evaluator,
                cpu_values,
                activation_path,
            )
            return torch.from_numpy(evaluated.output).to(
                device=inputs[0].device,
                dtype=torch.float32,
            )

        handles.append(layer.mlp.act_fn.register_forward_hook(hook))
    try:
        yield
    finally:
        _remove_handles(handles)


def _loss_metrics(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
) -> tuple[float, int]:
    labels = input_ids.detach().to("cpu")[:, 1:]
    if labels.numel() == 0:
        raise ValueError("sample has fewer than two tokens")
    losses = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        reduction="sum",
    )
    return float(losses.item()), int(labels.numel())


def _distribution_metrics(
    baseline_logits: torch.Tensor,
    patched_logits: torch.Tensor,
) -> dict[str, Any]:
    log_p = F.log_softmax(
        baseline_logits.to(torch.float64),
        dim=-1,
    )
    log_q = F.log_softmax(
        patched_logits.to(torch.float64),
        dim=-1,
    )
    p = log_p.exp()
    raw_kl = (p * (log_p - log_q)).sum(dim=-1)
    raw_minimum = float(raw_kl.min().item())
    if raw_minimum < -1e-10:
        raise ValueError(
            "KL divergence is materially negative; "
            f"minimum={raw_minimum}"
        )
    negative_roundoff_count = int(
        torch.count_nonzero(raw_kl < 0.0).item()
    )
    kl = raw_kl.clamp_min(0.0)
    k = min(10, baseline_logits.shape[-1])
    baseline_top = torch.topk(
        baseline_logits,
        k,
        dim=-1,
    ).indices
    patched_top = torch.topk(
        patched_logits,
        k,
        dim=-1,
    ).indices
    overlap = (
        baseline_top.unsqueeze(-1)
        .eq(patched_top.unsqueeze(-2))
        .any(dim=-1)
        .sum(dim=-1)
        .to(torch.float32)
        / k
    )
    return {
        "kl_sum": float(kl.sum().item()),
        "kl_count": int(kl.numel()),
        "kl_max": float(kl.max().item()),
        "last_token_kl": float(kl[:, -1].mean().item()),
        "kl_raw_minimum": raw_minimum,
        "kl_negative_roundoff_count": negative_roundoff_count,
        "top10_overlap_sum": float(overlap.sum().item()),
        "top10_overlap_count": int(overlap.numel()),
        "last_token_top1_match": bool(
            torch.equal(
                baseline_logits[:, -1, :].argmax(dim=-1),
                patched_logits[:, -1, :].argmax(dim=-1),
            )
        ),
        "last_token_top1": int(
            patched_logits[0, -1, :].argmax().item()
        ),
    }


def _target_token_ids(tokenizer, target: str) -> list[int]:
    for value in (" " + target, target):
        encoded = tokenizer(value, add_special_tokens=False)
        token_ids = [int(token_id) for token_id in encoded["input_ids"]]
        if token_ids:
            return token_ids
    raise ValueError("LAMBADA target produced no tokenizer tokens")


def _last_word_exact_match(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    target_token_ids: list[int],
) -> bool:
    ids = input_ids.detach().to("cpu")
    target_token_count = len(target_token_ids)
    sequence_length = int(ids.shape[1])
    if target_token_count <= 0 or sequence_length <= target_token_count:
        raise ValueError("LAMBADA target does not fit the encoded sequence")
    start = sequence_length - target_token_count
    predictions = logits[:, start - 1 : sequence_length - 1, :].argmax(
        dim=-1
    )
    targets = ids[:, start:]
    expected = torch.tensor(
        target_token_ids,
        dtype=targets.dtype,
    ).reshape(1, -1)
    if not torch.equal(targets, expected):
        raise ValueError(
            "LAMBADA encoded sequence does not retain the declared "
            "final-word target tokens"
        )
    return bool(torch.equal(predictions, targets))


def _run_lambada_task(
    model,
    tokenizer,
    sample: dict[str, Any],
    evaluator_entries: list[dict[str, Any]],
    *,
    max_length: int,
    device: torch.device,
    activation_path: str,
) -> dict[str, Any]:
    encoded = _encode(
        tokenizer,
        sample["text"],
        max_length=max_length,
        truncation_side="left",
        device=device,
    )
    target_ids = _target_token_ids(tokenizer, sample["target"])
    def baseline_call():
        with torch.inference_mode():
            return model(
                **encoded,
                use_cache=False,
            ).logits.detach().to(device="cpu", dtype=torch.float32)

    baseline_logits, baseline_cost = _measure_call(baseline_call)
    result = {
        "protocol": (
            "left-truncated full text; exact match over every final-word token"
        ),
        "target": sample["target"],
        "target_token_ids": target_ids,
        "target_token_count": len(target_ids),
        "baseline": {
            "exact_match": _last_word_exact_match(
                baseline_logits,
                encoded["input_ids"],
                target_ids,
            ),
            **baseline_cost,
        },
        "arms": {},
    }
    for entry in evaluator_entries:
        def patched_call():
            with _hermite_activation_hooks(
                model,
                entry["evaluator"],
                activation_path=activation_path,
            ):
                with torch.inference_mode():
                    return model(
                        **encoded,
                        use_cache=False,
                    ).logits.detach().to(
                        device="cpu",
                        dtype=torch.float32,
                    )

        patched_logits, patched_cost = _measure_call(patched_call)
        result["arms"][str(entry["budget"])] = {
            "exact_match": _last_word_exact_match(
                patched_logits,
                encoded["input_ids"],
                target_ids,
            ),
            **patched_cost,
        }
    return result


def _run_batched_lambada_task(
    model,
    tokenizer,
    sample: dict[str, Any],
    evaluator_entries: list[dict[str, Any]],
    *,
    max_length: int,
    device: torch.device,
    activation_path: str,
) -> dict[str, Any]:
    """Evaluate native and Hermite LAMBADA arms in one shared forward."""

    encoded = _encode(
        tokenizer,
        sample["text"],
        max_length=max_length,
        truncation_side="left",
        device=device,
    )
    target_ids = _target_token_ids(tokenizer, sample["target"])
    batch_size = len(evaluator_entries) + 1
    batched = {
        key: value.repeat(
            (batch_size,) + (1,) * (value.ndim - 1)
        )
        for key, value in encoded.items()
    }
    handles = []
    for layer in model.model.layers:

        def hook(_module, inputs, exact_output):
            outputs = [exact_output[:1]]
            for row, entry in enumerate(evaluator_entries, start=1):
                evaluated = _model_activation(
                    entry["evaluator"],
                    _to_numpy(inputs[0][row : row + 1]),
                    activation_path,
                )
                outputs.append(
                    torch.from_numpy(evaluated.output).to(
                        device=inputs[0].device,
                        dtype=torch.float32,
                    )
                )
            return torch.cat(outputs, dim=0)

        handles.append(layer.mlp.act_fn.register_forward_hook(hook))
    try:
        def batched_call():
            with torch.inference_mode():
                return model(
                    **batched,
                    use_cache=False,
                ).logits.detach().to(
                    device="cpu",
                    dtype=torch.float32,
                )

        logits, shared_cost = _measure_call(batched_call)
    finally:
        _remove_handles(handles)

    allocated_cost = {
        **shared_cost,
        "runtime_seconds": (
            float(shared_cost["runtime_seconds"]) / batch_size
        ),
    }
    result = {
        "protocol": (
            "left-truncated full text; exact match over every final-word token"
        ),
        "target": sample["target"],
        "target_token_ids": target_ids,
        "target_token_count": len(target_ids),
        "baseline": {
            "exact_match": _last_word_exact_match(
                logits[:1],
                encoded["input_ids"],
                target_ids,
            ),
            **allocated_cost,
        },
        "arms": {},
    }
    for row, entry in enumerate(evaluator_entries, start=1):
        result["arms"][str(entry["budget"])] = {
            "exact_match": _last_word_exact_match(
                logits[row : row + 1],
                encoded["input_ids"],
                target_ids,
            ),
            **allocated_cost,
        }
    return result


def evaluate_sample(
    model,
    tokenizer,
    sample: dict[str, Any],
    evaluator_entries: list[dict[str, Any]],
    run_metadata: dict[str, Any],
    *,
    max_length: int,
    device: torch.device,
    activation_path: str = "model",
) -> dict[str, Any]:
    encoded = _encode(
        tokenizer,
        sample["text"],
        max_length=max_length,
        truncation_side="right",
        device=device,
    )
    input_ids_cpu = encoded["input_ids"].detach().to("cpu")
    (
        (baseline_logits, baseline_captures),
        baseline_cost,
    ) = _measure_call(lambda: _baseline_forward(model, encoded))
    baseline_loss, label_count = _loss_metrics(
        baseline_logits,
        input_ids_cpu,
    )
    baseline_top1 = int(
        baseline_logits[0, -1, :].argmax().item()
    )
    record: dict[str, Any] = {
        "schema_version": RECORD_SCHEMA_VERSION,
        "experiment_sha256": run_metadata["experiment_sha256"],
        "identity": {
            "model_id": run_metadata["model"]["requested_id"],
            "model_revision": run_metadata["model"]["resolved_revision"],
            "corpus_id": run_metadata["corpus_id"],
            "manifest_sha256": run_metadata["manifest_sha256"],
            "metric_schema_version": run_metadata["identity"][
                "metric_schema_version"
            ],
            "domain": run_metadata["configs"][0]["domain"],
            "budgets": [
                int(config["budget"])
                for config in run_metadata["configs"]
            ],
        },
        "manifest_index": int(sample["manifest_index"]),
        "sample_id": sample["sample_id"],
        "text_sha256": sample["text_sha256"],
        "input_ids": input_ids_cpu[0].tolist(),
        "input_ids_sha256": sha256_json(input_ids_cpu[0].tolist()),
        "token_count": int(input_ids_cpu.shape[1]),
        "patched_layers": list(range(len(model.model.layers))),
        "baseline": {
            "loss_sum": baseline_loss,
            "label_count": label_count,
            "last_token_top1": baseline_top1,
            **baseline_cost,
        },
        "arms": {},
        "lambada_task": None,
    }
    for entry in evaluator_entries:
        (
            (patched_logits, states, layer_states),
            patched_cost,
        ) = _measure_call(
            lambda: _patched_forward(
                model,
                encoded,
                entry["evaluator"],
                baseline_captures,
                activation_path=activation_path,
            )
        )
        patched_loss, patched_label_count = _loss_metrics(
            patched_logits,
            input_ids_cpu,
        )
        if patched_label_count != label_count:
            raise RuntimeError("baseline and patched label counts differ")
        update_error_state(
            states["logits"],
            _to_numpy(patched_logits),
            _to_numpy(baseline_logits),
            workers=entry["evaluator"].workers,
        )
        distribution = _distribution_metrics(
            baseline_logits,
            patched_logits,
        )
        record["arms"][str(entry["budget"])] = {
            "config_sha256": entry["config_sha256"],
            "lut_sha256": entry["lut_sha256"],
            "loss_sum": patched_loss,
            "label_count": patched_label_count,
            **patched_cost,
            "boundaries": states,
            "layer_boundaries": {
                str(index): layer
                for index, layer in enumerate(layer_states)
            },
            **distribution,
        }
    if run_metadata["corpus_id"] == "lambada1000":
        record["lambada_task"] = _run_batched_lambada_task(
            model,
            tokenizer,
            sample,
            evaluator_entries,
            max_length=max_length,
            device=device,
            activation_path=activation_path,
        )
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate native LLaMA SwiGLU and all-layer circuit-faithful "
            "Hermite SiLU arms."
        )
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", default=CANONICAL_MODEL_ID)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument(
        "--config",
        action="append",
        required=True,
        help="Repeat once per Hermite budget.",
    )
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Development-only prefix limit; 0 evaluates the full manifest.",
    )
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Explicit CPU workers for model activation evaluation.",
    )
    parser.add_argument(
        "--formal",
        action="store_true",
        help="Enforce the Formal Evidence Path execution contract.",
    )
    parser.add_argument(
        "--accepted-reference",
        help="Immutable Accepted Research Reference manifest.",
    )
    parser.add_argument(
        "--activation-path",
        choices=["model", "witness-compatible"],
        default="model",
        help=(
            "Use model for candidate evaluation; witness-compatible is a "
            "development-only historical timing reference."
        ),
    )
    parser.add_argument(
        "--warmup",
        action="store_true",
        help=(
            "Development-only: run one unrecorded complete sample before "
            "starting execution-cost measurement."
        ),
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    if args.workers is not None and args.workers <= 0:
        raise ValueError("--workers must be a positive integer")
    if args.formal:
        if args.workers != FORMAL_WORKERS:
            raise ValueError(
                f"formal evaluation requires --workers {FORMAL_WORKERS}"
            )
        if args.max_samples != 0:
            raise ValueError(
                "formal evaluation requires the complete manifest"
            )
        if not args.accepted_reference:
            raise ValueError(
                "formal evaluation requires --accepted-reference"
            )
        if args.activation_path != "model":
            raise ValueError(
                "formal evaluation requires --activation-path model"
            )
        if args.warmup:
            raise ValueError("formal evaluation does not permit --warmup")
    _set_seed(args.seed)
    manifest = load_manifest(args.manifest)
    samples = manifest["samples"]
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    if not samples:
        raise ValueError("selected manifest prefix is empty")
    accepted_reference = None
    if args.formal:
        accepted_reference = load_accepted_reference(
            args.accepted_reference,
            manifest["corpus_id"],
        )
        validate_candidate_output(
            accepted_reference["result_dir"],
            args.output_dir,
        )
    tokenizer_reference = args.tokenizer or args.model
    evaluator_entries = _load_evaluators(
        args.config,
        workers=int(args.workers or 1),
    )
    model, tokenizer = _load_model_and_tokenizer(
        args.model,
        tokenizer_reference,
        args.device,
    )
    model_metadata = _model_metadata(
        args.model,
        tokenizer_reference,
        model,
        tokenizer,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_metadata = _build_run_metadata(
        args,
        manifest,
        model_metadata,
        evaluator_entries,
        len(samples),
    )
    run_metadata = _load_or_write_metadata(
        output_dir / "run_metadata.json",
        expected_metadata,
    )
    execution_checkpoint_path = (
        output_dir / "execution_checkpoint.json"
    )
    execution_checkpoint = _load_execution_checkpoint(
        execution_checkpoint_path,
        formal_run_sha256=run_metadata["formal_run_sha256"],
        peak_rss_unit=run_metadata["environment"]["ru_maxrss_unit"],
    )
    records_path = output_dir / "samples.jsonl"
    records = load_records(
        records_path,
        experiment_sha256=run_metadata["experiment_sha256"],
        samples=samples,
    )
    initial_record_count = len(records)
    previous_execution = None
    summary_path = output_dir / "summary.json"
    if initial_record_count == len(samples) and summary_path.is_file():
        previous_summary = json.loads(
            summary_path.read_text(encoding="utf-8")
        )
        if (
            previous_summary.get("experiment_sha256")
            == run_metadata["experiment_sha256"]
        ):
            previous_execution = previous_summary.get("execution")
    print(
        f"[Resume] {len(records)}/{len(samples)} samples already complete"
    )
    device = torch.device(args.device)
    measurement_started = started
    setup_and_warmup_seconds = 0.0
    if args.warmup and len(records) < len(samples):
        print("[Warmup] running one unrecorded complete sample")
        evaluate_sample(
            model,
            tokenizer,
            samples[0],
            evaluator_entries,
            run_metadata,
            max_length=int(manifest["max_length"]),
            device=device,
            activation_path=args.activation_path,
        )
        measurement_started = time.perf_counter()
        setup_and_warmup_seconds = measurement_started - started
    with ExitStack() as stack:
        checkpoint_execution = stack.enter_context(
            _execution_checkpoint_context(
                execution_checkpoint_path,
                previous=execution_checkpoint,
                formal_run_sha256=run_metadata["formal_run_sha256"],
                measurement_started=measurement_started,
                setup_and_warmup_seconds=setup_and_warmup_seconds,
                peak_rss_unit=run_metadata["environment"][
                    "ru_maxrss_unit"
                ],
                enabled=previous_execution is None,
            )
        )
        handle = stack.enter_context(
            records_path.open("a", encoding="utf-8")
        )
        metric_handles = {}
        for budget in ("512", "8192", "32768"):
            metric_path = output_dir / f"layer_metrics_budget{budget}.bin"
            expected_end = max(
                (
                    int(
                        record["arms"][budget][
                            "layer_boundaries_ref"
                        ]["offset"]
                    )
                    + int(
                        record["arms"][budget][
                            "layer_boundaries_ref"
                        ]["length"]
                    )
                    for record in records
                ),
                default=0,
            )
            if metric_path.is_file() and metric_path.stat().st_size > expected_end:
                with metric_path.open("r+b") as metric_file:
                    metric_file.truncate(expected_end)
            metric_handle = stack.enter_context(metric_path.open("ab"))
            if metric_handle.tell() != expected_end:
                raise ValueError(
                    f"layer metric file size mismatch for budget {budget}"
                )
            metric_handles[budget] = metric_handle
        for index in range(len(records), len(samples)):
            sample_started = time.perf_counter()
            record = evaluate_sample(
                model,
                tokenizer,
                samples[index],
                evaluator_entries,
                run_metadata,
                max_length=int(manifest["max_length"]),
                device=device,
                activation_path=args.activation_path,
            )
            for budget, arm in record["arms"].items():
                layer_ids = sorted(arm["layer_boundaries"], key=int)
                payload = pack_layer_error_states(
                    [arm["layer_boundaries"][layer] for layer in layer_ids]
                )
                metric_handle = metric_handles[budget]
                offset = metric_handle.tell()
                metric_handle.write(payload)
                metric_handle.flush()
                os.fsync(metric_handle.fileno())
                arm["layer_boundaries_ref"] = {
                    "path": f"layer_metrics_budget{budget}.bin",
                    "offset": offset,
                    "length": len(payload),
                    "sha256": sha256_bytes(payload),
                    "encoding": "zlib-packed-silu-layer-metrics-v2",
                }
            finish_record(record)
            stored = _stored_record(record)
            stored["record_sha256"] = record["record_sha256"]
            handle.write(
                json.dumps(
                    stored,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
            handle.flush()
            os.fsync(handle.fileno())
            records.append(record)
            checkpoint_execution()
            if (
                args.progress_every > 0
                and (
                    index == len(records) - 1 == 0
                    or (index + 1) % args.progress_every == 0
                    or index + 1 == len(samples)
                )
            ):
                print(
                    f"[Progress] {index + 1}/{len(samples)}; "
                    f"sample {time.perf_counter() - sample_started:.2f}s"
                )
    execution_checkpoint = _load_execution_checkpoint(
        execution_checkpoint_path,
        formal_run_sha256=run_metadata["formal_run_sha256"],
        peak_rss_unit=run_metadata["environment"]["ru_maxrss_unit"],
    )
    if previous_execution is None and execution_checkpoint is None:
        raise RuntimeError("execution checkpoint was not written")
    summary = aggregate_records(records, run_metadata)
    summary["execution"] = previous_execution or _checkpoint_to_execution(
        execution_checkpoint
    )
    write_result_files(output_dir, summary, records)
    if accepted_reference is not None:
        invariance_report = compare_result_directories(
            accepted_reference["result_dir"],
            output_dir,
        )
        invariance_report["reference_id"] = accepted_reference[
            "reference_id"
        ]
        invariance_report["corpus_id"] = manifest["corpus_id"]
        write_json(
            output_dir / "invariance_report.json",
            invariance_report,
        )
        if not invariance_report["passed"]:
            print(
                json.dumps(
                    invariance_report,
                    indent=2,
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
            return 1
    print(
        json.dumps(
            {
                "output_dir": output_dir.as_posix(),
                "sample_count": len(records),
                "baseline_perplexity": summary["baseline"]["perplexity"],
                "arms": {
                    budget: {
                        "relative_ppl_change_percent": arm[
                            "relative_ppl_change_percent"
                        ],
                        "last_token_top1_agreement": arm[
                            "last_token_top1_agreement"
                        ],
                        "stability_gate_passed": arm["stability_gate"][
                            "passed"
                        ],
                    }
                    for budget, arm in summary["arms"].items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
