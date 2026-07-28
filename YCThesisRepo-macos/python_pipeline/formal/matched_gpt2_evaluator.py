"""Matched exact-erf/Hermite evaluation primitives for GPT-2 MLPs.

The public study runner owns dataset and checkpoint orchestration.  This
module owns the model seam: exact-erf is the approximation reference, native
tanh-GELU is a separate sensitivity arm, and every transformer block exposes
activation and post-projection drift.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F

try:
    from .cross_model_metrics import distribution_metrics
    from .evaluation_metrics import (
        empty_error_state,
        summarize_error_state,
        update_error_state,
    )
except ImportError:
    from cross_model_metrics import distribution_metrics
    from evaluation_metrics import (
        empty_error_state,
        summarize_error_state,
        update_error_state,
    )


GPT2_BOUNDARIES = (
    "gelu_local",
    "gelu_accumulated",
    "mlp_output",
)


def _numpy(value: torch.Tensor) -> np.ndarray:
    return (
        value.detach()
        .to(device="cpu", dtype=torch.float32)
        .contiguous()
        .numpy()
    )


def _remove(handles: Iterable[Any]) -> None:
    for handle in handles:
        handle.remove()


def _loss(logits: torch.Tensor, input_ids: torch.Tensor) -> dict[str, Any]:
    labels = input_ids.detach().to("cpu")[:, 1:]
    if labels.numel() == 0:
        raise ValueError("sample has fewer than two tokens")
    loss_sum = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        reduction="sum",
    )
    return {
        "loss_sum": float(loss_sum.item()),
        "label_count": int(labels.numel()),
    }


def _baseline_forward(
    model,
    encoded: dict[str, torch.Tensor],
    *,
    exact_erf: bool,
) -> tuple[torch.Tensor, dict[str, list[np.ndarray]]]:
    layer_count = len(model.transformer.h)
    preactivation: list[np.ndarray | None] = [None] * layer_count
    activation: list[np.ndarray | None] = [None] * layer_count
    mlp_output: list[np.ndarray | None] = [None] * layer_count
    handles = []
    for index, block in enumerate(model.transformer.h):
        def activation_hook(layer_index: int):
            def hook(_module, inputs, native_output):
                preactivation[layer_index] = _numpy(inputs[0])
                output = (
                    F.gelu(inputs[0], approximate="none")
                    if exact_erf
                    else native_output
                )
                activation[layer_index] = _numpy(output)
                return output if exact_erf else None

            return hook

        def projection_hook(layer_index: int):
            def hook(_module, _inputs, output):
                mlp_output[layer_index] = _numpy(output)

            return hook

        handles.append(
            block.mlp.act.register_forward_hook(activation_hook(index))
        )
        handles.append(
            block.mlp.c_proj.register_forward_hook(projection_hook(index))
        )
    try:
        with torch.inference_mode():
            logits = model(**encoded, use_cache=False).logits.detach().to(
                device="cpu",
                dtype=torch.float32,
            )
    finally:
        _remove(handles)
    if any(
        value is None
        for value in preactivation + activation + mlp_output
    ):
        raise RuntimeError("GPT-2 baseline hooks did not capture every layer")
    return logits, {
        "preactivation": [
            value for value in preactivation if value is not None
        ],
        "activation": [value for value in activation if value is not None],
        "mlp_output": [value for value in mlp_output if value is not None],
    }


def _native_sensitivity_errors(
    exact_logits: torch.Tensor,
    native_logits: torch.Tensor,
    exact: dict[str, list[np.ndarray]],
    native: dict[str, list[np.ndarray]],
) -> dict[str, Any]:
    layers = []
    for layer_index in range(len(exact["activation"])):
        native_input = torch.from_numpy(
            native["preactivation"][layer_index]
        )
        local_reference = _numpy(
            F.gelu(native_input, approximate="none")
        )
        candidates = {
            "gelu_local": native["activation"][layer_index],
            "gelu_accumulated": native["activation"][layer_index],
            "mlp_output": native["mlp_output"][layer_index],
        }
        references = {
            "gelu_local": local_reference,
            "gelu_accumulated": exact["activation"][layer_index],
            "mlp_output": exact["mlp_output"][layer_index],
        }
        row = {}
        for boundary in GPT2_BOUNDARIES:
            state = empty_error_state()
            update_error_state(
                state,
                candidates[boundary],
                references[boundary],
            )
            row[boundary] = summarize_error_state(state)
        layers.append(row)
    logits_state = empty_error_state()
    update_error_state(
        logits_state,
        _numpy(native_logits),
        _numpy(exact_logits),
    )
    return {
        "layers": layers,
        "logits": summarize_error_state(logits_state),
    }


def _patched_forward(
    model,
    encoded: dict[str, torch.Tensor],
    evaluator,
    baseline: dict[str, list[np.ndarray]],
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    layer_states = [
        {boundary: empty_error_state() for boundary in GPT2_BOUNDARIES}
        for _ in model.transformer.h
    ]
    handles = []
    for index, block in enumerate(model.transformer.h):
        def activation_hook(layer_index: int):
            def hook(_module, inputs, _native_output):
                exact = F.gelu(inputs[0], approximate="none")
                candidate = evaluator.evaluate_tensor(inputs[0])
                local_candidate = _numpy(candidate)
                local_reference = _numpy(exact)
                update_error_state(
                    layer_states[layer_index]["gelu_local"],
                    local_candidate,
                    local_reference,
                )
                layer_states[layer_index]["gelu_local"][
                    "signed_error_sum"
                ] = float(
                    layer_states[layer_index]["gelu_local"].get(
                        "signed_error_sum", 0.0
                    )
                    + np.sum(
                        local_candidate.astype(np.float64)
                        - local_reference.astype(np.float64)
                    )
                )
                update_error_state(
                    layer_states[layer_index]["gelu_accumulated"],
                    _numpy(candidate),
                    baseline["activation"][layer_index],
                )
                return candidate

            return hook

        def projection_hook(layer_index: int):
            def hook(_module, _inputs, output):
                update_error_state(
                    layer_states[layer_index]["mlp_output"],
                    _numpy(output),
                    baseline["mlp_output"][layer_index],
                )

            return hook

        handles.append(
            block.mlp.act.register_forward_hook(activation_hook(index))
        )
        handles.append(
            block.mlp.c_proj.register_forward_hook(projection_hook(index))
        )
    try:
        with torch.inference_mode():
            logits = model(**encoded, use_cache=False).logits.detach().to(
                device="cpu",
                dtype=torch.float32,
            )
    finally:
        _remove(handles)
    summarized = []
    for layer in layer_states:
        row = {}
        for boundary, state in layer.items():
            row[boundary] = summarize_error_state(state)
            if boundary == "gelu_local":
                row[boundary]["signed_mean"] = float(
                    state.get("signed_error_sum", 0.0) / state["count"]
                )
        summarized.append(row)
    return logits, summarized


def evaluate_encoded_sample(
    model,
    encoded: dict[str, torch.Tensor],
    evaluator_entries: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate one already-tokenized sample through all matched GPT-2 arms."""

    exact_logits, baseline = _baseline_forward(
        model,
        encoded,
        exact_erf=True,
    )
    native_logits, native_captures = _baseline_forward(
        model,
        encoded,
        exact_erf=False,
    )
    native_errors = _native_sensitivity_errors(
        exact_logits,
        native_logits,
        baseline,
        native_captures,
    )
    result: dict[str, Any] = {
        "schema_version": "matched-gpt2-sample-v1",
        "token_count": int(encoded["input_ids"].shape[1]),
        "exact_erf_baseline": _loss(exact_logits, encoded["input_ids"]),
        "native_tanh_sensitivity": {
            **_loss(native_logits, encoded["input_ids"]),
            **distribution_metrics(exact_logits, native_logits),
            **native_errors,
        },
        "arms": {},
    }
    for entry in evaluator_entries:
        candidate_logits, layers = _patched_forward(
            model,
            encoded,
            entry["evaluator"],
            baseline,
        )
        logits_state = empty_error_state()
        update_error_state(
            logits_state,
            _numpy(candidate_logits),
            _numpy(exact_logits),
        )
        result["arms"][str(int(entry["budget"]))] = {
            "config_sha256": entry["config_sha256"],
            "lut_sha256": entry["lut_sha256"],
            **_loss(candidate_logits, encoded["input_ids"]),
            **distribution_metrics(exact_logits, candidate_logits),
            "logits": summarize_error_state(logits_state),
            "layers": layers,
        }
    return result


def _last_word_exact_match(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    target_token_ids: list[int],
) -> bool:
    target_count = len(target_token_ids)
    sequence_length = int(input_ids.shape[1])
    if target_count <= 0 or sequence_length <= target_count:
        raise ValueError("LAMBADA target does not fit the encoded sequence")
    targets = input_ids.detach().to("cpu")[:, -target_count:]
    expected = torch.tensor(
        target_token_ids, dtype=targets.dtype
    ).reshape(1, -1)
    if not torch.equal(targets, expected):
        raise ValueError("encoded sequence does not retain the LAMBADA target")
    predictions = logits[
        :, sequence_length - target_count - 1 : sequence_length - 1, :
    ].argmax(dim=-1)
    return bool(torch.equal(predictions, targets))


def _activation_only_forward(
    model,
    encoded: dict[str, torch.Tensor],
    evaluator=None,
) -> torch.Tensor:
    handles = []
    for block in model.transformer.h:
        def hook(_module, inputs, _native_output):
            if evaluator is None:
                return F.gelu(inputs[0], approximate="none")
            return evaluator.evaluate_tensor(inputs[0])

        handles.append(block.mlp.act.register_forward_hook(hook))
    try:
        with torch.inference_mode():
            return model(**encoded, use_cache=False).logits.detach().to(
                device="cpu", dtype=torch.float32
            )
    finally:
        _remove(handles)


def evaluate_lambada_encoded_sample(
    model,
    encoded: dict[str, torch.Tensor],
    target_token_ids: list[int],
    evaluator_entries: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate standard autoregressive exact match over the final word."""

    exact_logits = _activation_only_forward(model, encoded)
    result = {
        "schema_version": "matched-gpt2-lambada-task-v1",
        "target_token_ids": target_token_ids,
        "baseline_exact_match": _last_word_exact_match(
            exact_logits, encoded["input_ids"], target_token_ids
        ),
        "arms": {},
    }
    for entry in evaluator_entries:
        candidate_logits = _activation_only_forward(
            model, encoded, entry["evaluator"]
        )
        result["arms"][str(int(entry["budget"]))] = {
            "exact_match": _last_word_exact_match(
                candidate_logits,
                encoded["input_ids"],
                target_token_ids,
            )
        }
    return result
