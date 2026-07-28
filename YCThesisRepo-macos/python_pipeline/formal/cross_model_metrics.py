"""Shared model-behavior and propagation metrics."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def distribution_metrics(
    baseline_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
) -> dict[str, Any]:
    if baseline_logits.shape != candidate_logits.shape:
        raise ValueError("baseline and candidate logits shapes must match")
    if baseline_logits.ndim != 3 or baseline_logits.numel() == 0:
        raise ValueError("logits must be a non-empty [batch, token, vocab] tensor")
    log_p = F.log_softmax(baseline_logits.to(torch.float64), dim=-1)
    log_q = F.log_softmax(candidate_logits.to(torch.float64), dim=-1)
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
    baseline_top = torch.topk(baseline_logits, k, dim=-1).indices
    candidate_top = torch.topk(candidate_logits, k, dim=-1).indices
    overlap = (
        baseline_top.unsqueeze(-1)
        .eq(candidate_top.unsqueeze(-2))
        .any(dim=-1)
        .sum(dim=-1)
        .to(torch.float64)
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
                candidate_logits[:, -1, :].argmax(dim=-1),
            )
        ),
    }


def normalized_propagation_gain(
    downstream: dict[str, Any],
    local: dict[str, Any],
) -> float:
    downstream_error = float(downstream["relative_l2"])
    local_error = float(local["relative_l2"])
    if local_error == 0.0:
        if downstream_error == 0.0:
            return 0.0
        raise ValueError("cannot normalize downstream drift by zero local error")
    return downstream_error / local_error
