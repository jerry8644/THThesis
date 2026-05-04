#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS_DIR = REPO_ROOT / "code" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])

import numpy as np  # noqa: E402

from run_fda_rq1_rq3_pilot import (  # noqa: E402
    DEFAULT_SEED,
    RECORD_METRIC_FIELDS,
    SCENARIO_METRIC_FIELDS,
    ModelState,
    RecordData,
    _abs_diff,
    _aggregate_scenario_metrics,
    _evaluate_rows,
    _fit_logreg,
    _labels_from_events,
    _load_record,
    _match_events,
    _parse_offsets,
    _pick_events,
    _precision_recall_f1,
    _read_csv_dicts,
    _roc_auc,
    _safe_mean,
    _sample_f1,
    _sample_training_indices,
    _standardizer,
    _target_placement,
    _temporal_stats,
    _train_source_model,
    _window_features,
    _write_csv,
)
from run_fda_rq2_pilot import _record_normalized_cache  # noqa: E402


DEFAULT_MANIFEST = REPO_ROOT / "results" / "fda_splits" / "rq2_pilot" / "split_manifest.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "fda_experiments" / "rq2_shared_backbone"

MODEL_VARIANTS = [
    "placement_specific_raw",
    "pooled_raw",
    "pooled_neural",
    "pooled_neural_sequence",
    "pooled_sequence_frozen_head",
    "domain_invariant_sequence_frozen_head",
    "shared_backbone_supervised",
    "shared_backbone_domain_invariant",
    "shared_backbone_sequence_supervised",
    "shared_backbone_sequence_domain_invariant",
    "normalized_pooled_proxy",
]
NEURAL_VARIANTS = {
    "pooled_neural",
    "pooled_neural_sequence",
    "pooled_sequence_frozen_head",
    "domain_invariant_sequence_frozen_head",
    "shared_backbone_supervised",
    "shared_backbone_domain_invariant",
    "shared_backbone_sequence_supervised",
    "shared_backbone_sequence_domain_invariant",
}
SEQUENCE_VARIANTS = {
    "pooled_neural_sequence",
    "pooled_sequence_frozen_head",
    "domain_invariant_sequence_frozen_head",
    "shared_backbone_sequence_supervised",
    "shared_backbone_sequence_domain_invariant",
}
FROZEN_BACKBONE_VARIANTS = {
    "pooled_sequence_frozen_head",
    "domain_invariant_sequence_frozen_head",
    "shared_backbone_supervised",
    "shared_backbone_domain_invariant",
    "shared_backbone_sequence_supervised",
    "shared_backbone_sequence_domain_invariant",
}
DOMAIN_INVARIANT_VARIANTS = {
    "domain_invariant_sequence_frozen_head",
    "shared_backbone_domain_invariant",
    "shared_backbone_sequence_domain_invariant",
}

RQ2_STABILITY_FIELDS = [
    "scenario_id",
    "model_variant",
    "target_placement",
    "within_baseline_scenario_id",
    "scenario_timing_mae_sec",
    "within_timing_mae_sec",
    "generalization_gap_sec",
    "scenario_event_f1",
    "within_event_f1",
    "event_f1_delta",
    "interpretation",
]

RQ2_PROBE_FIELDS = [
    "scenario_id",
    "model_variant",
    "representation_kind",
    "probe_target",
    "n_classes",
    "n_probe_train",
    "n_probe_eval",
    "eval_accuracy",
    "eval_auc",
    "interpretation",
]


@dataclass(frozen=True)
class TorchTrainState:
    model: Any
    device: Any
    base_mu: np.ndarray
    base_sd: np.ndarray
    window_radius: int
    rep_head: ModelState | None
    representation_kind: str
    architecture: str
    sequence_len_samples: int = 0
    sequence_stride_samples: int = 0


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _require_torch() -> Any:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        return torch, nn, F
    except Exception as exc:
        raise RuntimeError(
            "PyTorch is required for `pooled_neural`, `shared_backbone_supervised`, "
            "`shared_backbone_domain_invariant`, and V2 sequence variants. Install dependencies with "
            "`python3 -m pip install -r requirements.txt`, or run only raw/proxy "
            "variants using `--model-variant pooled_raw --model-variant normalized_pooled_proxy`."
        ) from exc


def _limit_rows_by_role(rows: Sequence[Dict[str, str]], max_records_per_role: int) -> List[Dict[str, str]]:
    if max_records_per_role <= 0:
        return list(rows)
    grouped: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["scenario_id"], row["role"], row.get("model_variant", ""))].append(row)
    out: List[Dict[str, str]] = []
    for key in sorted(grouped):
        out.extend(grouped[key][: int(max_records_per_role)])
    return out


def _build_stability_rows(scenario_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    metrics = {
        (str(r["scenario_id"]), str(r["model_variant"])): r
        for r in scenario_rows
        if str(r["eval_role"]) == "test"
    }
    out: List[Dict[str, Any]] = []
    for (scenario_id, model_variant), row in sorted(metrics.items()):
        if scenario_id.startswith("rq2_within_"):
            continue
        target = _target_placement(scenario_id)
        within_id = f"rq2_within_{target}" if target else ""
        within = metrics.get((within_id, model_variant))
        scenario_mae = float(row["timing_mae_sec"])
        scenario_f1 = float(row["event_f1"])
        within_mae = float(within["timing_mae_sec"]) if within is not None else float("nan")
        within_f1 = float(within["event_f1"]) if within is not None else float("nan")
        gap = scenario_mae - within_mae if np.isfinite(scenario_mae) and np.isfinite(within_mae) else float("nan")
        f1_delta = scenario_f1 - within_f1 if np.isfinite(scenario_f1) and np.isfinite(within_f1) else float("nan")
        if np.isfinite(gap):
            interp = "cross-domain timing error is higher than within-setting" if gap > 0 else "cross-domain timing error is not higher than within-setting"
        else:
            interp = "within-setting baseline missing"
        out.append(
            {
                "scenario_id": scenario_id,
                "model_variant": model_variant,
                "target_placement": target,
                "within_baseline_scenario_id": within_id,
                "scenario_timing_mae_sec": scenario_mae,
                "within_timing_mae_sec": within_mae,
                "generalization_gap_sec": gap,
                "scenario_event_f1": scenario_f1,
                "within_event_f1": within_f1,
                "event_f1_delta": f1_delta,
                "interpretation": interp,
            }
        )
    return out


def _base_standardizer(rows: Sequence[Dict[str, str]], event: str, cache: Dict[Tuple[str, str], RecordData]) -> Tuple[np.ndarray, np.ndarray]:
    n = 0
    s = None
    ss = None
    for row in rows:
        rec = _load_record(row, event, cache)
        x = rec.base_features.astype(float)
        if s is None:
            s = np.zeros((1, x.shape[1]), dtype=float)
            ss = np.zeros((1, x.shape[1]), dtype=float)
        s += np.sum(x, axis=0, keepdims=True)
        ss += np.sum(x * x, axis=0, keepdims=True)
        n += int(x.shape[0])
    if n <= 0 or s is None or ss is None:
        raise ValueError("No samples available for neural feature standardization")
    mu = s / float(n)
    var = np.maximum((ss / float(n)) - mu * mu, 1e-8)
    sd = np.sqrt(var)
    sd[sd == 0] = 1.0
    return mu.astype(float), sd.astype(float)


def _window_radius_samples(rows: Sequence[Dict[str, str]], event: str, cache: Dict[Tuple[str, str], RecordData], half_window_sec: float) -> int:
    fs_vals = [_load_record(row, event, cache).sampling_rate_hz for row in rows[: min(10, len(rows))]]
    fs = float(np.median(fs_vals)) if fs_vals else 100.0
    return max(2, int(round(float(half_window_sec) * fs)))


def _extract_center_windows(base: np.ndarray, centers: np.ndarray, radius: int, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    x = (base.astype(float) - mu) / sd
    pad = int(radius)
    padded = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    windows = [padded[int(idx) : int(idx) + 2 * pad + 1] for idx in centers.astype(int)]
    if not windows:
        return np.empty((0, base.shape[1], 2 * pad + 1), dtype=np.float32)
    arr = np.stack(windows, axis=0).astype(np.float32)
    return np.transpose(arr, (0, 2, 1))


def _neural_training_arrays(
    rows: Sequence[Dict[str, str]],
    *,
    args: argparse.Namespace,
    rng: np.random.Generator,
    cache: Dict[Tuple[str, str], RecordData],
    base_mu: np.ndarray,
    base_sd: np.ndarray,
    radius: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int], Dict[str, int]]:
    placement_map = {v: i for i, v in enumerate(sorted({row["placement"] for row in rows}))}
    subject_map = {v: i for i, v in enumerate(sorted({row["subject_id"] for row in rows}))}
    x_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    p_parts: List[np.ndarray] = []
    s_parts: List[np.ndarray] = []
    for row in rows:
        rec = _load_record(row, str(args.event), cache)
        y_all = _labels_from_events(len(rec.t), rec.event_indices, rec.sampling_rate_hz, float(args.label_tol_sec))
        keep = _sample_training_indices(y_all, rng, neg_per_pos=int(args.neg_per_pos))
        if keep.size == 0:
            continue
        x_parts.append(_extract_center_windows(rec.base_features, keep, radius, base_mu, base_sd))
        y_parts.append(y_all[keep].astype(np.float32))
        p_parts.append(np.full(keep.shape, placement_map[row["placement"]], dtype=np.int64))
        s_parts.append(np.full(keep.shape, subject_map[row["subject_id"]], dtype=np.int64))

    if not x_parts:
        raise ValueError("No trainable neural windows were built")

    x = np.concatenate(x_parts, axis=0)
    y = np.concatenate(y_parts, axis=0).astype(np.float32)
    placement_y = np.concatenate(p_parts, axis=0).astype(np.int64)
    subject_y = np.concatenate(s_parts, axis=0).astype(np.int64)
    max_samples = int(args.max_train_samples)
    if max_samples > 0 and len(y) > max_samples:
        keep = rng.choice(np.arange(len(y)), size=max_samples, replace=False)
        x = x[keep]
        y = y[keep]
        placement_y = placement_y[keep]
        subject_y = subject_y[keep]
    return x, y, placement_y, subject_y, placement_map, subject_map


def _variant_architecture(model_variant: str, args: argparse.Namespace) -> str:
    if model_variant in SEQUENCE_VARIANTS:
        return "sequence_tcn"
    if model_variant in {"pooled_neural", "shared_backbone_supervised", "shared_backbone_domain_invariant"}:
        return "window_cnn"
    return str(args.neural_architecture)


def _is_frozen_backbone_variant(model_variant: str) -> bool:
    return model_variant in FROZEN_BACKBONE_VARIANTS


def _is_domain_invariant_variant(model_variant: str) -> bool:
    return model_variant in DOMAIN_INVARIANT_VARIANTS


def _sequence_shape_samples(
    rows: Sequence[Dict[str, str]],
    event: str,
    cache: Dict[Tuple[str, str], RecordData],
    *,
    sequence_len_sec: float,
    sequence_stride_sec: float,
) -> Tuple[int, int]:
    fs_vals = [_load_record(row, event, cache).sampling_rate_hz for row in rows[: min(10, len(rows))]]
    fs = float(np.median(fs_vals)) if fs_vals else 100.0
    seq_len = max(8, int(round(float(sequence_len_sec) * fs)))
    seq_stride = max(1, int(round(float(sequence_stride_sec) * fs)))
    return seq_len, seq_stride


def _segment_starts(n: int, seq_len: int, stride: int) -> np.ndarray:
    if n <= seq_len:
        return np.asarray([0], dtype=int)
    starts = list(range(0, n - seq_len + 1, max(1, int(stride))))
    last = n - seq_len
    if starts[-1] != last:
        starts.append(last)
    return np.asarray(starts, dtype=int)


def _extract_sequence_segments(
    base: np.ndarray,
    labels: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    mu: np.ndarray,
    sd: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    x = (base.astype(float) - mu) / sd
    y = labels.astype(np.float32)
    if len(x) < seq_len:
        pad = int(seq_len - len(x))
        x = np.pad(x, ((0, pad), (0, 0)), mode="edge")
        y = np.pad(y, (0, pad), mode="constant", constant_values=0)
    x_parts = []
    y_parts = []
    for start in starts.astype(int):
        end = int(start) + int(seq_len)
        x_parts.append(x[int(start) : end])
        y_parts.append(y[int(start) : end])
    x_arr = np.stack(x_parts, axis=0).astype(np.float32)
    y_arr = np.stack(y_parts, axis=0).astype(np.float32)
    return np.transpose(x_arr, (0, 2, 1)), y_arr


def _sequence_training_arrays(
    rows: Sequence[Dict[str, str]],
    *,
    args: argparse.Namespace,
    rng: np.random.Generator,
    cache: Dict[Tuple[str, str], RecordData],
    base_mu: np.ndarray,
    base_sd: np.ndarray,
    seq_len: int,
    seq_stride: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int], Dict[str, int]]:
    placement_map = {v: i for i, v in enumerate(sorted({row["placement"] for row in rows}))}
    subject_map = {v: i for i, v in enumerate(sorted({row["subject_id"] for row in rows}))}
    x_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    p_parts: List[np.ndarray] = []
    s_parts: List[np.ndarray] = []
    for row in rows:
        rec = _load_record(row, str(args.event), cache)
        y_all = _labels_from_events(len(rec.t), rec.event_indices, rec.sampling_rate_hz, float(args.label_tol_sec))
        starts = _segment_starts(len(rec.t), seq_len, seq_stride)
        if starts.size == 0:
            continue
        x_seg, y_seg = _extract_sequence_segments(rec.base_features, y_all, starts, seq_len, base_mu, base_sd)
        x_parts.append(x_seg)
        y_parts.append(y_seg)
        p_parts.append(np.full((len(x_seg),), placement_map[row["placement"]], dtype=np.int64))
        s_parts.append(np.full((len(x_seg),), subject_map[row["subject_id"]], dtype=np.int64))

    if not x_parts:
        raise ValueError("No trainable neural sequence segments were built")

    x = np.concatenate(x_parts, axis=0)
    y = np.concatenate(y_parts, axis=0).astype(np.float32)
    placement_y = np.concatenate(p_parts, axis=0).astype(np.int64)
    subject_y = np.concatenate(s_parts, axis=0).astype(np.int64)
    max_segments = int(args.max_train_samples)
    if max_segments > 0 and len(y) > max_segments:
        keep = rng.choice(np.arange(len(y)), size=max_segments, replace=False)
        x = x[keep]
        y = y[keep]
        placement_y = placement_y[keep]
        subject_y = subject_y[keep]
    return x, y, placement_y, subject_y, placement_map, subject_map


def _make_torch_model(n_channels: int, n_placements: int, n_subjects: int, args: argparse.Namespace, architecture: str) -> Tuple[Any, Any]:
    torch, nn, _F = _require_torch()

    class GradReverse(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any, lambd: float) -> Any:
            ctx.lambd = float(lambd)
            return x.view_as(x)

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> Tuple[Any, None]:
            return -ctx.lambd * grad_output, None

    class RQ2WindowBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            hidden = int(args.hidden_channels)
            z_dim = int(args.representation_dim)
            self.conv = nn.Sequential(
                nn.Conv1d(n_channels, hidden, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.proj = nn.Sequential(nn.Flatten(), nn.Linear(hidden, z_dim), nn.ReLU())
            self.event_head = nn.Linear(z_dim, 1)
            self.placement_head = nn.Linear(z_dim, max(1, n_placements))
            self.subject_head = nn.Linear(z_dim, max(1, n_subjects))

        def encode(self, x: Any) -> Any:
            return self.proj(self.conv(x))

        def forward(self, x: Any, grl_lambda: float = 0.0) -> Tuple[Any, Any, Any, Any]:
            z = self.encode(x)
            event = self.event_head(z).squeeze(-1)
            z_domain = GradReverse.apply(z, float(grl_lambda)) if grl_lambda else z
            return event, self.placement_head(z_domain), self.subject_head(z_domain), z

    class ResidualDilatedBlock(nn.Module):
        def __init__(self, channels: int, dilation: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(channels, channels, kernel_size=5, padding=2 * dilation, dilation=dilation),
                nn.ReLU(),
                nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            )
            self.act = nn.ReLU()

        def forward(self, x: Any) -> Any:
            return self.act(x + self.net(x))

    class RQ2SequenceBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            hidden = int(args.hidden_channels)
            z_dim = int(args.representation_dim)
            self.stem = nn.Sequential(nn.Conv1d(n_channels, hidden, kernel_size=5, padding=2), nn.ReLU())
            self.blocks = nn.Sequential(
                ResidualDilatedBlock(hidden, dilation=1),
                ResidualDilatedBlock(hidden, dilation=2),
                ResidualDilatedBlock(hidden, dilation=4),
            )
            self.proj = nn.Sequential(nn.Conv1d(hidden, z_dim, kernel_size=1), nn.ReLU())
            self.event_head = nn.Conv1d(z_dim, 1, kernel_size=1)
            self.placement_head = nn.Linear(2 * z_dim, max(1, n_placements))
            self.subject_head = nn.Linear(2 * z_dim, max(1, n_subjects))

        def encode(self, x: Any) -> Any:
            return self.proj(self.blocks(self.stem(x)))

        def _domain_summary(self, z: Any) -> Any:
            z_mean = z.mean(dim=2)
            z_max = z.max(dim=2).values
            return torch.cat([z_mean, z_max], dim=1)

        def forward(self, x: Any, grl_lambda: float = 0.0) -> Tuple[Any, Any, Any, Any]:
            z = self.encode(x)
            event = self.event_head(z).squeeze(1)
            summary = self._domain_summary(z)
            summary_domain = GradReverse.apply(summary, float(grl_lambda)) if grl_lambda else summary
            return event, self.placement_head(summary_domain), self.subject_head(summary_domain), z

    if architecture == "sequence_tcn":
        return RQ2SequenceBackbone(), torch
    return RQ2WindowBackbone(), torch


def _train_neural_model(
    rows: Sequence[Dict[str, str]],
    *,
    model_variant: str,
    args: argparse.Namespace,
    rng: np.random.Generator,
    cache: Dict[Tuple[str, str], RecordData],
) -> TorchTrainState:
    torch, _nn, F = _require_torch()
    torch.manual_seed(int(args.seed))
    device = torch.device(str(args.device))
    architecture = _variant_architecture(model_variant, args)
    base_mu, base_sd = _base_standardizer(rows, str(args.event), cache)
    radius = 0
    seq_len = 0
    seq_stride = 0
    if architecture == "sequence_tcn":
        seq_len, seq_stride = _sequence_shape_samples(
            rows,
            str(args.event),
            cache,
            sequence_len_sec=float(args.sequence_len_sec),
            sequence_stride_sec=float(args.sequence_stride_sec),
        )
        x, y, placement_y, subject_y, placement_map, subject_map = _sequence_training_arrays(
            rows,
            args=args,
            rng=rng,
            cache=cache,
            base_mu=base_mu,
            base_sd=base_sd,
            seq_len=seq_len,
            seq_stride=seq_stride,
        )
    else:
        radius = _window_radius_samples(rows, str(args.event), cache, float(args.neural_half_window_sec))
        x, y, placement_y, subject_y, placement_map, subject_map = _neural_training_arrays(
            rows,
            args=args,
            rng=rng,
            cache=cache,
            base_mu=base_mu,
            base_sd=base_sd,
            radius=radius,
        )

    model, torch_mod = _make_torch_model(x.shape[1], len(placement_map), len(subject_map), args, architecture)
    model.to(device)
    opt = torch_mod.optim.Adam(model.parameters(), lr=float(args.neural_lr), weight_decay=float(args.neural_weight_decay))

    xt = torch_mod.from_numpy(x).to(device)
    yt = torch_mod.from_numpy(y).to(device)
    pt = torch_mod.from_numpy(placement_y).to(device)
    st = torch_mod.from_numpy(subject_y).to(device)
    pos_rate = float(np.mean(y)) if y.size else 0.0
    pos_weight = torch_mod.tensor([(1.0 - pos_rate) / max(pos_rate, 1e-6)], dtype=torch_mod.float32, device=device)
    idx = np.arange(len(y))
    batch_size = int(args.neural_batch_size)
    grl = float(args.domain_lambda) if _is_domain_invariant_variant(model_variant) else 0.0

    model.train()
    for _epoch in range(int(args.neural_epochs)):
        rng.shuffle(idx)
        for start in range(0, len(idx), batch_size):
            j_np = idx[start : start + batch_size]
            j = torch_mod.as_tensor(j_np, dtype=torch_mod.long, device=device)
            event_logits, placement_logits, subject_logits, _z = model(xt[j], grl_lambda=grl)
            if architecture == "sequence_tcn":
                loss = F.binary_cross_entropy_with_logits(event_logits, yt[j], pos_weight=pos_weight)
            else:
                loss = F.binary_cross_entropy_with_logits(event_logits, yt[j], pos_weight=pos_weight)
            if grl:
                domain_target = str(args.domain_target)
                if domain_target in {"placement", "both"} and len(placement_map) > 1:
                    loss = loss + float(args.domain_loss_weight) * F.cross_entropy(placement_logits, pt[j])
                if domain_target in {"subject", "both"} and len(subject_map) > 1:
                    loss = loss + float(args.domain_loss_weight) * F.cross_entropy(subject_logits, st[j])
            opt.zero_grad()
            loss.backward()
            opt.step()

    rep_head: ModelState | None = None
    representation_kind = "end_to_end_neural_event_model"
    if _is_frozen_backbone_variant(model_variant):
        if architecture == "sequence_tcn":
            z_seq = _encode_sequences(model, torch_mod, device, x, int(args.neural_batch_size))
            z = np.transpose(z_seq, (0, 2, 1)).reshape(-1, z_seq.shape[1])
            yy = y.reshape(-1).astype(float)
            max_head = int(args.max_rep_head_samples)
            if max_head > 0 and len(yy) > max_head:
                keep = rng.choice(np.arange(len(yy)), size=max_head, replace=False)
                z = z[keep]
                yy = yy[keep]
        else:
            z = _encode_windows(model, torch_mod, device, x, int(args.neural_batch_size))
            yy = y.astype(float)
        z_mu, z_sd = _standardizer(z)
        w, b = _fit_logreg(
            (z - z_mu) / z_sd,
            yy,
            lr=float(args.lr),
            l2=float(args.l2),
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            seed=int(args.seed) + 101,
        )
        rep_head = ModelState(w=w, b=b, mu=z_mu, sd=z_sd)
        representation_kind = "frozen_sequence_backbone_event_head" if architecture == "sequence_tcn" else "frozen_backbone_event_head"
    elif architecture == "sequence_tcn":
        representation_kind = "end_to_end_sequence_neural_event_model"

    return TorchTrainState(
        model=model,
        device=device,
        base_mu=base_mu,
        base_sd=base_sd,
        window_radius=radius,
        rep_head=rep_head,
        representation_kind=representation_kind,
        architecture=architecture,
        sequence_len_samples=seq_len,
        sequence_stride_samples=seq_stride,
    )


def _encode_windows(model: Any, torch_mod: Any, device: Any, x: np.ndarray, batch_size: int) -> np.ndarray:
    model.eval()
    out: List[np.ndarray] = []
    with torch_mod.no_grad():
        for start in range(0, len(x), int(batch_size)):
            xb = torch_mod.from_numpy(x[start : start + int(batch_size)]).to(device)
            z = model.encode(xb).detach().cpu().numpy()
            out.append(z.astype(float))
    return np.vstack(out).astype(float) if out else np.empty((0, 0), dtype=float)


def _encode_sequences(model: Any, torch_mod: Any, device: Any, x: np.ndarray, batch_size: int) -> np.ndarray:
    model.eval()
    out: List[np.ndarray] = []
    with torch_mod.no_grad():
        for start in range(0, len(x), int(batch_size)):
            xb = torch_mod.from_numpy(x[start : start + int(batch_size)]).to(device)
            z = model.encode(xb).detach().cpu().numpy()
            out.append(z.astype(float))
    return np.concatenate(out, axis=0).astype(float) if out else np.empty((0, 0, 0), dtype=float)


def _standardized_record_sequence(rec: RecordData, state: TorchTrainState) -> np.ndarray:
    x = (rec.base_features.astype(float) - state.base_mu) / state.base_sd
    return np.transpose(x[None, :, :].astype(np.float32), (0, 2, 1))


def _predict_neural_record(
    row: Dict[str, str],
    state: TorchTrainState,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> Tuple[RecordData, np.ndarray, np.ndarray]:
    torch, _nn, _F = _require_torch()
    rec = _load_record(row, str(args.event), cache)
    y = _labels_from_events(len(rec.t), rec.event_indices, rec.sampling_rate_hz, float(args.label_tol_sec))
    state.model.eval()
    if state.architecture == "sequence_tcn":
        x = _standardized_record_sequence(rec, state)
        with torch.no_grad():
            xb = torch.from_numpy(x).to(state.device)
            if state.rep_head is None:
                logits, _pl, _sl, _z = state.model(xb, grl_lambda=0.0)
                p = torch.sigmoid(logits[0]).detach().cpu().numpy()
            else:
                z = state.model.encode(xb).detach().cpu().numpy()[0].astype(float).T
                z_std = (z - state.rep_head.mu) / state.rep_head.sd
                p = 1.0 / (1.0 + np.exp(-np.clip(z_std @ state.rep_head.w + state.rep_head.b, -50.0, 50.0)))
        return rec, y.astype(int), np.asarray(p, dtype=float).reshape(-1)

    centers = np.arange(len(rec.t), dtype=int)
    x = _extract_center_windows(rec.base_features, centers, state.window_radius, state.base_mu, state.base_sd)
    probs: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x), int(args.neural_eval_batch_size)):
            xb = torch.from_numpy(x[start : start + int(args.neural_eval_batch_size)]).to(state.device)
            if state.rep_head is None:
                logits, _pl, _sl, _z = state.model(xb, grl_lambda=0.0)
                p = torch.sigmoid(logits).detach().cpu().numpy()
            else:
                z = state.model.encode(xb).detach().cpu().numpy().astype(float)
                z_std = (z - state.rep_head.mu) / state.rep_head.sd
                p = 1.0 / (1.0 + np.exp(-np.clip(z_std @ state.rep_head.w + state.rep_head.b, -50.0, 50.0)))
            probs.append(np.asarray(p, dtype=float).reshape(-1))
    return rec, y.astype(int), np.concatenate(probs).astype(float)


def _evaluate_neural_rows(
    rows: Sequence[Dict[str, str]],
    state: TorchTrainState,
    *,
    model_variant: str,
    eval_role: str,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        rec, y, p = _predict_neural_record(row, state, args, cache)
        pred_idx = _pick_events(rec.t, p, rec.sampling_rate_hz, float(args.min_sep_sec), float(args.peak_threshold))
        pred_times = rec.t[pred_idx]
        errors, fp, fn = _match_events(pred_times, rec.event_times, float(args.match_tol_sec))
        tp = int(errors.size)
        precision, recall, event_f1 = _precision_recall_f1(tp, fp, fn)
        ref_temporal = _temporal_stats(rec.event_times)
        pred_temporal = _temporal_stats(pred_times)
        out.append(
            {
                "scenario_id": row["scenario_id"],
                "rq": row["rq"],
                "model_variant": model_variant,
                "eval_role": eval_role,
                "record_id": row["record_id"],
                "subject_id": row["subject_id"],
                "session_id": row["session_id"],
                "phone": row["phone"],
                "placement": row["placement"],
                "orientation_deg": row["orientation_deg"],
                "task": row["task"],
                "support_k": row.get("support_k", ""),
                "n_samples": int(len(y)),
                "n_ref_events": int(len(rec.event_times)),
                "n_pred_events": int(len(pred_times)),
                "sample_auc": _roc_auc(y, p),
                "sample_f1": _sample_f1(y, p, threshold=float(args.sample_threshold)),
                "event_tp": tp,
                "event_fp": int(fp),
                "event_fn": int(fn),
                "event_precision": precision,
                "event_recall": recall,
                "event_f1": event_f1,
                "timing_mae_sec": float(np.mean(errors)) if errors.size else float("nan"),
                "timing_rmse_sec": float(np.sqrt(np.mean(errors**2))) if errors.size else float("nan"),
                "step_time_ref_sec": ref_temporal["step_time_sec"],
                "step_time_pred_sec": pred_temporal["step_time_sec"],
                "step_time_abs_error_sec": _abs_diff(pred_temporal["step_time_sec"], ref_temporal["step_time_sec"]),
                "stride_time_ref_sec": ref_temporal["stride_time_sec"],
                "stride_time_pred_sec": pred_temporal["stride_time_sec"],
                "stride_time_abs_error_sec": _abs_diff(pred_temporal["stride_time_sec"], ref_temporal["stride_time_sec"]),
                "cadence_ref_spm": ref_temporal["cadence_spm"],
                "cadence_pred_spm": pred_temporal["cadence_spm"],
                "cadence_abs_error_spm": _abs_diff(pred_temporal["cadence_spm"], ref_temporal["cadence_spm"]),
            }
        )
    return out


def _sample_raw_probe_features(
    rows: Sequence[Dict[str, str]],
    *,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> Tuple[np.ndarray, List[str], List[str]]:
    offsets_sec = _parse_offsets(str(args.feature_offsets_sec))
    x_parts: List[np.ndarray] = []
    placements: List[str] = []
    subjects: List[str] = []
    for row in rows:
        rec = _load_record(row, str(args.event), cache)
        x = _window_features(rec.base_features, rec.sampling_rate_hz, offsets_sec)
        if x.size == 0:
            continue
        step = max(1, int(np.ceil(len(x) / max(1, int(args.max_probe_samples_per_record)))))
        xs = x[::step][: int(args.max_probe_samples_per_record)]
        x_parts.append(xs.astype(float))
        placements.extend([row["placement"]] * len(xs))
        subjects.extend([row["subject_id"]] * len(xs))
    if not x_parts:
        return np.empty((0, 0), dtype=float), [], []
    return np.vstack(x_parts).astype(float), placements, subjects


def _sample_neural_probe_features(
    rows: Sequence[Dict[str, str]],
    state: TorchTrainState,
    *,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> Tuple[np.ndarray, List[str], List[str]]:
    torch, _nn, _F = _require_torch()
    x_parts: List[np.ndarray] = []
    placements: List[str] = []
    subjects: List[str] = []
    for row in rows:
        rec = _load_record(row, str(args.event), cache)
        centers = np.arange(len(rec.t), dtype=int)
        step = max(1, int(np.ceil(len(centers) / max(1, int(args.max_probe_samples_per_record)))))
        centers = centers[::step][: int(args.max_probe_samples_per_record)]
        if state.architecture == "sequence_tcn":
            x = _standardized_record_sequence(rec, state)
            z_seq = _encode_sequences(state.model, torch, state.device, x, int(args.neural_eval_batch_size))
            z = z_seq[0][:, centers].T.astype(float)
        else:
            x = _extract_center_windows(rec.base_features, centers, state.window_radius, state.base_mu, state.base_sd)
            z = _encode_windows(state.model, torch, state.device, x, int(args.neural_eval_batch_size))
        x_parts.append(z.astype(float))
        placements.extend([row["placement"]] * len(z))
        subjects.extend([row["subject_id"]] * len(z))
    if not x_parts:
        return np.empty((0, 0), dtype=float), [], []
    return np.vstack(x_parts).astype(float), placements, subjects


def _probe_auc_binary(y: np.ndarray, score: np.ndarray) -> float:
    labels = sorted(set(int(v) for v in y.tolist()))
    if len(labels) != 2:
        return float("nan")
    y01 = (y == labels[1]).astype(int)
    return _roc_auc(y01, score.astype(float))


def _centroid_probe_rows(
    scenario_id: str,
    model_variant: str,
    representation_kind: str,
    x: np.ndarray,
    placements: Sequence[str],
    subjects: Sequence[str],
    *,
    seed: int,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for target, labels in [("placement", placements), ("subject_id", subjects)]:
        y_labels = np.asarray(labels, dtype=str)
        classes = sorted(set(y_labels.tolist()))
        if x.size == 0 or len(classes) < 2 or len(y_labels) < 10:
            out.append(
                {
                    "scenario_id": scenario_id,
                    "model_variant": model_variant,
                    "representation_kind": representation_kind,
                    "probe_target": target,
                    "n_classes": len(classes),
                    "n_probe_train": 0,
                    "n_probe_eval": 0,
                    "eval_accuracy": float("nan"),
                    "eval_auc": float("nan"),
                    "interpretation": "not enough classes or samples for a source-domain probe",
                }
            )
            continue
        rng = np.random.default_rng(int(seed) + (17 if target == "placement" else 29))
        train_parts: List[np.ndarray] = []
        eval_parts: List[np.ndarray] = []
        for c in classes:
            class_idx = np.where(y_labels == c)[0]
            rng.shuffle(class_idx)
            if class_idx.size == 1:
                train_parts.append(class_idx)
                eval_parts.append(class_idx)
            else:
                split = max(1, int(round(0.7 * len(class_idx))))
                split = min(split, len(class_idx) - 1)
                train_parts.append(class_idx[:split])
                eval_parts.append(class_idx[split:])
        train_idx = np.concatenate(train_parts).astype(int)
        eval_idx = np.concatenate(eval_parts).astype(int)
        mu, sd = _standardizer(x[train_idx])
        x_std = (x - mu) / sd
        class_to_int = {c: i for i, c in enumerate(classes)}
        centroids = []
        for c in classes:
            centroids.append(np.mean(x_std[train_idx][y_labels[train_idx] == c], axis=0))
        centroid_arr = np.vstack(centroids)
        dist = np.linalg.norm(x_std[eval_idx, None, :] - centroid_arr[None, :, :], axis=2)
        pred = np.argmin(dist, axis=1)
        true = np.asarray([class_to_int[v] for v in y_labels[eval_idx]], dtype=int)
        acc = float(np.mean(pred == true)) if true.size else float("nan")
        score = -dist[:, 1] if len(classes) == 2 else np.array([], dtype=float)
        auc = _probe_auc_binary(true, score) if len(classes) == 2 else float("nan")
        if target == "placement":
            interp = "placement remains recoverable from this representation" if np.isfinite(acc) and acc >= 0.70 else "placement is weakly recoverable from this representation"
        else:
            interp = "subject identity remains recoverable from this representation" if np.isfinite(acc) and acc >= 0.20 else "subject identity is weakly recoverable from this representation"
        out.append(
            {
                "scenario_id": scenario_id,
                "model_variant": model_variant,
                "representation_kind": representation_kind,
                "probe_target": target,
                "n_classes": len(classes),
                "n_probe_train": int(len(train_idx)),
                "n_probe_eval": int(len(eval_idx)),
                "eval_accuracy": acc,
                "eval_auc": auc,
                "interpretation": interp,
            }
        )
    return out


def _representation_probe(
    scenario_id: str,
    model_variant: str,
    train_rows: Sequence[Dict[str, str]],
    *,
    args: argparse.Namespace,
    raw_cache: Dict[Tuple[str, str], RecordData],
    cache: Dict[Tuple[str, str], RecordData],
    neural_state: TorchTrainState | None,
) -> List[Dict[str, Any]]:
    if neural_state is not None:
        x, placements, subjects = _sample_neural_probe_features(train_rows, neural_state, args=args, cache=raw_cache)
        kind = neural_state.representation_kind
    else:
        x, placements, subjects = _sample_raw_probe_features(train_rows, args=args, cache=cache)
        kind = "record_normalized_temporal_window" if model_variant == "normalized_pooled_proxy" else "raw_temporal_window"
    return _centroid_probe_rows(
        scenario_id,
        model_variant,
        kind,
        x,
        placements,
        subjects,
        seed=int(args.seed),
    )


def _write_readme(
    out_dir: Path,
    args: argparse.Namespace,
    scenario_rows: Sequence[Dict[str, Any]],
    stability_rows: Sequence[Dict[str, Any]],
    probe_rows: Sequence[Dict[str, Any]],
) -> None:
    shared_rows = [r for r in stability_rows if str(r["model_variant"]).startswith("shared_backbone")]
    shared_better = sum(
        1
        for r in shared_rows
        if np.isfinite(float(r["generalization_gap_sec"])) and float(r["generalization_gap_sec"]) <= 0
    )
    lines = [
        "# RQ2 FDA Shared-Backbone Experiment",
        "",
        "This runner supports the formal RQ2 pilot for learned shared representation, including the V2 sequence-backbone feasibility experiment.",
        "",
        "## Method",
        "",
        f"- event target: `{args.event}`",
        "- no target support data is used",
        f"- neural architecture setting: `{args.neural_architecture}`",
        f"- V2 preset: `{args.v2_preset}`",
        "- `placement_specific_raw`: raw temporal-window logistic baseline trained on source placement only",
        "- `pooled_raw`: raw temporal-window logistic baseline trained on both FDA placements",
        "- `pooled_neural`: V1 window-CNN event model trained end-to-end on pooled source records",
        "- `pooled_neural_sequence`: ordinary V2 sequence-TCN backbone baseline trained end-to-end on pooled source records",
        "- `pooled_sequence_frozen_head`: ordinary V2 sequence-TCN backbone trained with event loss, frozen, then evaluated through a simple per-sample event head on `Z[t]`",
        "- `domain_invariant_sequence_frozen_head`: V2 sequence-TCN backbone trained with event loss plus placement domain-confusion, frozen, then evaluated through the same simple per-sample event head on `Z[t]`",
        "- `shared_backbone_supervised`: V1 supervised window backbone is frozen, then a simple event head is fitted on representation `z`",
        "- `shared_backbone_domain_invariant`: V1 domain-confusion window backbone is frozen, then the same simple event head is fitted on `z`",
        "- `shared_backbone_sequence_supervised`: legacy alias for the supervised frozen sequence-backbone ablation",
        "- `shared_backbone_sequence_domain_invariant`: legacy alias for the domain-invariant frozen sequence-backbone proposed method",
        "- `normalized_pooled_proxy`: legacy normalized pooled diagnostic, not the formal shared-backbone evidence",
        "",
        "## Outputs",
        "",
        f"- `{out_dir / 'rq2_model_comparison.csv'}`",
        f"- `{out_dir / 'rq2_generalization_stability.csv'}`",
        f"- `{out_dir / 'rq2_representation_probe.csv'}`",
        f"- `{out_dir / 'record_metrics.csv'}`",
        "",
        "## Quick Reading",
        "",
        f"- scenario metric rows: `{len(scenario_rows)}`",
        f"- stability rows: `{len(stability_rows)}`",
        f"- representation probe rows: `{len(probe_rows)}`",
        f"- shared-backbone rows with non-positive generalization gap: `{shared_better}` / `{len(shared_rows)}`",
        "",
        "A useful shared representation should remain usable after the backbone is frozen. The clean RQ2 comparison is therefore `pooled_neural_sequence` versus `pooled_sequence_frozen_head` for representation reuse, and `pooled_sequence_frozen_head` versus `domain_invariant_sequence_frozen_head` for the effect of placement-confusion training.",
        "",
        "Do not interpret a small timing difference between `pooled_neural_sequence` and `domain_invariant_sequence_frozen_head` as proof that the domain-invariant method is more accurate. The stronger claim is supported only if frozen `Z[t]` preserves timing performance and the probe shows less placement recoverability.",
        "",
        "## Command",
        "",
        "```bash",
        " ".join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
        "```",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_reuse_interpretation(
    out_dir: Path,
    args: argparse.Namespace,
    scenario_rows: Sequence[Dict[str, Any]],
    probe_rows: Sequence[Dict[str, Any]],
) -> None:
    lines = [
        "# RQ2 Representation Reuse Interpretation",
        "",
        "This run separates ordinary neural capacity from frozen shared-representation evidence.",
        "",
        "## How To Read The Variants",
        "",
        "- `pooled_neural_sequence` is the ordinary end-to-end neural sequence baseline. It has a backbone and should be treated as the neural capacity control.",
        "- `pooled_sequence_frozen_head` tests whether a supervised sequence backbone produces reusable `Z[t]` features after freezing.",
        "- `domain_invariant_sequence_frozen_head` tests whether soft placement-confusion can reduce placement recoverability while preserving frozen-representation timing performance.",
        "- Legacy `shared_backbone_sequence_*` names are aliases kept for continuity with older RQ2 runs.",
        "",
        "## Claim Boundary",
        "",
        "- Strong evidence: learned sequence representations outperform raw temporal-window baselines on IC timing and event F1.",
        "- Feasibility evidence: frozen `Z[t]` keeps timing close to the end-to-end neural model.",
        "- Domain-invariance evidence: placement probe accuracy drops without a large timing/F1 collapse.",
        "- Not supported by this table alone: domain-invariant training is clearly more timing-accurate than ordinary pooled neural sequence training.",
        "",
        "## Strict Placement Note",
        "",
        "Scenarios with `strict_` in the name use only the source placement for training and the target placement for testing. Non-strict RQ2 scenarios may include both FDA placements in source-domain training, so they should be read as known-placement source-domain reuse rather than strict unseen-placement transfer.",
        "",
        "## Run Settings",
        "",
        f"- event: `{args.event}`",
        f"- neural architecture: `{args.neural_architecture}`",
        f"- peak threshold: `{args.peak_threshold}`",
        f"- min separation sec: `{args.min_sep_sec}`",
        f"- domain loss weight: `{args.domain_loss_weight}`",
        f"- domain lambda: `{args.domain_lambda}`",
        "",
        "## Output Counts",
        "",
        f"- model comparison rows: `{len(scenario_rows)}`",
        f"- representation probe rows: `{len(probe_rows)}`",
        "",
    ]
    (out_dir / "rq2_reuse_interpretation.md").write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the FDA RQ2 learned shared-backbone experiment.")
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--scenario", action="append", default=[], help="Scenario id to run. Repeatable. Default: all scenarios.")
    p.add_argument("--model-variant", action="append", default=[], choices=MODEL_VARIANTS, help="Model variant to run. Repeatable. Default: all variants.")
    p.add_argument("--event", choices=["ic", "to"], default="ic")
    p.add_argument("--feature-offsets-sec", default="-0.20,-0.10,0.0,0.10,0.20")
    p.add_argument("--label-tol-sec", type=float, default=0.05)
    p.add_argument("--match-tol-sec", type=float, default=0.15)
    p.add_argument("--min-sep-sec", type=float, default=0.30)
    p.add_argument("--sample-threshold", type=float, default=0.5)
    p.add_argument("--peak-threshold", type=float, default=0.5)
    p.add_argument("--neg-per-pos", type=int, default=4)
    p.add_argument("--max-train-samples", type=int, default=40000)
    p.add_argument("--max-records-per-role", type=int, default=0)
    p.add_argument("--max-probe-samples-per-record", type=int, default=120)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=0.08)
    p.add_argument("--l2", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--neural-epochs", type=int, default=12)
    p.add_argument("--neural-lr", type=float, default=1e-3)
    p.add_argument("--neural-weight-decay", type=float, default=1e-4)
    p.add_argument("--neural-batch-size", type=int, default=512)
    p.add_argument("--neural-eval-batch-size", type=int, default=2048)
    p.add_argument("--neural-half-window-sec", type=float, default=0.25)
    p.add_argument("--neural-architecture", choices=["window_cnn", "sequence_tcn"], default="sequence_tcn")
    p.add_argument("--sequence-len-sec", type=float, default=2.0)
    p.add_argument("--sequence-stride-sec", type=float, default=0.5)
    p.add_argument("--domain-target", choices=["placement", "subject", "both"], default="placement")
    p.add_argument("--v2-preset", choices=["none", "lite", "full"], default="none")
    p.add_argument("--hidden-channels", type=int, default=32)
    p.add_argument("--representation-dim", type=int, default=32)
    p.add_argument("--domain-lambda", type=float, default=0.50)
    p.add_argument("--domain-loss-weight", type=float, default=0.20)
    p.add_argument("--max-rep-head-samples", type=int, default=200000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()
    return _apply_v2_preset(args)


def _provided_cli_flags() -> set[str]:
    out: set[str] = set()
    for token in sys.argv[1:]:
        if token.startswith("--"):
            out.add(token.split("=", 1)[0])
    return out


def _apply_v2_preset(args: argparse.Namespace) -> argparse.Namespace:
    if str(args.v2_preset) == "none":
        return args
    provided = _provided_cli_flags()

    def maybe_set(flag: str, name: str, value: Any) -> None:
        if flag not in provided:
            setattr(args, name, value)

    if str(args.v2_preset) == "lite":
        maybe_set("--device", "device", "mps")
        maybe_set("--max-train-samples", "max_train_samples", 8000)
        maybe_set("--neural-epochs", "neural_epochs", 6)
        maybe_set("--hidden-channels", "hidden_channels", 32)
        maybe_set("--representation-dim", "representation_dim", 32)
        maybe_set("--domain-loss-weight", "domain_loss_weight", 0.5)
        maybe_set("--domain-lambda", "domain_lambda", 1.0)
    elif str(args.v2_preset) == "full":
        maybe_set("--device", "device", "mps")
        maybe_set("--max-train-samples", "max_train_samples", 40000)
        maybe_set("--neural-epochs", "neural_epochs", 12)
        maybe_set("--hidden-channels", "hidden_channels", 32)
        maybe_set("--representation-dim", "representation_dim", 32)
        maybe_set("--domain-loss-weight", "domain_loss_weight", 0.5)
        maybe_set("--domain-lambda", "domain_lambda", 1.0)
    return args


def main() -> None:
    args = _parse_args()
    manifest = Path(str(args.manifest)).expanduser().resolve()
    out_dir = Path(str(args.output_dir)).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_csv_dicts(manifest)
    wanted_scenarios = {str(s) for s in (args.scenario or []) if str(s).strip()}
    if wanted_scenarios:
        rows = [r for r in rows if r["scenario_id"] in wanted_scenarios]
    wanted_variants = {str(s) for s in (args.model_variant or []) if str(s).strip()}
    selected_variants = sorted(wanted_variants) if wanted_variants else MODEL_VARIANTS
    if NEURAL_VARIANTS & set(selected_variants):
        _require_torch()
    if wanted_variants:
        manifest_variants = set(wanted_variants)
        if SEQUENCE_VARIANTS & wanted_variants:
            manifest_variants.add("pooled_neural")
        rows = [r for r in rows if r["role"] == "test" or r.get("model_variant", "") in manifest_variants]
    rows = _limit_rows_by_role(rows, int(args.max_records_per_role))
    if not rows:
        raise ValueError("No manifest rows selected")

    by_scenario: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_scenario[row["scenario_id"]].append(row)

    rng = np.random.default_rng(int(args.seed))
    raw_cache: Dict[Tuple[str, str], RecordData] = {}
    record_rows: List[Dict[str, Any]] = []
    probe_rows: List[Dict[str, Any]] = []

    for scenario_id in sorted(by_scenario):
        scenario_rows = by_scenario[scenario_id]
        test_rows = [row for row in scenario_rows if row["role"] == "test"]
        if not test_rows:
            raise ValueError(f"{scenario_id} has no test rows")
        train_by_variant: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for row in scenario_rows:
            if row["role"] == "train":
                train_by_variant[row["model_variant"]].append(row)
        if train_by_variant.get("pooled_neural"):
            for sequence_variant in SEQUENCE_VARIANTS:
                if not train_by_variant.get(sequence_variant):
                    train_by_variant[sequence_variant] = list(train_by_variant["pooled_neural"])

        for model_variant in MODEL_VARIANTS:
            if model_variant not in selected_variants:
                continue
            train_rows = train_by_variant.get(model_variant, [])
            if not train_rows:
                raise ValueError(f"{scenario_id}/{model_variant} has no train rows")
            print(f"[{_now_tag()}] {scenario_id}/{model_variant}: train={len(train_rows)} test={len(test_rows)}")

            neural_state: TorchTrainState | None = None
            if model_variant in {"placement_specific_raw", "pooled_raw"}:
                model = _train_source_model(train_rows, args, rng, raw_cache)
                record_rows.extend(
                    _evaluate_rows(test_rows, model, model_variant=model_variant, eval_role="test", args=args, cache=raw_cache)
                )
                probe_cache = raw_cache
            elif model_variant == "normalized_pooled_proxy":
                variant_rows = [*train_rows, *test_rows]
                proxy_cache = _record_normalized_cache(variant_rows, event=str(args.event), raw_cache=raw_cache)
                model = _train_source_model(train_rows, args, rng, proxy_cache)
                record_rows.extend(
                    _evaluate_rows(test_rows, model, model_variant=model_variant, eval_role="test", args=args, cache=proxy_cache)
                )
                probe_cache = proxy_cache
            elif model_variant in NEURAL_VARIANTS:
                neural_state = _train_neural_model(train_rows, model_variant=model_variant, args=args, rng=rng, cache=raw_cache)
                record_rows.extend(
                    _evaluate_neural_rows(test_rows, neural_state, model_variant=model_variant, eval_role="test", args=args, cache=raw_cache)
                )
                probe_cache = raw_cache
            else:
                raise ValueError(f"Unsupported model variant: {model_variant}")

            probe_rows.extend(
                _representation_probe(
                    scenario_id,
                    model_variant,
                    train_rows,
                    args=args,
                    raw_cache=raw_cache,
                    cache=probe_cache,
                    neural_state=neural_state,
                )
            )

    scenario_metric_rows = _aggregate_scenario_metrics(record_rows)
    stability_rows = _build_stability_rows(scenario_metric_rows)

    _write_csv(out_dir / "record_metrics.csv", RECORD_METRIC_FIELDS, record_rows)
    _write_csv(out_dir / "rq2_model_comparison.csv", SCENARIO_METRIC_FIELDS, scenario_metric_rows)
    _write_csv(out_dir / "rq2_generalization_stability.csv", RQ2_STABILITY_FIELDS, stability_rows)
    _write_csv(out_dir / "rq2_representation_probe.csv", RQ2_PROBE_FIELDS, probe_rows)
    _write_readme(out_dir, args, scenario_metric_rows, stability_rows, probe_rows)
    _write_reuse_interpretation(out_dir, args, scenario_metric_rows, probe_rows)

    run_summary = {
        "manifest": str(manifest),
        "output_dir": str(out_dir),
        "event": str(args.event),
        "neural_architecture": str(args.neural_architecture),
        "v2_preset": str(args.v2_preset),
        "device": str(args.device),
        "sequence_len_sec": float(args.sequence_len_sec),
        "sequence_stride_sec": float(args.sequence_stride_sec),
        "domain_target": str(args.domain_target),
        "selected_scenarios": sorted(by_scenario.keys()),
        "selected_model_variants": selected_variants,
        "n_manifest_rows_selected": int(len(rows)),
        "n_record_metric_rows": int(len(record_rows)),
        "n_model_comparison_rows": int(len(scenario_metric_rows)),
        "n_generalization_stability_rows": int(len(stability_rows)),
        "n_representation_probe_rows": int(len(probe_rows)),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
