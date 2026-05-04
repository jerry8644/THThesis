#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import fnmatch
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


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
    RecordData,
    _load_record,
    _precision_recall_f1,
    _read_csv_dicts,
    _safe_mean,
    _temporal_stats,
    _write_csv,
)


DEFAULT_MANIFEST = REPO_ROOT / "results" / "fda_splits" / "rq3_split_sensitivity" / "seed_20260501" / "split_manifest.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "fda_experiments" / "phasebin_k_sweep"

SUMMARY_FIELDS = [
    "phase_bins",
    "seed",
    "scenario_id",
    "model_variant",
    "support_k",
    "n_train_records",
    "n_support_records",
    "n_query_records",
    "n_ref_events",
    "n_pred_events",
    "event_count_abs_error",
    "event_tp",
    "event_fp",
    "event_fn",
    "event_precision",
    "event_recall",
    "event_f1",
    "timing_mae_sec",
    "timing_rmse_sec",
    "signed_bias_sec",
    "source_only_timing_mae_sec",
    "adaptation_gain_sec",
    "interpretation",
]

RECORD_FIELDS = [
    "phase_bins",
    "seed",
    "scenario_id",
    "model_variant",
    "eval_role",
    "record_id",
    "subject_id",
    "session_id",
    "phone",
    "placement",
    "support_k",
    "n_samples",
    "n_valid_phase_samples",
    "n_ref_events",
    "n_pred_events",
    "event_count_abs_error",
    "event_tp",
    "event_fp",
    "event_fn",
    "event_precision",
    "event_recall",
    "event_f1",
    "timing_mae_sec",
    "timing_rmse_sec",
    "signed_bias_sec",
]

K_SELECTION_FIELDS = [
    "phase_bins",
    "model_variant",
    "n_scenarios",
    "timing_mae_mean_sec",
    "timing_mae_std_sec",
    "event_f1_mean",
    "event_f1_std",
    "event_count_abs_error_mean",
    "adaptation_gain_mean_sec",
    "selection_status",
]


@dataclass(frozen=True)
class PhaseBinState:
    model: Any
    device: Any
    base_mu: np.ndarray
    base_sd: np.ndarray
    phase_bins: int
    seq_len_samples: int
    seq_stride_samples: int


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _require_torch() -> Tuple[Any, Any, Any]:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        return torch, nn, F
    except Exception as exc:
        raise RuntimeError("PyTorch is required for the phase-bin K sweep.") from exc


def _device_arg(device: str) -> str:
    if device != "auto":
        return device
    torch, _nn, _F = _require_torch()
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _standardizer_from_rows(
    rows: Sequence[Dict[str, str]],
    event: str,
    cache: Dict[Tuple[str, str], RecordData],
) -> Tuple[np.ndarray, np.ndarray]:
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
        raise ValueError("No samples available for standardization")
    mu = s / float(n)
    var = np.maximum((ss / float(n)) - mu * mu, 1e-8)
    sd = np.sqrt(var)
    sd[sd == 0] = 1.0
    return mu.astype(float), sd.astype(float)


def _sequence_shape_samples(
    rows: Sequence[Dict[str, str]],
    event: str,
    cache: Dict[Tuple[str, str], RecordData],
    sequence_len_sec: float,
    sequence_stride_sec: float,
) -> Tuple[int, int]:
    fs_vals = [_load_record(row, event, cache).sampling_rate_hz for row in rows[: min(10, len(rows))]]
    fs = float(np.median(fs_vals)) if fs_vals else 100.0
    seq_len = max(16, int(round(float(sequence_len_sec) * fs)))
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


def _phase_bin_labels(
    rec: RecordData,
    phase_bins: int,
    *,
    min_interval_sec: float,
    max_interval_sec: float,
) -> np.ndarray:
    labels = np.full((len(rec.t),), -100, dtype=np.int64)
    events = np.asarray(rec.event_indices, dtype=int)
    events = events[(events >= 0) & (events < len(rec.t))]
    if events.size < 2:
        return labels
    for left, right in zip(events[:-1], events[1:]):
        if int(right) <= int(left):
            continue
        dt = float(rec.t[int(right)] - rec.t[int(left)])
        if not (float(min_interval_sec) <= dt <= float(max_interval_sec)):
            continue
        idx = np.arange(int(left), int(right), dtype=int)
        if idx.size == 0:
            continue
        phi = (rec.t[idx] - rec.t[int(left)]) / max(dt, 1e-9)
        bins = np.floor(float(phase_bins) * phi).astype(int)
        labels[idx] = np.clip(bins, 0, int(phase_bins) - 1)
    return labels


def _extract_segments(
    rec: RecordData,
    labels: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    mu: np.ndarray,
    sd: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    x = (rec.base_features.astype(float) - mu) / sd
    y = labels.astype(np.int64)
    if len(x) < seq_len:
        pad = int(seq_len - len(x))
        x = np.pad(x, ((0, pad), (0, 0)), mode="edge")
        y = np.pad(y, (0, pad), mode="constant", constant_values=-100)
    x_parts = []
    y_parts = []
    for start in starts.astype(int):
        end = int(start) + int(seq_len)
        x_parts.append(x[int(start) : end])
        y_parts.append(y[int(start) : end])
    x_arr = np.stack(x_parts, axis=0).astype(np.float32)
    y_arr = np.stack(y_parts, axis=0).astype(np.int64)
    return np.transpose(x_arr, (0, 2, 1)), y_arr


def _training_arrays(
    rows: Sequence[Dict[str, str]],
    *,
    event: str,
    phase_bins: int,
    args: argparse.Namespace,
    rng: np.random.Generator,
    cache: Dict[Tuple[str, str], RecordData],
    base_mu: np.ndarray,
    base_sd: np.ndarray,
    seq_len: int,
    seq_stride: int,
) -> Tuple[np.ndarray, np.ndarray]:
    x_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    for row in rows:
        rec = _load_record(row, event, cache)
        labels = _phase_bin_labels(
            rec,
            phase_bins,
            min_interval_sec=float(args.min_interval_sec),
            max_interval_sec=float(args.max_interval_sec),
        )
        starts = _segment_starts(len(rec.t), seq_len, seq_stride)
        x_seg, y_seg = _extract_segments(rec, labels, starts, seq_len, base_mu, base_sd)
        valid = np.any(y_seg >= 0, axis=1)
        if not np.any(valid):
            continue
        x_parts.append(x_seg[valid])
        y_parts.append(y_seg[valid])
    if not x_parts:
        raise ValueError("No trainable phase-bin segments were built")
    x = np.concatenate(x_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    max_segments = int(args.max_train_segments)
    if max_segments > 0 and len(y) > max_segments:
        keep = rng.choice(np.arange(len(y)), size=max_segments, replace=False)
        x = x[keep]
        y = y[keep]
    return x.astype(np.float32), y.astype(np.int64)


def _make_model(n_channels: int, phase_bins: int, args: argparse.Namespace) -> Any:
    _torch, nn, _F = _require_torch()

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

    class PhaseBinTCN(nn.Module):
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
            self.phase_head = nn.Conv1d(z_dim, int(phase_bins), kernel_size=1)

        def encode(self, x: Any) -> Any:
            return self.proj(self.blocks(self.stem(x)))

        def forward(self, x: Any) -> Any:
            return self.phase_head(self.encode(x))

    return PhaseBinTCN()


def _train_source_state(
    rows: Sequence[Dict[str, str]],
    *,
    phase_bins: int,
    args: argparse.Namespace,
    rng: np.random.Generator,
    cache: Dict[Tuple[str, str], RecordData],
) -> PhaseBinState:
    torch, _nn, F = _require_torch()
    torch.manual_seed(int(args.seed))
    device = torch.device(_device_arg(str(args.device)))
    base_mu, base_sd = _standardizer_from_rows(rows, str(args.event), cache)
    seq_len, seq_stride = _sequence_shape_samples(
        rows,
        str(args.event),
        cache,
        sequence_len_sec=float(args.sequence_len_sec),
        sequence_stride_sec=float(args.sequence_stride_sec),
    )
    x, y = _training_arrays(
        rows,
        event=str(args.event),
        phase_bins=int(phase_bins),
        args=args,
        rng=rng,
        cache=cache,
        base_mu=base_mu,
        base_sd=base_sd,
        seq_len=seq_len,
        seq_stride=seq_stride,
    )
    model = _make_model(x.shape[1], int(phase_bins), args).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    xt = torch.from_numpy(x).to(device)
    yt = torch.from_numpy(y).to(device)
    idx = np.arange(len(y))
    model.train()
    for _epoch in range(int(args.epochs)):
        rng.shuffle(idx)
        for start in range(0, len(idx), int(args.batch_size)):
            j_np = idx[start : start + int(args.batch_size)]
            j = torch.as_tensor(j_np, dtype=torch.long, device=device)
            logits = model(xt[j])
            loss = F.cross_entropy(logits, yt[j], ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return PhaseBinState(
        model=model,
        device=device,
        base_mu=base_mu,
        base_sd=base_sd,
        phase_bins=int(phase_bins),
        seq_len_samples=int(seq_len),
        seq_stride_samples=int(seq_stride),
    )


def _adapt_head_only(
    state: PhaseBinState,
    rows: Sequence[Dict[str, str]],
    *,
    args: argparse.Namespace,
    rng: np.random.Generator,
    cache: Dict[Tuple[str, str], RecordData],
) -> PhaseBinState:
    torch, _nn, F = _require_torch()
    adapted = copy.deepcopy(state)
    adapted.model.to(adapted.device)
    for param in adapted.model.parameters():
        param.requires_grad = False
    for param in adapted.model.phase_head.parameters():
        param.requires_grad = True
    x, y = _training_arrays(
        rows,
        event=str(args.event),
        phase_bins=int(adapted.phase_bins),
        args=args,
        rng=rng,
        cache=cache,
        base_mu=adapted.base_mu,
        base_sd=adapted.base_sd,
        seq_len=int(adapted.seq_len_samples),
        seq_stride=int(adapted.seq_stride_samples),
    )
    xt = torch.from_numpy(x).to(adapted.device)
    yt = torch.from_numpy(y).to(adapted.device)
    opt = torch.optim.Adam(adapted.model.phase_head.parameters(), lr=float(args.adapt_lr), weight_decay=float(args.weight_decay))
    idx = np.arange(len(y))
    adapted.model.train()
    for _epoch in range(int(args.adapt_epochs)):
        rng.shuffle(idx)
        for start in range(0, len(idx), int(args.batch_size)):
            j_np = idx[start : start + int(args.batch_size)]
            j = torch.as_tensor(j_np, dtype=torch.long, device=adapted.device)
            logits = adapted.model(xt[j])
            loss = F.cross_entropy(logits, yt[j], ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            opt.step()
    for param in adapted.model.parameters():
        param.requires_grad = True
    return adapted


def _predict_logits(row: Dict[str, str], state: PhaseBinState, args: argparse.Namespace, cache: Dict[Tuple[str, str], RecordData]) -> Tuple[RecordData, np.ndarray, np.ndarray]:
    torch, _nn, _F = _require_torch()
    rec = _load_record(row, str(args.event), cache)
    labels = _phase_bin_labels(
        rec,
        int(state.phase_bins),
        min_interval_sec=float(args.min_interval_sec),
        max_interval_sec=float(args.max_interval_sec),
    )
    x = (rec.base_features.astype(float) - state.base_mu) / state.base_sd
    xt = torch.from_numpy(np.transpose(x[None, :, :].astype(np.float32), (0, 2, 1))).to(state.device)
    state.model.eval()
    with torch.no_grad():
        logits = state.model(xt)[0].detach().cpu().numpy().T.astype(float)
    return rec, labels, logits


def _log_softmax_np(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=1, keepdims=True)
    return z - np.log(np.sum(np.exp(z), axis=1, keepdims=True) + 1e-12)


def _decode_cyclic_viterbi(logits: np.ndarray) -> np.ndarray:
    scores = _log_softmax_np(np.asarray(logits, dtype=float))
    n, k = scores.shape
    if n == 0 or k <= 0:
        return np.array([], dtype=int)
    neg = -1e18
    dp = np.full((n, k), neg, dtype=float)
    back = np.zeros((n, k), dtype=np.int64)
    dp[0] = scores[0]
    for t in range(1, n):
        for state in range(k):
            prevs = [state]
            if state > 0:
                prevs.append(state - 1)
            elif k > 1:
                prevs.append(k - 1)
            prevs_arr = np.asarray(prevs, dtype=int)
            best_prev = int(prevs_arr[np.argmax(dp[t - 1, prevs_arr])])
            dp[t, state] = dp[t - 1, best_prev] + scores[t, state]
            back[t, state] = best_prev
    path = np.zeros((n,), dtype=np.int64)
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def _events_from_path(path: np.ndarray, t: np.ndarray, phase_bins: int) -> np.ndarray:
    if len(path) < 2:
        return np.array([], dtype=float)
    prev = path[:-1]
    cur = path[1:]
    idx = np.where((prev == int(phase_bins) - 1) & (cur == 0))[0] + 1
    return np.asarray(t[idx], dtype=float)


def _rmse(vals: np.ndarray) -> float:
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    return float(np.sqrt(np.mean(vals * vals))) if vals.size else float("nan")


def _match_events_signed(pred_times: np.ndarray, ref_times: np.ndarray, max_match_sec: float) -> Tuple[np.ndarray, int, int]:
    pred = np.sort(np.asarray(pred_times, dtype=float))
    ref = np.sort(np.asarray(ref_times, dtype=float))
    if pred.size == 0 and ref.size == 0:
        return np.array([], dtype=float), 0, 0
    if pred.size == 0:
        return np.array([], dtype=float), 0, int(ref.size)
    if ref.size == 0:
        return np.array([], dtype=float), int(pred.size), 0
    cost = np.abs(pred[:, None] - ref[None, :])
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore

        row_idx, col_idx = linear_sum_assignment(cost)
    except Exception:
        row_idx, col_idx = _greedy_match(cost)
    errors: List[float] = []
    matched_pred: set[int] = set()
    matched_ref: set[int] = set()
    for ri, ci in zip(row_idx, col_idx):
        if float(cost[ri, ci]) <= float(max_match_sec):
            errors.append(float(pred[int(ri)] - ref[int(ci)]))
            matched_pred.add(int(ri))
            matched_ref.add(int(ci))
    return np.asarray(errors, dtype=float), int(pred.size - len(matched_pred)), int(ref.size - len(matched_ref))


def _greedy_match(cost: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    rows: List[int] = []
    cols: List[int] = []
    used_r: set[int] = set()
    used_c: set[int] = set()
    for flat_idx in np.argsort(cost.ravel()):
        r, c = divmod(int(flat_idx), cost.shape[1])
        if r in used_r or c in used_c:
            continue
        rows.append(r)
        cols.append(c)
        used_r.add(r)
        used_c.add(c)
        if len(rows) >= min(cost.shape):
            break
    return np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)


def _eval_record(
    row: Dict[str, str],
    state: PhaseBinState,
    *,
    model_variant: str,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> Dict[str, Any]:
    rec, labels, logits = _predict_logits(row, state, args, cache)
    path = _decode_cyclic_viterbi(logits)
    pred_times = _events_from_path(path, rec.t, int(state.phase_bins))
    signed_errors, fp, fn = _match_events_signed(pred_times, rec.event_times, float(args.match_tol_sec))
    tp = int(signed_errors.size)
    precision, recall, event_f1 = _precision_recall_f1(tp, fp, fn)
    return {
        "phase_bins": int(state.phase_bins),
        "seed": int(args.seed),
        "scenario_id": row["scenario_id"],
        "model_variant": model_variant,
        "eval_role": "query_validation",
        "record_id": row["record_id"],
        "subject_id": row["subject_id"],
        "session_id": row["session_id"],
        "phone": row["phone"],
        "placement": row["placement"],
        "support_k": row.get("support_k", ""),
        "n_samples": int(len(rec.t)),
        "n_valid_phase_samples": int(np.sum(labels >= 0)),
        "n_ref_events": int(len(rec.event_times)),
        "n_pred_events": int(len(pred_times)),
        "event_count_abs_error": abs(int(len(pred_times)) - int(len(rec.event_times))),
        "event_tp": tp,
        "event_fp": int(fp),
        "event_fn": int(fn),
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": event_f1,
        "timing_mae_sec": float(np.mean(np.abs(signed_errors))) if signed_errors.size else float("nan"),
        "timing_rmse_sec": _rmse(signed_errors),
        "signed_bias_sec": float(np.mean(signed_errors)) if signed_errors.size else float("nan"),
    }


def _summary_for_records(
    records: Sequence[Dict[str, Any]],
    *,
    phase_bins: int,
    seed: int,
    scenario_id: str,
    model_variant: str,
    support_k: str,
    n_train_records: int,
    n_support_records: int,
    n_query_records: int,
    source_only_mae: float = float("nan"),
) -> Dict[str, Any]:
    tp = int(sum(int(r["event_tp"]) for r in records))
    fp = int(sum(int(r["event_fp"]) for r in records))
    fn = int(sum(int(r["event_fn"]) for r in records))
    precision, recall, event_f1 = _precision_recall_f1(tp, fp, fn)
    mae = _safe_mean(float(r["timing_mae_sec"]) for r in records)
    gain = source_only_mae - mae if np.isfinite(source_only_mae) and np.isfinite(mae) else float("nan")
    if np.isfinite(gain):
        interp = "adaptation improves timing MAE" if gain > 0 else "adaptation does not improve timing MAE"
    else:
        interp = "source-only reference unavailable"
    return {
        "phase_bins": int(phase_bins),
        "seed": int(seed),
        "scenario_id": scenario_id,
        "model_variant": model_variant,
        "support_k": support_k,
        "n_train_records": int(n_train_records),
        "n_support_records": int(n_support_records),
        "n_query_records": int(n_query_records),
        "n_ref_events": int(sum(int(r["n_ref_events"]) for r in records)),
        "n_pred_events": int(sum(int(r["n_pred_events"]) for r in records)),
        "event_count_abs_error": float(_safe_mean(float(r["event_count_abs_error"]) for r in records)),
        "event_tp": tp,
        "event_fp": fp,
        "event_fn": fn,
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": event_f1,
        "timing_mae_sec": mae,
        "timing_rmse_sec": _safe_mean(float(r["timing_rmse_sec"]) for r in records),
        "signed_bias_sec": _safe_mean(float(r["signed_bias_sec"]) for r in records),
        "source_only_timing_mae_sec": source_only_mae,
        "adaptation_gain_sec": gain,
        "interpretation": interp,
    }


def _selection_rows(summary_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[int, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in summary_rows:
        grouped[(int(row["phase_bins"]), str(row["model_variant"]))].append(row)
    out: List[Dict[str, Any]] = []
    by_variant: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for (k, variant), rows in sorted(grouped.items()):
        item = {
            "phase_bins": k,
            "model_variant": variant,
            "n_scenarios": len(rows),
            "timing_mae_mean_sec": _safe_mean(float(r["timing_mae_sec"]) for r in rows),
            "timing_mae_std_sec": float(np.nanstd([float(r["timing_mae_sec"]) for r in rows])),
            "event_f1_mean": _safe_mean(float(r["event_f1"]) for r in rows),
            "event_f1_std": float(np.nanstd([float(r["event_f1"]) for r in rows])),
            "event_count_abs_error_mean": _safe_mean(float(r["event_count_abs_error"]) for r in rows),
            "adaptation_gain_mean_sec": _safe_mean(float(r["adaptation_gain_sec"]) for r in rows),
            "selection_status": "",
        }
        by_variant[variant].append(item)
        out.append(item)
    for variant, rows in by_variant.items():
        finite_count = [
            float(r["event_count_abs_error_mean"])
            for r in rows
            if np.isfinite(float(r["event_count_abs_error_mean"]))
        ]
        best_count = min(finite_count) if finite_count else float("nan")
        eligible = [
            r
            for r in rows
            if np.isfinite(float(r["timing_mae_mean_sec"]))
            and np.isfinite(float(r["event_f1_mean"]))
            and float(r["event_f1_mean"]) >= 0.50
            and (
                not np.isfinite(best_count)
                or float(r["event_count_abs_error_mean"]) <= best_count + 5.0
            )
        ]
        if not eligible:
            continue
        best_mae = min(float(r["timing_mae_mean_sec"]) for r in eligible)
        close = [r for r in eligible if float(r["timing_mae_mean_sec"]) <= best_mae + 0.005]
        chosen = sorted(close, key=lambda r: (int(r["phase_bins"]), -float(r["event_f1_mean"])))[0]
        for r in rows:
            if int(r["phase_bins"]) == int(chosen["phase_bins"]):
                r["selection_status"] = "recommended_by_stability_rule"
    return out


def _limit_rows_by_role(rows: Sequence[Dict[str, str]], max_records_per_role: int) -> List[Dict[str, str]]:
    if max_records_per_role <= 0:
        return list(rows)
    grouped: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["scenario_id"], row["role"])].append(row)
    out: List[Dict[str, str]] = []
    for key in sorted(grouped):
        out.extend(grouped[key][: int(max_records_per_role)])
    return out


def _write_readme(out_dir: Path, args: argparse.Namespace, selection_rows: Sequence[Dict[str, Any]]) -> None:
    recommended = [r for r in selection_rows if str(r.get("selection_status", ""))]
    lines = [
        "# FDA Phase-Bin K Sweep",
        "",
        "This is a protocol-selection run for F0. It changes only the phase-bin count `K` and keeps the split, model family, decoder family, and metrics fixed.",
        "",
        "## Guardrail",
        "",
        "- This run uses validation query rows from the existing FDA split manifest.",
        "- It is not a final thesis test result.",
        "- The final query/test set should not be used to tune `K` after this protocol lock.",
        "- Automatic recommendation first filters out low event-F1 or unstable event-count settings, then chooses the lowest stable timing MAE; close ties prefer smaller `K`.",
        "",
        "## Inputs",
        "",
        f"- manifest: `{args.manifest}`",
        f"- scenario filter: `{args.scenario_filter}`",
        f"- K candidates: `{','.join(str(k) for k in args.phase_bins)}`",
        f"- event: `{args.event}`",
        f"- device: `{_device_arg(str(args.device))}`",
        "",
        "## Recommendation Rows",
        "",
    ]
    if recommended:
        lines.append("| model variant | recommended K | timing MAE | event F1 | count error |")
        lines.append("|---|---:|---:|---:|---:|")
        for row in recommended:
            lines.append(
                "| "
                + str(row["model_variant"])
                + f" | {int(row['phase_bins'])}"
                + f" | {float(row['timing_mae_mean_sec']):.4f}"
                + f" | {float(row['event_f1_mean']):.4f}"
                + f" | {float(row['event_count_abs_error_mean']):.2f}"
                + " |"
            )
    else:
        lines.append("No K met the eligibility rule in this run.")
    lines.append("")
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an FDA phase-bin K sweep for F0 protocol selection.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--scenario-filter", default="*_k8", help="fnmatch pattern for scenario_id. Default uses max support tier.")
    parser.add_argument("--phase-bins", type=int, nargs="+", default=[4, 6, 8, 12, 16])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--event", choices=["ic", "to"], default="ic")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--sequence-len-sec", type=float, default=4.0)
    parser.add_argument("--sequence-stride-sec", type=float, default=2.0)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--representation-dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--adapt-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--adapt-lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-train-segments", type=int, default=800)
    parser.add_argument("--max-records-per-role", type=int, default=0)
    parser.add_argument("--match-tol-sec", type=float, default=0.15)
    parser.add_argument("--min-interval-sec", type=float, default=0.25)
    parser.add_argument("--max-interval-sec", type=float, default=1.50)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    out_root = Path(str(args.output_dir)).expanduser().resolve()
    out_dir = out_root / _now_tag()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_csv_dicts(Path(str(args.manifest)).expanduser().resolve())
    rows = [r for r in rows if fnmatch.fnmatch(str(r["scenario_id"]), str(args.scenario_filter))]
    rows = _limit_rows_by_role(rows, int(args.max_records_per_role))
    if not rows:
        raise ValueError("No manifest rows matched the scenario filter")

    by_scenario: Dict[str, Dict[str, List[Dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_scenario[row["scenario_id"]][row["role"]].append(row)

    cache: Dict[Tuple[str, str], RecordData] = {}
    summary_rows: List[Dict[str, Any]] = []
    record_rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(int(args.seed))

    for phase_bins in [int(k) for k in args.phase_bins]:
        for scenario_id, role_rows in sorted(by_scenario.items()):
            train_rows = role_rows.get("train", [])
            support_rows = role_rows.get("support", [])
            query_rows = role_rows.get("query", [])
            if not train_rows or not support_rows or not query_rows:
                continue
            state = _train_source_state(train_rows, phase_bins=phase_bins, args=args, rng=rng, cache=cache)
            source_records = [
                _eval_record(row, state, model_variant="source_only_phasebin", args=args, cache=cache)
                for row in query_rows
            ]
            source_summary = _summary_for_records(
                source_records,
                phase_bins=phase_bins,
                seed=int(args.seed),
                scenario_id=scenario_id,
                model_variant="source_only_phasebin",
                support_k=str(query_rows[0].get("support_k", "")),
                n_train_records=len(train_rows),
                n_support_records=len(support_rows),
                n_query_records=len(query_rows),
            )
            adapted_state = _adapt_head_only(state, support_rows, args=args, rng=rng, cache=cache)
            adapted_records = [
                _eval_record(row, adapted_state, model_variant="frozen_head_adapt_phasebin", args=args, cache=cache)
                for row in query_rows
            ]
            adapted_summary = _summary_for_records(
                adapted_records,
                phase_bins=phase_bins,
                seed=int(args.seed),
                scenario_id=scenario_id,
                model_variant="frozen_head_adapt_phasebin",
                support_k=str(query_rows[0].get("support_k", "")),
                n_train_records=len(train_rows),
                n_support_records=len(support_rows),
                n_query_records=len(query_rows),
                source_only_mae=float(source_summary["timing_mae_sec"]),
            )
            record_rows.extend(source_records)
            record_rows.extend(adapted_records)
            summary_rows.append(source_summary)
            summary_rows.append(adapted_summary)

    selection = _selection_rows(summary_rows)
    _write_csv(out_dir / "record_metrics.csv", RECORD_FIELDS, record_rows)
    _write_csv(out_dir / "scenario_metrics.csv", SUMMARY_FIELDS, summary_rows)
    _write_csv(out_dir / "k_selection_summary.csv", K_SELECTION_FIELDS, selection)
    _write_readme(out_dir, args, selection)
    (out_dir / "run_config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(out_dir))


if __name__ == "__main__":
    main()
