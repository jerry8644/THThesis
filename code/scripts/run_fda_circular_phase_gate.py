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
    _write_csv,
)


DEFAULT_MANIFEST = REPO_ROOT / "results" / "fda_splits" / "rq3_split_sensitivity" / "seed_20260501" / "split_manifest.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "fda_experiments" / "circular_phase_gate"

SUMMARY_FIELDS = [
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
    "phase_mae_cycles",
    "phase_rmse_cycles",
    "source_only_timing_mae_sec",
    "adaptation_gain_sec",
    "interpretation",
]

RECORD_FIELDS = [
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
    "phase_mae_cycles",
    "phase_rmse_cycles",
]

SPLIT_CHECK_FIELDS = [
    "scenario_id",
    "train_sessions",
    "support_sessions",
    "query_sessions",
    "train_support_overlap",
    "train_query_overlap",
    "support_query_overlap",
    "status",
]


@dataclass(frozen=True)
class CircularPhaseState:
    model: Any
    device: Any
    base_mu: np.ndarray
    base_sd: np.ndarray
    seq_len_samples: int
    seq_stride_samples: int


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _require_torch() -> Tuple[Any, Any]:
    try:
        import torch
        import torch.nn as nn

        return torch, nn
    except Exception as exc:
        raise RuntimeError("PyTorch is required for the circular phase gate runner.") from exc


def _device_arg(device: str) -> str:
    if device != "auto":
        return device
    torch, _nn = _require_torch()
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _rmse(vals: Iterable[float]) -> float:
    arr = np.asarray([float(v) for v in vals if np.isfinite(float(v))], dtype=float)
    return float(np.sqrt(np.mean(arr * arr))) if arr.size else float("nan")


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


def _phase_targets(
    rec: RecordData,
    *,
    min_interval_sec: float,
    max_interval_sec: float,
) -> Tuple[np.ndarray, np.ndarray]:
    phi = np.full((len(rec.t),), np.nan, dtype=float)
    events = np.asarray(rec.event_indices, dtype=int)
    events = events[(events >= 0) & (events < len(rec.t))]
    if events.size < 2:
        return np.zeros((len(rec.t), 2), dtype=float), np.zeros((len(rec.t),), dtype=bool)

    for left, right in zip(events[:-1], events[1:]):
        left = int(left)
        right = int(right)
        if right <= left:
            continue
        dt = float(rec.t[right] - rec.t[left])
        if not (float(min_interval_sec) <= dt <= float(max_interval_sec)):
            continue
        idx = np.arange(left, right, dtype=int)
        if idx.size == 0:
            continue
        phi[idx] = (rec.t[idx] - rec.t[left]) / max(dt, 1e-9)

    mask = np.isfinite(phi)
    target = np.zeros((len(rec.t), 2), dtype=float)
    angle = 2.0 * np.pi * np.where(mask, phi, 0.0)
    target[:, 0] = np.sin(angle)
    target[:, 1] = np.cos(angle)
    return target.astype(float), mask.astype(bool)


def _extract_segments(
    rec: RecordData,
    target: np.ndarray,
    mask: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    mu: np.ndarray,
    sd: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = (rec.base_features.astype(float) - mu) / sd
    y = target.astype(float)
    m = mask.astype(bool)
    if len(x) < seq_len:
        pad = int(seq_len - len(x))
        x = np.pad(x, ((0, pad), (0, 0)), mode="edge")
        y = np.pad(y, ((0, pad), (0, 0)), mode="constant", constant_values=0.0)
        m = np.pad(m, (0, pad), mode="constant", constant_values=False)
    x_parts = []
    y_parts = []
    m_parts = []
    for start in starts.astype(int):
        end = int(start) + int(seq_len)
        x_parts.append(x[int(start) : end])
        y_parts.append(y[int(start) : end])
        m_parts.append(m[int(start) : end])
    x_arr = np.stack(x_parts, axis=0).astype(np.float32)
    y_arr = np.stack(y_parts, axis=0).astype(np.float32)
    m_arr = np.stack(m_parts, axis=0).astype(bool)
    return np.transpose(x_arr, (0, 2, 1)), np.transpose(y_arr, (0, 2, 1)), m_arr


def _training_arrays(
    rows: Sequence[Dict[str, str]],
    *,
    event: str,
    args: argparse.Namespace,
    rng: np.random.Generator,
    cache: Dict[Tuple[str, str], RecordData],
    base_mu: np.ndarray,
    base_sd: np.ndarray,
    seq_len: int,
    seq_stride: int,
    max_segments: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    m_parts: List[np.ndarray] = []
    for row in rows:
        rec = _load_record(row, event, cache)
        target, mask = _phase_targets(
            rec,
            min_interval_sec=float(args.min_interval_sec),
            max_interval_sec=float(args.max_interval_sec),
        )
        starts = _segment_starts(len(rec.t), seq_len, seq_stride)
        x_seg, y_seg, m_seg = _extract_segments(rec, target, mask, starts, seq_len, base_mu, base_sd)
        valid = np.any(m_seg, axis=1)
        if not np.any(valid):
            continue
        x_parts.append(x_seg[valid])
        y_parts.append(y_seg[valid])
        m_parts.append(m_seg[valid])
    if not x_parts:
        raise ValueError("No trainable circular-phase segments were built")
    x = np.concatenate(x_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    m = np.concatenate(m_parts, axis=0)
    if int(max_segments) > 0 and len(m) > int(max_segments):
        keep = rng.choice(np.arange(len(m)), size=int(max_segments), replace=False)
        x = x[keep]
        y = y[keep]
        m = m[keep]
    return x.astype(np.float32), y.astype(np.float32), m.astype(bool)


def _make_model(n_channels: int, args: argparse.Namespace) -> Any:
    _torch, nn = _require_torch()

    class CircularPhaseTCN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            hidden = int(args.hidden_channels)
            self.encoder = nn.Sequential(
                nn.Conv1d(n_channels, hidden, kernel_size=7, padding=3),
                nn.ReLU(),
                nn.Conv1d(hidden, hidden, kernel_size=5, padding=4, dilation=2),
                nn.ReLU(),
            )
            self.phase_head = nn.Conv1d(hidden, 2, kernel_size=1)

        def forward(self, x: Any) -> Any:
            return self.phase_head(self.encoder(x))

    return CircularPhaseTCN()


def _masked_circular_mse(pred: Any, target: Any, mask: Any) -> Any:
    valid = mask[:, None, :].to(dtype=pred.dtype)
    sq = (pred - target) * (pred - target)
    return (sq * valid).sum() / valid.sum().clamp_min(1.0)


def _train_source_state(
    rows: Sequence[Dict[str, str]],
    *,
    args: argparse.Namespace,
    rng: np.random.Generator,
    cache: Dict[Tuple[str, str], RecordData],
) -> CircularPhaseState:
    torch, _nn = _require_torch()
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
    x, y, mask = _training_arrays(
        rows,
        event=str(args.event),
        args=args,
        rng=rng,
        cache=cache,
        base_mu=base_mu,
        base_sd=base_sd,
        seq_len=seq_len,
        seq_stride=seq_stride,
        max_segments=int(args.max_train_segments),
    )
    model = _make_model(x.shape[1], args).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    xt = torch.from_numpy(x).to(device)
    yt = torch.from_numpy(y).to(device)
    mt = torch.from_numpy(mask).to(device)
    idx = np.arange(len(mask))
    model.train()
    for _epoch in range(int(args.epochs)):
        rng.shuffle(idx)
        for start in range(0, len(idx), int(args.batch_size)):
            j_np = idx[start : start + int(args.batch_size)]
            j = torch.as_tensor(j_np, dtype=torch.long, device=device)
            pred = model(xt[j])
            loss = _masked_circular_mse(pred, yt[j], mt[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return CircularPhaseState(
        model=model,
        device=device,
        base_mu=base_mu,
        base_sd=base_sd,
        seq_len_samples=int(seq_len),
        seq_stride_samples=int(seq_stride),
    )


def _adapt_head_only(
    state: CircularPhaseState,
    rows: Sequence[Dict[str, str]],
    *,
    args: argparse.Namespace,
    rng: np.random.Generator,
    cache: Dict[Tuple[str, str], RecordData],
) -> CircularPhaseState:
    torch, _nn = _require_torch()
    adapted = copy.deepcopy(state)
    adapted.model.to(adapted.device)
    for param in adapted.model.parameters():
        param.requires_grad = False
    for param in adapted.model.phase_head.parameters():
        param.requires_grad = True
    x, y, mask = _training_arrays(
        rows,
        event=str(args.event),
        args=args,
        rng=rng,
        cache=cache,
        base_mu=adapted.base_mu,
        base_sd=adapted.base_sd,
        seq_len=int(adapted.seq_len_samples),
        seq_stride=int(adapted.seq_stride_samples),
        max_segments=int(args.max_adapt_segments),
    )
    xt = torch.from_numpy(x).to(adapted.device)
    yt = torch.from_numpy(y).to(adapted.device)
    mt = torch.from_numpy(mask).to(adapted.device)
    opt = torch.optim.Adam(adapted.model.phase_head.parameters(), lr=float(args.adapt_lr), weight_decay=float(args.weight_decay))
    idx = np.arange(len(mask))
    adapted.model.train()
    for _epoch in range(int(args.adapt_epochs)):
        rng.shuffle(idx)
        for start in range(0, len(idx), int(args.batch_size)):
            j_np = idx[start : start + int(args.batch_size)]
            j = torch.as_tensor(j_np, dtype=torch.long, device=adapted.device)
            pred = adapted.model(xt[j])
            loss = _masked_circular_mse(pred, yt[j], mt[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
    for param in adapted.model.parameters():
        param.requires_grad = True
    return adapted


def _predict_record(
    row: Dict[str, str],
    state: CircularPhaseState,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> Tuple[RecordData, np.ndarray, np.ndarray, np.ndarray]:
    torch, _nn = _require_torch()
    rec = _load_record(row, str(args.event), cache)
    target, mask = _phase_targets(
        rec,
        min_interval_sec=float(args.min_interval_sec),
        max_interval_sec=float(args.max_interval_sec),
    )
    x = (rec.base_features.astype(float) - state.base_mu) / state.base_sd
    xt = torch.from_numpy(np.transpose(x[None, :, :].astype(np.float32), (0, 2, 1))).to(state.device)
    state.model.eval()
    with torch.no_grad():
        pred = state.model(xt)[0].detach().cpu().numpy().T.astype(float)
    return rec, target, mask, pred


def _phase_from_sincos(pred: np.ndarray) -> np.ndarray:
    y = np.asarray(pred, dtype=float)
    norm = np.sqrt(np.sum(y * y, axis=1, keepdims=True))
    unit = y / np.maximum(norm, 1e-8)
    phi = np.arctan2(unit[:, 0], unit[:, 1]) / (2.0 * np.pi)
    return np.mod(phi, 1.0).astype(float)


def _circular_mean_filter(phi: np.ndarray, fs: float, smooth_sec: float) -> np.ndarray:
    phi = np.asarray(phi, dtype=float)
    win = int(round(float(smooth_sec) * float(fs)))
    if win <= 1 or phi.size < 3:
        return phi
    if win % 2 == 0:
        win += 1
    half = win // 2
    angle = 2.0 * np.pi * phi
    s = np.sin(angle)
    c = np.cos(angle)
    out = np.zeros_like(phi)
    for i in range(len(phi)):
        lo = max(0, i - half)
        hi = min(len(phi), i + half + 1)
        out[i] = np.mod(np.arctan2(np.mean(s[lo:hi]), np.mean(c[lo:hi])) / (2.0 * np.pi), 1.0)
    return out.astype(float)


def _decode_wrap_resets(phi: np.ndarray, t: np.ndarray, fs: float, args: argparse.Namespace) -> np.ndarray:
    phi = _circular_mean_filter(phi, fs, float(args.decoder_smooth_sec))
    if len(phi) < 2:
        return np.array([], dtype=float)
    min_sep = max(1, int(round(float(args.min_reset_sep_sec) * float(fs))))
    pred: List[float] = []
    last_idx = -10**9
    for i in range(1, len(phi)):
        prev = float(phi[i - 1])
        cur = float(phi[i])
        drop = prev - cur
        is_wrap = (
            drop >= float(args.reset_drop)
            and prev >= float(args.reset_high)
            and cur <= float(args.reset_low)
            and (i - last_idx) >= min_sep
        )
        if not is_wrap:
            continue
        wrapped_cur = cur + 1.0
        denom = wrapped_cur - prev
        alpha = (1.0 - prev) / denom if denom > 1e-9 else 1.0
        alpha = min(1.0, max(0.0, float(alpha)))
        pred.append(float(t[i - 1] + alpha * (t[i] - t[i - 1])))
        last_idx = i
    return np.asarray(pred, dtype=float)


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


def _phase_errors_cycles(target: np.ndarray, mask: np.ndarray, pred: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        return np.array([], dtype=float)
    target_phi = _phase_from_sincos(target)
    pred_phi = _phase_from_sincos(pred)
    delta = np.angle(np.exp(1j * 2.0 * np.pi * (pred_phi[mask] - target_phi[mask]))) / (2.0 * np.pi)
    return np.asarray(delta, dtype=float)


def _eval_record(
    row: Dict[str, str],
    state: CircularPhaseState,
    *,
    model_variant: str,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> Dict[str, Any]:
    rec, target, mask, pred = _predict_record(row, state, args, cache)
    phi = _phase_from_sincos(pred)
    pred_times = _decode_wrap_resets(phi, rec.t, rec.sampling_rate_hz, args)
    signed_errors, fp, fn = _match_events_signed(pred_times, rec.event_times, float(args.match_tol_sec))
    phase_errors = _phase_errors_cycles(target, mask, pred)
    tp = int(signed_errors.size)
    precision, recall, event_f1 = _precision_recall_f1(tp, fp, fn)
    return {
        "seed": int(args.seed),
        "scenario_id": row["scenario_id"],
        "model_variant": model_variant,
        "eval_role": "query",
        "record_id": row["record_id"],
        "subject_id": row["subject_id"],
        "session_id": row["session_id"],
        "phone": row["phone"],
        "placement": row["placement"],
        "support_k": row.get("support_k", ""),
        "n_samples": int(len(rec.t)),
        "n_valid_phase_samples": int(np.sum(mask)),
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
        "phase_mae_cycles": float(np.mean(np.abs(phase_errors))) if phase_errors.size else float("nan"),
        "phase_rmse_cycles": _rmse(phase_errors),
    }


def _summary_for_records(
    records: Sequence[Dict[str, Any]],
    *,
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
        "phase_mae_cycles": _safe_mean(float(r["phase_mae_cycles"]) for r in records),
        "phase_rmse_cycles": _safe_mean(float(r["phase_rmse_cycles"]) for r in records),
        "source_only_timing_mae_sec": source_only_mae,
        "adaptation_gain_sec": gain,
        "interpretation": interp,
    }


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


def _split_check_rows(by_scenario: Dict[str, Dict[str, List[Dict[str, str]]]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for scenario_id, roles in sorted(by_scenario.items()):
        train = {r["session_id"] for r in roles.get("train", [])}
        support = {r["session_id"] for r in roles.get("support", [])}
        query = {r["session_id"] for r in roles.get("query", [])}
        ts = train & support
        tq = train & query
        sq = support & query
        ok = not ts and not tq and not sq
        out.append(
            {
                "scenario_id": scenario_id,
                "train_sessions": len(train),
                "support_sessions": len(support),
                "query_sessions": len(query),
                "train_support_overlap": len(ts),
                "train_query_overlap": len(tq),
                "support_query_overlap": len(sq),
                "status": "ok" if ok else "overlap_found",
            }
        )
    return out


def _write_readme(out_dir: Path, args: argparse.Namespace, summary_rows: Sequence[Dict[str, Any]]) -> None:
    lines = [
        "# FDA Circular Phase Gate",
        "",
        "This is B route for the minimal gate: continuous IC-to-IC circular phase regression.",
        "",
        "## Label",
        "",
        "- Reference event: `ic`, FDA foot-contact 0->1 transition, treated here as IC/HS-like timing.",
        "- For every valid IC-to-IC interval, `phi = (t - t_IC_left) / (t_IC_right - t_IC_left)`.",
        "- Training target is `[sin(2*pi*phi), cos(2*pi*phi)]`; samples outside valid intervals are masked.",
        "",
        "## Fixed Decoder",
        "",
        "- Convert predicted `[sin, cos]` to `phi = atan2(sin, cos) / (2*pi) mod 1`.",
        f"- Apply fixed circular mean smoothing: `{float(args.decoder_smooth_sec):.3f}` sec.",
        f"- Emit an IC/HS timestamp when phase wraps from high to low: previous phi >= `{float(args.reset_high):.2f}`, current phi <= `{float(args.reset_low):.2f}`, and drop >= `{float(args.reset_drop):.2f}`.",
        f"- Enforce fixed minimum reset separation: `{float(args.min_reset_sep_sec):.3f}` sec.",
        "- Timestamp is linearly interpolated at the 1.0 -> 0.0 wrap crossing.",
        "",
        "## Fairness",
        "",
        "- Manifest roles are reused as-is.",
        "- `train` is source training, `support` is adaptation only, and `query` is evaluation only.",
        "- The decoder rule above is fixed before query evaluation.",
        "",
        "## Inputs",
        "",
        f"- manifest: `{args.manifest}`",
        f"- scenario filter: `{args.scenario_filter}`",
        f"- device: `{_device_arg(str(args.device))}`",
        f"- max records per role: `{int(args.max_records_per_role)}`",
        "",
        "## Outputs",
        "",
        f"- `{out_dir / 'scenario_metrics.csv'}`",
        f"- `{out_dir / 'record_metrics.csv'}`",
        f"- `{out_dir / 'split_check.csv'}`",
        f"- `{out_dir / 'run_config.json'}`",
        "",
        "## Quick Metrics",
        "",
    ]
    if summary_rows:
        lines.append("| scenario | variant | timing MAE | event F1 | phase MAE | gain |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for row in summary_rows:
            gain = float(row["adaptation_gain_sec"])
            lines.append(
                "| "
                + str(row["scenario_id"])
                + " | "
                + str(row["model_variant"])
                + f" | {float(row['timing_mae_sec']):.4f}"
                + f" | {float(row['event_f1']):.4f}"
                + f" | {float(row['phase_mae_cycles']):.4f}"
                + (" |  |" if not np.isfinite(gain) else f" | {gain:.4f} |")
            )
    else:
        lines.append("No scenario metrics were produced.")
    lines.append("")
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FDA continuous/circular phase regression minimal gate.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--scenario-filter", default="rq3_placement_back_to_thigh_k8")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--event", choices=["ic"], default="ic")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--sequence-len-sec", type=float, default=4.0)
    parser.add_argument("--sequence-stride-sec", type=float, default=2.0)
    parser.add_argument("--hidden-channels", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--adapt-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--adapt-lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-train-segments", type=int, default=500)
    parser.add_argument("--max-adapt-segments", type=int, default=200)
    parser.add_argument("--max-records-per-role", type=int, default=12)
    parser.add_argument("--match-tol-sec", type=float, default=0.15)
    parser.add_argument("--min-interval-sec", type=float, default=0.25)
    parser.add_argument("--max-interval-sec", type=float, default=1.50)
    parser.add_argument("--decoder-smooth-sec", type=float, default=0.08)
    parser.add_argument("--reset-high", type=float, default=0.65)
    parser.add_argument("--reset-low", type=float, default=0.35)
    parser.add_argument("--reset-drop", type=float, default=0.50)
    parser.add_argument("--min-reset-sep-sec", type=float, default=0.30)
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

    rng = np.random.default_rng(int(args.seed))
    cache: Dict[Tuple[str, str], RecordData] = {}
    summary_rows: List[Dict[str, Any]] = []
    record_rows: List[Dict[str, Any]] = []

    for scenario_id, roles in sorted(by_scenario.items()):
        train_rows = roles.get("train", [])
        support_rows = roles.get("support", [])
        query_rows = roles.get("query", [])
        if not train_rows or not support_rows or not query_rows:
            raise ValueError(f"{scenario_id} must have train, support, and query rows")
        print(
            f"[{_now_tag()}] {scenario_id}: "
            f"train={len(train_rows)} support={len(support_rows)} query={len(query_rows)}"
        )
        state = _train_source_state(train_rows, args=args, rng=rng, cache=cache)
        source_records = [
            _eval_record(row, state, model_variant="source_only_circular_phase", args=args, cache=cache)
            for row in query_rows
        ]
        source_summary = _summary_for_records(
            source_records,
            seed=int(args.seed),
            scenario_id=scenario_id,
            model_variant="source_only_circular_phase",
            support_k=str(query_rows[0].get("support_k", "")),
            n_train_records=len(train_rows),
            n_support_records=len(support_rows),
            n_query_records=len(query_rows),
        )
        adapted_state = _adapt_head_only(state, support_rows, args=args, rng=rng, cache=cache)
        adapted_records = [
            _eval_record(row, adapted_state, model_variant="frozen_head_adapt_circular_phase", args=args, cache=cache)
            for row in query_rows
        ]
        adapted_summary = _summary_for_records(
            adapted_records,
            seed=int(args.seed),
            scenario_id=scenario_id,
            model_variant="frozen_head_adapt_circular_phase",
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

    split_rows = _split_check_rows(by_scenario)
    _write_csv(out_dir / "record_metrics.csv", RECORD_FIELDS, record_rows)
    _write_csv(out_dir / "scenario_metrics.csv", SUMMARY_FIELDS, summary_rows)
    _write_csv(out_dir / "split_check.csv", SPLIT_CHECK_FIELDS, split_rows)
    _write_readme(out_dir, args, summary_rows)
    run_config = vars(args).copy()
    run_config.update(
        {
            "output_dir": str(out_dir),
            "device_resolved": _device_arg(str(args.device)),
            "n_scenarios": len(by_scenario),
            "n_record_metric_rows": len(record_rows),
            "n_scenario_metric_rows": len(summary_rows),
        }
    )
    (out_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(out_dir))


if __name__ == "__main__":
    main()
