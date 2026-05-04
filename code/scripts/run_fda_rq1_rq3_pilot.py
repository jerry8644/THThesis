#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])

import numpy as np


DEFAULT_MANIFEST = REPO_ROOT / "results" / "fda_splits" / "rq1_rq3_pilot" / "split_manifest.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "fda_experiments" / "rq1_rq3_pilot"
DEFAULT_SEED = 20260424

RECORD_METRIC_FIELDS = [
    "scenario_id",
    "rq",
    "model_variant",
    "eval_role",
    "record_id",
    "subject_id",
    "session_id",
    "phone",
    "placement",
    "orientation_deg",
    "task",
    "support_k",
    "n_samples",
    "n_ref_events",
    "n_pred_events",
    "sample_auc",
    "sample_f1",
    "event_tp",
    "event_fp",
    "event_fn",
    "event_precision",
    "event_recall",
    "event_f1",
    "timing_mae_sec",
    "timing_rmse_sec",
    "step_time_ref_sec",
    "step_time_pred_sec",
    "step_time_abs_error_sec",
    "stride_time_ref_sec",
    "stride_time_pred_sec",
    "stride_time_abs_error_sec",
    "cadence_ref_spm",
    "cadence_pred_spm",
    "cadence_abs_error_spm",
]

SCENARIO_METRIC_FIELDS = [
    "scenario_id",
    "rq",
    "model_variant",
    "eval_role",
    "support_k",
    "n_records",
    "n_samples",
    "n_ref_events",
    "n_pred_events",
    "event_tp",
    "event_fp",
    "event_fn",
    "event_precision",
    "event_recall",
    "event_f1",
    "sample_auc_mean",
    "sample_f1_mean",
    "timing_mae_sec",
    "timing_rmse_sec",
    "step_time_abs_error_sec_mean",
    "stride_time_abs_error_sec_mean",
    "cadence_abs_error_spm_mean",
]

RQ1_GAP_FIELDS = [
    "scenario_id",
    "target_placement",
    "within_baseline_scenario_id",
    "scenario_timing_mae_sec",
    "within_timing_mae_sec",
    "generalization_gap_sec",
    "interpretation",
]

RQ3_GAIN_FIELDS = [
    "scenario_id",
    "support_k",
    "source_only_timing_mae_sec",
    "adapted_timing_mae_sec",
    "adaptation_gain_sec",
    "rq1_reference_scenario_id",
    "rq1_generalization_gap_sec",
    "recovery_ratio",
    "interpretation",
]


@dataclass(frozen=True)
class RecordData:
    t: np.ndarray
    base_features: np.ndarray
    event_indices: np.ndarray
    event_times: np.ndarray
    sampling_rate_hz: float
    duration_sanity_delta_sec: float


@dataclass(frozen=True)
class ModelState:
    w: np.ndarray
    b: float
    mu: np.ndarray
    sd: np.ndarray


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _read_csv_dicts(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _resolve_data_path(relative_path: str) -> Path:
    p = Path(str(relative_path))
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


def _float_or_nan(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z.astype(float), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-z))


def _safe_mean(vals: Iterable[float]) -> float:
    arr = np.asarray([float(v) for v in vals if np.isfinite(float(v))], dtype=float)
    return float(np.mean(arr)) if arr.size else float("nan")


def _safe_sum(vals: Iterable[float]) -> float:
    arr = np.asarray([float(v) for v in vals if np.isfinite(float(v))], dtype=float)
    return float(np.sum(arr)) if arr.size else 0.0


def _precision_recall_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    precision = float(tp) / float(tp + fp) if (tp + fp) else float("nan")
    recall = float(tp) / float(tp + fn) if (tp + fn) else float("nan")
    if np.isfinite(precision) and np.isfinite(recall) and (precision + recall) > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = float("nan")
    return precision, recall, f1


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = y_true.astype(int)
    pos = y == 1
    neg = y == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(y_score))
    sum_ranks_pos = float(np.sum(ranks[pos]))
    u_stat = sum_ranks_pos - (n_pos * (n_pos - 1) / 2.0)
    return float(u_stat / float(n_pos * n_neg))


def _sample_f1(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> float:
    y = y_true.astype(int)
    pred = (y_score >= float(threshold)).astype(int)
    tp = int(np.sum((y == 1) & (pred == 1)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    return _precision_recall_f1(tp, fp, fn)[2]


def _load_fda_csv(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(str(path))
    return np.genfromtxt(path, delimiter=",", names=True, dtype=float, encoding="utf-8")


def _col(data: np.ndarray, name: str) -> np.ndarray:
    if name not in data.dtype.names:
        raise ValueError(f"Missing FDA column {name}")
    return np.asarray(data[name], dtype=float)


def _contact_edges(contact: np.ndarray, event: str) -> np.ndarray:
    c = (np.asarray(contact, dtype=float) > 0.5).astype(int)
    if c.size == 0:
        return np.array([], dtype=int)
    dc = np.diff(c, prepend=c[:1])
    if event == "ic":
        return np.where(dc == 1)[0].astype(int)
    if event == "to":
        return np.where(dc == -1)[0].astype(int)
    raise ValueError(f"Unsupported event type: {event}")


def _sampling_time(data: np.ndarray, row: Dict[str, str]) -> Tuple[np.ndarray, float, float]:
    n = int(len(data))
    duration_sec = _float_or_nan(row.get("duration_sec", "nan"))
    frames = _col(data, "frame") if "frame" in data.dtype.names else np.arange(n, dtype=float)
    if n >= 2:
        frame_dt = np.diff(frames.astype(float))
        frame_dt = frame_dt[np.isfinite(frame_dt) & (frame_dt > 0)]
    else:
        frame_dt = np.array([], dtype=float)

    if frame_dt.size and abs(float(np.median(frame_dt)) - 1.0) < 1e-6:
        t = (frames.astype(float) - float(frames[0])) * 0.01
    elif np.isfinite(duration_sec) and duration_sec > 0 and n > 1:
        t = np.arange(n, dtype=float) * (float(duration_sec) / float(n))
    else:
        t = np.arange(n, dtype=float) * 0.01

    fs = 1.0 / float(np.median(np.diff(t))) if n >= 2 and float(np.median(np.diff(t))) > 0 else 100.0
    actual_duration = float(t[-1] - t[0] + (1.0 / fs)) if n else 0.0
    sanity_delta = abs(actual_duration - duration_sec) if np.isfinite(duration_sec) else float("nan")
    return t.astype(float), float(fs), float(sanity_delta)


def _load_record(row: Dict[str, str], event: str, cache: Dict[Tuple[str, str], RecordData]) -> RecordData:
    key = (row["record_id"], event)
    if key in cache:
        return cache[key]

    data = _load_fda_csv(_resolve_data_path(row["relative_path"]))
    prefix = str(row["signal_prefix"])
    acc_z = _col(data, f"{prefix}_acc_z")
    acc_y = _col(data, f"{prefix}_acc_y")
    acc_x = _col(data, f"{prefix}_acc_x")
    gyro_z = _col(data, f"{prefix}_gyro_z")
    gyro_y = _col(data, f"{prefix}_gyro_y")
    gyro_x = _col(data, f"{prefix}_gyro_x")

    acc_mag = np.sqrt(acc_x**2 + acc_y**2 + acc_z**2)
    gyro_mag = np.sqrt(gyro_x**2 + gyro_y**2 + gyro_z**2)
    base = np.column_stack([acc_mag, gyro_mag, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z]).astype(float)
    base[~np.isfinite(base)] = 0.0

    left = _contact_edges(_col(data, "leftfootcontact"), event)
    right = _contact_edges(_col(data, "rightfootcontact"), event)
    event_indices = np.unique(np.concatenate([left, right])).astype(int)
    t, fs, sanity_delta = _sampling_time(data, row)
    event_indices = event_indices[(event_indices >= 0) & (event_indices < len(t))]
    event_times = t[event_indices].astype(float)

    out = RecordData(
        t=t,
        base_features=base,
        event_indices=event_indices,
        event_times=event_times,
        sampling_rate_hz=fs,
        duration_sanity_delta_sec=sanity_delta,
    )
    cache[key] = out
    return out


def _parse_offsets(offsets: str) -> List[float]:
    out = [float(x.strip()) for x in str(offsets).split(",") if x.strip()]
    if not out:
        raise ValueError("--feature-offsets-sec must contain at least one value")
    if 0.0 not in out:
        out.append(0.0)
    return sorted(set(out))


def _window_features(base: np.ndarray, fs: float, offsets_sec: Sequence[float]) -> np.ndarray:
    n, d = base.shape
    parts: List[np.ndarray] = []
    idx = np.arange(n, dtype=int)
    for off in offsets_sec:
        shift = int(round(float(off) * float(fs)))
        src = np.clip(idx + shift, 0, n - 1)
        parts.append(base[src])
    return np.hstack(parts).astype(float)


def _labels_from_events(n: int, event_indices: np.ndarray, fs: float, label_tol_sec: float) -> np.ndarray:
    y = np.zeros(int(n), dtype=int)
    tol = max(0, int(round(float(label_tol_sec) * float(fs))))
    for idx in event_indices:
        lo = max(0, int(idx) - tol)
        hi = min(int(n), int(idx) + tol + 1)
        y[lo:hi] = 1
    return y


def _sample_training_indices(y: np.ndarray, rng: np.random.Generator, neg_per_pos: int) -> np.ndarray:
    pos = np.where(y.astype(int) == 1)[0]
    neg = np.where(y.astype(int) == 0)[0]
    if pos.size == 0:
        return np.array([], dtype=int)
    n_neg = min(int(neg.size), int(max(1, neg_per_pos)) * int(pos.size))
    if n_neg > 0:
        neg = rng.choice(neg, size=n_neg, replace=False)
    return np.sort(np.concatenate([pos, neg])).astype(int)


def _build_training_matrix(
    rows: Sequence[Dict[str, str]],
    *,
    event: str,
    label_tol_sec: float,
    offsets_sec: Sequence[float],
    neg_per_pos: int,
    max_samples: int,
    rng: np.random.Generator,
    cache: Dict[Tuple[str, str], RecordData],
) -> Tuple[np.ndarray, np.ndarray]:
    x_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    for row in rows:
        rec = _load_record(row, event, cache)
        y = _labels_from_events(len(rec.t), rec.event_indices, rec.sampling_rate_hz, label_tol_sec)
        keep = _sample_training_indices(y, rng, neg_per_pos=neg_per_pos)
        if keep.size == 0:
            continue
        x = _window_features(rec.base_features, rec.sampling_rate_hz, offsets_sec)[keep]
        x_parts.append(x)
        y_parts.append(y[keep].astype(float))

    if not x_parts:
        raise ValueError("No trainable samples were built. Check reference events and manifest roles.")

    x_all = np.vstack(x_parts)
    y_all = np.concatenate(y_parts).astype(float)
    if max_samples > 0 and len(y_all) > int(max_samples):
        keep = rng.choice(np.arange(len(y_all)), size=int(max_samples), replace=False)
        x_all = x_all[keep]
        y_all = y_all[keep]
    return x_all.astype(float), y_all.astype(float)


def _standardizer(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.mean(x, axis=0, keepdims=True)
    sd = np.std(x, axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    return mu.astype(float), sd.astype(float)


def _fit_logreg(
    x: np.ndarray,
    y: np.ndarray,
    *,
    lr: float,
    l2: float,
    epochs: int,
    batch_size: int,
    seed: int,
    init_w: Optional[np.ndarray] = None,
    init_b: float = 0.0,
) -> Tuple[np.ndarray, float]:
    rng = np.random.default_rng(int(seed))
    n, d = x.shape
    w = np.zeros(d, dtype=float) if init_w is None else init_w.astype(float).copy()
    b = float(init_b)
    idx = np.arange(n)

    pos_rate = float(np.mean(y)) if y.size else 0.0
    pos_weight = (1.0 - pos_rate) / max(pos_rate, 1e-6) if 0.0 < pos_rate < 1.0 else 1.0

    for _ in range(int(epochs)):
        rng.shuffle(idx)
        for start in range(0, n, int(batch_size)):
            j = idx[start : start + int(batch_size)]
            xb = x[j]
            yb = y[j]
            p = _sigmoid(xb @ w + b)
            weights = np.where(yb > 0.5, pos_weight, 1.0)
            err = (p - yb) * weights
            gw = (xb.T @ err) / max(1, len(j)) + float(l2) * w
            gb = float(np.mean(err))
            w -= float(lr) * gw
            b -= float(lr) * gb
    return w.astype(float), float(b)


def _train_source_model(
    rows: Sequence[Dict[str, str]],
    args: argparse.Namespace,
    rng: np.random.Generator,
    cache: Dict[Tuple[str, str], RecordData],
) -> ModelState:
    offsets_sec = _parse_offsets(str(args.feature_offsets_sec))
    x, y = _build_training_matrix(
        rows,
        event=str(args.event),
        label_tol_sec=float(args.label_tol_sec),
        offsets_sec=offsets_sec,
        neg_per_pos=int(args.neg_per_pos),
        max_samples=int(args.max_train_samples),
        rng=rng,
        cache=cache,
    )
    mu, sd = _standardizer(x)
    x_std = (x - mu) / sd
    w, b = _fit_logreg(
        x_std,
        y,
        lr=float(args.lr),
        l2=float(args.l2),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        seed=int(args.seed),
    )
    return ModelState(w=w, b=b, mu=mu, sd=sd)


def _adapt_model(
    model: ModelState,
    rows: Sequence[Dict[str, str]],
    args: argparse.Namespace,
    rng: np.random.Generator,
    cache: Dict[Tuple[str, str], RecordData],
) -> ModelState:
    offsets_sec = _parse_offsets(str(args.feature_offsets_sec))
    x, y = _build_training_matrix(
        rows,
        event=str(args.event),
        label_tol_sec=float(args.label_tol_sec),
        offsets_sec=offsets_sec,
        neg_per_pos=int(args.neg_per_pos),
        max_samples=int(args.max_support_samples),
        rng=rng,
        cache=cache,
    )
    x_std = (x - model.mu) / model.sd
    w, b = _fit_logreg(
        x_std,
        y,
        lr=float(args.adapt_lr),
        l2=float(args.l2),
        epochs=int(args.adapt_epochs),
        batch_size=int(args.batch_size),
        seed=int(args.seed) + 17,
        init_w=model.w,
        init_b=model.b,
    )
    return ModelState(w=w, b=b, mu=model.mu, sd=model.sd)


def _predict_record(
    row: Dict[str, str],
    model: ModelState,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> Tuple[RecordData, np.ndarray, np.ndarray]:
    offsets_sec = _parse_offsets(str(args.feature_offsets_sec))
    rec = _load_record(row, str(args.event), cache)
    x = _window_features(rec.base_features, rec.sampling_rate_hz, offsets_sec)
    x_std = (x - model.mu) / model.sd
    p = _sigmoid(x_std @ model.w + model.b)
    y = _labels_from_events(len(rec.t), rec.event_indices, rec.sampling_rate_hz, float(args.label_tol_sec))
    return rec, y.astype(int), p.astype(float)


def _pick_events(t: np.ndarray, p: np.ndarray, fs: float, min_sep_sec: float, threshold: float) -> np.ndarray:
    if p.size < 3:
        return np.array([], dtype=int)
    candidates = np.where((p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]))[0] + 1
    if np.isfinite(threshold):
        candidates = candidates[p[candidates] >= float(threshold)]
    if candidates.size == 0:
        return np.array([], dtype=int)

    min_sep = max(1, int(round(float(min_sep_sec) * float(fs))))
    order = candidates[np.argsort(p[candidates])[::-1]]
    kept: List[int] = []
    for idx in order:
        ii = int(idx)
        if not kept or min(abs(ii - jj) for jj in kept) >= min_sep:
            kept.append(ii)
    return np.asarray(sorted(kept), dtype=int)


def _match_events(pred_times: np.ndarray, ref_times: np.ndarray, max_match_sec: float) -> Tuple[np.ndarray, int, int]:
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
            errors.append(float(cost[ri, ci]))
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


def _temporal_stats(times: np.ndarray) -> Dict[str, float]:
    x = np.sort(np.asarray(times, dtype=float))
    if x.size < 2:
        return {
            "step_time_sec": float("nan"),
            "stride_time_sec": float("nan"),
            "cadence_spm": float("nan"),
        }
    step = np.diff(x)
    step = step[(step >= 0.20) & (step <= 2.00)]
    stride = x[2:] - x[:-2] if x.size >= 3 else np.array([], dtype=float)
    stride = stride[(stride >= 0.40) & (stride <= 4.00)]
    step_mean = float(np.mean(step)) if step.size else float("nan")
    return {
        "step_time_sec": step_mean,
        "stride_time_sec": float(np.mean(stride)) if stride.size else float("nan"),
        "cadence_spm": float(60.0 / step_mean) if np.isfinite(step_mean) and step_mean > 0 else float("nan"),
    }


def _abs_diff(a: float, b: float) -> float:
    return float(abs(float(a) - float(b))) if np.isfinite(float(a)) and np.isfinite(float(b)) else float("nan")


def _evaluate_rows(
    rows: Sequence[Dict[str, str]],
    model: ModelState,
    *,
    model_variant: str,
    eval_role: str,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        rec, y, p = _predict_record(row, model, args, cache)
        pred_idx = _pick_events(rec.t, p, rec.sampling_rate_hz, float(args.min_sep_sec), float(args.peak_threshold))
        pred_times = rec.t[pred_idx]
        errors, fp, fn = _match_events(pred_times, rec.event_times, float(args.match_tol_sec))
        tp = int(errors.size)
        precision, recall, event_f1 = _precision_recall_f1(tp, fp, fn)
        rmse = float(np.sqrt(np.mean(errors**2))) if errors.size else float("nan")
        mae = float(np.mean(errors)) if errors.size else float("nan")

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
                "timing_mae_sec": mae,
                "timing_rmse_sec": rmse,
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


def _aggregate_scenario_metrics(record_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in record_rows:
        key = (str(row["scenario_id"]), str(row["rq"]), str(row["model_variant"]), str(row["eval_role"]))
        groups[key].append(row)

    out: List[Dict[str, Any]] = []
    for (scenario_id, rq, model_variant, eval_role), rows in sorted(groups.items()):
        tp = int(sum(int(r["event_tp"]) for r in rows))
        fp = int(sum(int(r["event_fp"]) for r in rows))
        fn = int(sum(int(r["event_fn"]) for r in rows))
        precision, recall, f1 = _precision_recall_f1(tp, fp, fn)
        timing_maes = [float(r["timing_mae_sec"]) for r in rows if np.isfinite(float(r["timing_mae_sec"]))]
        timing_rmses = [float(r["timing_rmse_sec"]) for r in rows if np.isfinite(float(r["timing_rmse_sec"]))]
        out.append(
            {
                "scenario_id": scenario_id,
                "rq": rq,
                "model_variant": model_variant,
                "eval_role": eval_role,
                "support_k": next((r.get("support_k", "") for r in rows if r.get("support_k", "")), ""),
                "n_records": int(len(rows)),
                "n_samples": int(sum(int(r["n_samples"]) for r in rows)),
                "n_ref_events": int(sum(int(r["n_ref_events"]) for r in rows)),
                "n_pred_events": int(sum(int(r["n_pred_events"]) for r in rows)),
                "event_tp": tp,
                "event_fp": fp,
                "event_fn": fn,
                "event_precision": precision,
                "event_recall": recall,
                "event_f1": f1,
                "sample_auc_mean": _safe_mean(float(r["sample_auc"]) for r in rows),
                "sample_f1_mean": _safe_mean(float(r["sample_f1"]) for r in rows),
                "timing_mae_sec": _safe_mean(timing_maes),
                "timing_rmse_sec": _safe_mean(timing_rmses),
                "step_time_abs_error_sec_mean": _safe_mean(float(r["step_time_abs_error_sec"]) for r in rows),
                "stride_time_abs_error_sec_mean": _safe_mean(float(r["stride_time_abs_error_sec"]) for r in rows),
                "cadence_abs_error_spm_mean": _safe_mean(float(r["cadence_abs_error_spm"]) for r in rows),
            }
        )
    return out


def _target_placement(scenario_id: str) -> str:
    if scenario_id.endswith("_back") or scenario_id.endswith("_back_k2") or scenario_id.endswith("_back_k4") or scenario_id.endswith("_back_k8"):
        return "back"
    if scenario_id.endswith("_thigh") or scenario_id.endswith("_thigh_k2") or scenario_id.endswith("_thigh_k4") or scenario_id.endswith("_thigh_k8"):
        return "thigh"
    m = re.search(r"_to_(back|thigh)(?:_k\d+)?$", scenario_id)
    if m:
        return m.group(1)
    return ""


def _rq1_reference_for_rq3(scenario_id: str) -> str:
    base = re.sub(r"_k\d+$", "", scenario_id)
    if base.startswith("rq3_user_"):
        return base.replace("rq3_user_", "rq1_cross_user_", 1)
    if base.startswith("rq3_placement_"):
        return base.replace("rq3_placement_", "rq1_cross_placement_", 1)
    if base.startswith("rq3_user_placement_"):
        return base.replace("rq3_user_placement_", "rq1_cross_user_placement_", 1)
    return ""


def _build_rq1_gap_rows(scenario_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    source_only = {
        str(r["scenario_id"]): float(r["timing_mae_sec"])
        for r in scenario_rows
        if r["rq"] == "RQ1" and r["model_variant"] == "source_only" and r["eval_role"] == "test"
    }
    out: List[Dict[str, Any]] = []
    for scenario_id, mae in sorted(source_only.items()):
        if scenario_id.startswith("rq1_within_"):
            continue
        target = _target_placement(scenario_id)
        within_id = f"rq1_within_{target}" if target else ""
        within_mae = source_only.get(within_id, float("nan"))
        gap = mae - within_mae if np.isfinite(mae) and np.isfinite(within_mae) else float("nan")
        if np.isfinite(gap):
            interp = "cross-domain error is higher than within-setting" if gap > 0 else "cross-domain error is not higher than within-setting"
        else:
            interp = "within-setting baseline missing"
        out.append(
            {
                "scenario_id": scenario_id,
                "target_placement": target,
                "within_baseline_scenario_id": within_id,
                "scenario_timing_mae_sec": mae,
                "within_timing_mae_sec": within_mae,
                "generalization_gap_sec": gap,
                "interpretation": interp,
            }
        )
    return out


def _build_rq3_gain_rows(scenario_rows: Sequence[Dict[str, Any]], rq1_gap_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    metrics = {
        (str(r["scenario_id"]), str(r["model_variant"])): float(r["timing_mae_sec"])
        for r in scenario_rows
        if r["rq"] == "RQ3" and r["eval_role"] == "query"
    }
    support_k = {
        str(r["scenario_id"]): str(r.get("support_k", ""))
        for r in scenario_rows
        if r["rq"] == "RQ3" and r["eval_role"] == "query"
    }
    gap_by_ref = {str(r["scenario_id"]): float(r["generalization_gap_sec"]) for r in rq1_gap_rows}

    out: List[Dict[str, Any]] = []
    scenario_ids = sorted({sid for sid, variant in metrics if variant in {"source_only", "adapted"}})
    for scenario_id in scenario_ids:
        source_mae = metrics.get((scenario_id, "source_only"), float("nan"))
        adapted_mae = metrics.get((scenario_id, "adapted"), float("nan"))
        gain = source_mae - adapted_mae if np.isfinite(source_mae) and np.isfinite(adapted_mae) else float("nan")
        ref_id = _rq1_reference_for_rq3(scenario_id)
        gap = gap_by_ref.get(ref_id, float("nan"))
        recovery = gain / gap if np.isfinite(gain) and np.isfinite(gap) and abs(gap) > 1e-12 else float("nan")
        if np.isfinite(gain):
            interp = "adaptation improves query timing MAE" if gain > 0 else "adaptation does not improve query timing MAE"
        else:
            interp = "source-only or adapted metric missing"
        out.append(
            {
                "scenario_id": scenario_id,
                "support_k": support_k.get(scenario_id, ""),
                "source_only_timing_mae_sec": source_mae,
                "adapted_timing_mae_sec": adapted_mae,
                "adaptation_gain_sec": gain,
                "rq1_reference_scenario_id": ref_id,
                "rq1_generalization_gap_sec": gap,
                "recovery_ratio": recovery,
                "interpretation": interp,
            }
        )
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


def _write_readme(
    out_dir: Path,
    args: argparse.Namespace,
    scenario_rows: Sequence[Dict[str, Any]],
    rq1_rows: Sequence[Dict[str, Any]],
    rq3_rows: Sequence[Dict[str, Any]],
) -> None:
    rq1_positive = sum(1 for r in rq1_rows if np.isfinite(float(r["generalization_gap_sec"])) and float(r["generalization_gap_sec"]) > 0)
    rq3_positive = sum(1 for r in rq3_rows if np.isfinite(float(r["adaptation_gain_sec"])) and float(r["adaptation_gain_sec"]) > 0)
    lines = [
        "# RQ1/RQ3 FDA Pilot Experiment",
        "",
        "This MVP runner connects the FDA split manifest to a source-only and few-shot adaptation pilot.",
        "",
        "## Method",
        "",
        f"- event target: `{args.event}` (`ic` means contact 0->1 IC/HS-like timing; `to` means contact 1->0 TO-like timing)",
        "- model: temporal-window logistic regression over phone IMU features",
        "- features: acceleration magnitude, gyroscope magnitude, and raw accelerometer/gyroscope axes",
        f"- feature offsets (sec): `{args.feature_offsets_sec}`",
        f"- label tolerance (sec): `{float(args.label_tol_sec):.3f}`",
        f"- event match tolerance (sec): `{float(args.match_tol_sec):.3f}`",
        "",
        "## Interpretation",
        "",
        "- RQ1 measures the generalization gap: whether target-domain timing error is higher than within-setting timing error.",
        "- RQ3 measures adaptation recovery: whether support-set fine-tuning reduces held-out query timing error.",
        "- Sequence metrics such as AUC and sample-level F1 are diagnostic only. The main pilot decision should use event timing MAE/RMSE and event F1.",
        "- The FDA reference is a contact-edge reference, not force-plate GRF gold standard.",
        "",
        "## Outputs",
        "",
        f"- `{out_dir / 'scenario_metrics.csv'}`",
        f"- `{out_dir / 'record_metrics.csv'}`",
        f"- `{out_dir / 'rq1_generalization_gap.csv'}`",
        f"- `{out_dir / 'rq3_adaptation_gain.csv'}`",
        "",
        "## Quick Reading",
        "",
        f"- scenario metric rows: `{len(scenario_rows)}`",
        f"- RQ1 scenarios with positive generalization gap: `{rq1_positive}` / `{len(rq1_rows)}`",
        f"- RQ3 scenarios with positive adaptation gain: `{rq3_positive}` / `{len(rq3_rows)}`",
        "",
        "Positive RQ1 gap means the domain-shift setting is harder than within-setting evaluation. Positive RQ3 gain means support-set adaptation helped on held-out query records. If either value is not positive, the result is still useful: it points to data split difficulty, feature choice, label tolerance, or adaptation strategy as the next thing to inspect.",
        "",
        "## Command",
        "",
        "```bash",
        " ".join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
        "```",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the FDA RQ1/RQ3 pilot experiment from a split manifest.")
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--scenario", action="append", default=[], help="Scenario id to run. Repeatable. Default: all scenarios.")
    p.add_argument("--event", choices=["ic", "to"], default="ic")
    p.add_argument("--feature-offsets-sec", default="-0.20,-0.10,0.0,0.10,0.20")
    p.add_argument("--label-tol-sec", type=float, default=0.05)
    p.add_argument("--match-tol-sec", type=float, default=0.15)
    p.add_argument("--min-sep-sec", type=float, default=0.30)
    p.add_argument("--sample-threshold", type=float, default=0.5)
    p.add_argument("--peak-threshold", type=float, default=0.5)
    p.add_argument("--neg-per-pos", type=int, default=4)
    p.add_argument("--max-train-samples", type=int, default=200000)
    p.add_argument("--max-support-samples", type=int, default=50000)
    p.add_argument("--max-records-per-role", type=int, default=0)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--adapt-epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=0.08)
    p.add_argument("--adapt-lr", type=float, default=0.04)
    p.add_argument("--l2", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = Path(str(args.manifest)).expanduser().resolve()
    out_dir = Path(str(args.output_dir)).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_csv_dicts(manifest)
    wanted = set(str(s) for s in (args.scenario or []) if str(s).strip())
    if wanted:
        rows = [r for r in rows if r["scenario_id"] in wanted]
    rows = _limit_rows_by_role(rows, int(args.max_records_per_role))
    if not rows:
        raise ValueError("No manifest rows selected")

    by_scenario: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_scenario[row["scenario_id"]].append(row)

    rng = np.random.default_rng(int(args.seed))
    cache: Dict[Tuple[str, str], RecordData] = {}
    record_rows: List[Dict[str, Any]] = []

    for scenario_id in sorted(by_scenario):
        scenario_rows = by_scenario[scenario_id]
        roles: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for row in scenario_rows:
            roles[row["role"]].append(row)
        if "train" not in roles:
            raise ValueError(f"{scenario_id} has no train rows")

        print(f"[{_now_tag()}] {scenario_id}: train={len(roles['train'])} test={len(roles.get('test', []))} support={len(roles.get('support', []))} query={len(roles.get('query', []))}")
        source_model = _train_source_model(roles["train"], args, rng, cache)
        rq = scenario_rows[0]["rq"]
        if rq == "RQ1":
            if not roles.get("test"):
                raise ValueError(f"{scenario_id} has no test rows")
            record_rows.extend(
                _evaluate_rows(
                    roles["test"],
                    source_model,
                    model_variant="source_only",
                    eval_role="test",
                    args=args,
                    cache=cache,
                )
            )
        elif rq == "RQ3":
            if not roles.get("support") or not roles.get("query"):
                raise ValueError(f"{scenario_id} must have support and query rows")
            record_rows.extend(
                _evaluate_rows(
                    roles["query"],
                    source_model,
                    model_variant="source_only",
                    eval_role="query",
                    args=args,
                    cache=cache,
                )
            )
            adapted_model = _adapt_model(source_model, roles["support"], args, rng, cache)
            record_rows.extend(
                _evaluate_rows(
                    roles["query"],
                    adapted_model,
                    model_variant="adapted",
                    eval_role="query",
                    args=args,
                    cache=cache,
                )
            )
        else:
            raise ValueError(f"Unsupported rq value in {scenario_id}: {rq}")

    scenario_metric_rows = _aggregate_scenario_metrics(record_rows)
    rq1_gap_rows = _build_rq1_gap_rows(scenario_metric_rows)
    rq3_gain_rows = _build_rq3_gain_rows(scenario_metric_rows, rq1_gap_rows)

    _write_csv(out_dir / "record_metrics.csv", RECORD_METRIC_FIELDS, record_rows)
    _write_csv(out_dir / "scenario_metrics.csv", SCENARIO_METRIC_FIELDS, scenario_metric_rows)
    _write_csv(out_dir / "rq1_generalization_gap.csv", RQ1_GAP_FIELDS, rq1_gap_rows)
    _write_csv(out_dir / "rq3_adaptation_gain.csv", RQ3_GAIN_FIELDS, rq3_gain_rows)
    _write_readme(out_dir, args, scenario_metric_rows, rq1_gap_rows, rq3_gain_rows)

    manifest_summary = {
        "manifest": str(manifest),
        "output_dir": str(out_dir),
        "event": str(args.event),
        "selected_scenarios": sorted(by_scenario.keys()),
        "n_manifest_rows_selected": int(len(rows)),
        "n_record_metric_rows": int(len(record_rows)),
        "n_scenario_metric_rows": int(len(scenario_metric_rows)),
        "n_rq1_gap_rows": int(len(rq1_gap_rows)),
        "n_rq3_gain_rows": int(len(rq3_gain_rows)),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(manifest_summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
