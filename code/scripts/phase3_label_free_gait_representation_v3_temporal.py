#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


def _resolve_repo_root() -> Path:
    here = Path(__file__).resolve()
    for cand in [here.parents[2], here.parents[1]]:
        if (cand / "data").exists():
            return cand
    return here.parents[1]


REPO_ROOT = _resolve_repo_root()
CODE_ROOT = REPO_ROOT / "code"
for p in [REPO_ROOT, CODE_ROOT]:
    sp = str(p)
    if p.exists() and sp not in sys.path:
        sys.path.insert(0, sp)

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])

from src.phase3_eval_utils import (  # noqa: E402
    aggregate_metric_pair,
    assess_time_series_quality,
    error_metrics,
    plot_bland_altman,
    summarize_qa,
)
from src.phase3_event_proxies import bandpass, demean_and_scale, proxy_derivative_phase_events  # noqa: E402
from src.support_search_common import (  # noqa: E402
    finite_sorted_times,
    interval_overlap_duration,
    interval_union_duration,
    reconstruct_support_events,
    stride_windows_from_events,
    support_flags_on_grid,
    support_stats_for_windows,
)


FORBIDDEN_TRAIN_PATTERNS = ["@GT", "@GTBinary", "@main_GT", "leftFoot", "rightFoot"]
VARIANTS = [
    "raw_cycle_contrastive_v1_legacy",
    "raw_cycle_temporal_cooccurrence_v3",
    "raw_cycle_cpc_v3",
]


@dataclass(frozen=True)
class WalkRecRecord:
    record_id: str
    placement: str
    acc_csv: Path
    gyro_csv: Path
    subject: str


@dataclass
class ContrastiveModel:
    feature_cols: List[str]
    mean: np.ndarray
    std: np.ndarray
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    wp: np.ndarray
    bp: np.ndarray


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _contains_forbidden_train_path(path: Path) -> bool:
    return any(pat in str(path) for pat in FORBIDDEN_TRAIN_PATTERNS)


def _placement_from_walkrec_path(path: Path) -> str:
    parts = path.parts
    if "mobile_in_pocket" in parts:
        return "mobile_in_pocket"
    if "mobile_in_hand" in parts:
        return "mobile_in_hand"
    if "hybrid_tests" in parts:
        return "hybrid_tests"
    return "unknown"


def _discover_walkrec_records(root: Path, max_records: int) -> Tuple[List[WalkRecRecord], Dict[str, Any]]:
    opened: List[str] = []
    skipped_missing_gyro = 0
    forbidden_candidates = 0
    records: List[WalkRecRecord] = []
    for acc_csv in sorted(root.rglob("*@main_ACC.csv")):
        gyro_csv = acc_csv.with_name(acc_csv.name.replace("@main_ACC.csv", "@main_GYRO.csv"))
        if _contains_forbidden_train_path(acc_csv) or _contains_forbidden_train_path(gyro_csv):
            forbidden_candidates += 1
            continue
        if not gyro_csv.is_file():
            skipped_missing_gyro += 1
            continue
        opened.extend([str(acc_csv), str(gyro_csv)])
        subject = next((p for p in acc_csv.parts if p.startswith("user")), "unknown_subject")
        records.append(
            WalkRecRecord(
                record_id=str(acc_csv.parent),
                placement=_placement_from_walkrec_path(acc_csv),
                acc_csv=acc_csv,
                gyro_csv=gyro_csv,
                subject=subject,
            )
        )
        if max_records > 0 and len(records) >= max_records:
            break
    audit = {
        "training_source": "walkrec_main_phone_only",
        "n_training_records": len(records),
        "opened_training_files": opened,
        "n_opened_training_files": len(opened),
        "forbidden_patterns": FORBIDDEN_TRAIN_PATTERNS,
        "n_forbidden_training_files_opened": int(sum(_contains_forbidden_train_path(Path(p)) for p in opened)),
        "skipped_missing_gyro": int(skipped_missing_gyro),
        "forbidden_candidates_skipped": int(forbidden_candidates),
    }
    return records, audit


def _strip_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out


def _relative_time_from_local_timestamp(df: pd.DataFrame) -> np.ndarray:
    local = pd.to_numeric(df["local_timestamp"], errors="coerce").to_numpy(dtype=float)
    local = local - float(local[np.isfinite(local)][0])
    t = local / 1e9
    dt = np.diff(t[np.isfinite(t)])
    if dt.size and 0.001 <= float(np.nanmedian(dt)) <= 0.2:
        return t.astype(float)
    return local.astype(float)


def _load_walkrec_record(record: WalkRecRecord) -> Tuple[np.ndarray, Dict[str, np.ndarray], float]:
    acc = _strip_columns(pd.read_csv(record.acc_csv))
    gyro = _strip_columns(pd.read_csv(record.gyro_csv))
    t_acc = _relative_time_from_local_timestamp(acc)
    t_gyro = _relative_time_from_local_timestamp(gyro)

    ax = pd.to_numeric(acc["acc_x"], errors="coerce").to_numpy(dtype=float)
    ay = pd.to_numeric(acc["acc_y"], errors="coerce").to_numpy(dtype=float)
    az = pd.to_numeric(acc["acc_z"], errors="coerce").to_numpy(dtype=float)
    amag = pd.to_numeric(acc["acc_module"], errors="coerce").to_numpy(dtype=float)
    gmag_raw = pd.to_numeric(gyro["gyro_module"], errors="coerce").to_numpy(dtype=float)

    mask = np.isfinite(t_acc) & np.isfinite(ax) & np.isfinite(ay) & np.isfinite(az) & np.isfinite(amag)
    t_acc = t_acc[mask]
    ax = ax[mask]
    ay = ay[mask]
    az = az[mask]
    amag = amag[mask]
    gmask = np.isfinite(t_gyro) & np.isfinite(gmag_raw)
    gyro_mag = np.interp(t_acc, t_gyro[gmask], gmag_raw[gmask]) if np.sum(gmask) >= 2 else np.zeros_like(t_acc)

    dt = np.diff(t_acc)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    fs = float(1.0 / np.median(dt)) if dt.size else float("nan")
    return t_acc, {"acc_x": ax, "acc_y": ay, "acc_z": az, "acc_mag": amag, "gyro_mag": gyro_mag}, fs


def _load_eval_signal(raw_csv: Path) -> Tuple[np.ndarray, Dict[str, np.ndarray], float]:
    df = _strip_columns(pd.read_csv(raw_csv))
    t = df["Time (s)"].to_numpy(dtype=float)
    t = t - float(t[0])
    ax = df["Linear Acceleration x (m/s^2)"].to_numpy(dtype=float)
    ay = df["Linear Acceleration y (m/s^2)"].to_numpy(dtype=float)
    az = df["Linear Acceleration z (m/s^2)"].to_numpy(dtype=float)
    amag = (
        df["Absolute acceleration (m/s^2)"].to_numpy(dtype=float)
        if "Absolute acceleration (m/s^2)" in df.columns
        else np.sqrt(ax**2 + ay**2 + az**2)
    )
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    fs = float(1.0 / np.median(dt)) if dt.size else float("nan")
    return t, {"acc_x": ax, "acc_y": ay, "acc_z": az, "acc_mag": amag, "gyro_mag": np.zeros_like(t)}, fs


def _feature_signals(t: np.ndarray, channels: Dict[str, np.ndarray], fs: float, band_low: float, band_high: float) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for key, sig in channels.items():
        x = demean_and_scale(np.asarray(sig, dtype=float))
        if np.isfinite(fs) and fs > 2 * band_high:
            try:
                x = bandpass(x, fs, band_low, band_high)
            except Exception:
                pass
        out[key] = x.astype(float)
    return out


def _candidate_windows(t: np.ndarray, acc_mag: np.ndarray, fs: float, min_sep_sec: float) -> List[Tuple[int, float, float]]:
    if not np.isfinite(fs) or fs <= 0:
        return []
    try:
        idxs = proxy_derivative_phase_events(t, acc_mag, fs, bandpass_hz=(0.6, 3.0), min_sep_sec=min_sep_sec)
    except Exception:
        return []
    times = finite_sorted_times(t[np.asarray(idxs, dtype=int)])
    return stride_windows_from_events(times, window_mode="sliding")


def _cycle_rows_for_signal(
    *,
    record_id: str,
    placement: str,
    subject: str,
    t: np.ndarray,
    channels: Dict[str, np.ndarray],
    fs: float,
    phase_bins: int,
    min_sep_sec: float,
    band_low: float,
    band_high: float,
    max_cycles_per_record: int,
    left_stance: List[Tuple[float, float]] | None = None,
    right_stance: List[Tuple[float, float]] | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    sigs = _feature_signals(t, channels, fs, band_low, band_high)
    windows = _candidate_windows(t, sigs["acc_mag"], fs, min_sep_sec)
    if max_cycles_per_record > 0:
        windows = windows[:max_cycles_per_record]
    phase = np.linspace(0.0, 1.0, int(phase_bins), dtype=float)
    cycle_rows: List[Dict[str, Any]] = []
    sample_rows: List[Dict[str, Any]] = []
    for cycle_idx, (_start_idx, start, end) in enumerate(windows):
        dur = float(end - start)
        if not np.isfinite(dur) or dur < 0.45 or dur > 2.8:
            continue
        grid_t = float(start) + phase * dur
        values = {k: np.interp(grid_t, t, v).astype(float) for k, v in sigs.items()}
        deriv_acc = np.gradient(values["acc_mag"], phase)
        rms = float(np.sqrt(np.mean(np.square(values["acc_mag"]))))
        cycle_rows.append(
            {
                "record_id": record_id,
                "placement": placement,
                "subject": subject,
                "cycle_index": int(cycle_idx),
                "cycle_start_sec": float(start),
                "cycle_end_sec": float(end),
                "cycle_duration_sec": dur,
                "cycle_rms": rms,
            }
        )
        left_on = right_on = ds_label = ss_label = np.full(len(phase), -1, dtype=int)
        ds_time = ss_time = float("nan")
        if left_stance is not None and right_stance is not None:
            left_on, right_on, ds_label, ss_label = support_flags_on_grid(grid_t, left_stance, right_stance)
            left = interval_union_duration(left_stance, start, end)
            right = interval_union_duration(right_stance, start, end)
            ds_time = interval_overlap_duration(left_stance, right_stance, start, end)
            ss_time = max(0.0, left + right - 2.0 * ds_time)
        for i, ph in enumerate(phase):
            sample_rows.append(
                {
                    "record_id": record_id,
                    "placement": placement,
                    "subject": subject,
                    "cycle_index": int(cycle_idx),
                    "phase_index": int(i),
                    "phase": float(ph),
                    "sin1": float(np.sin(2 * np.pi * ph)),
                    "cos1": float(np.cos(2 * np.pi * ph)),
                    "sin2": float(np.sin(4 * np.pi * ph)),
                    "cos2": float(np.cos(4 * np.pi * ph)),
                    "cycle_duration_sec": dur,
                    "cycle_rms": rms,
                    "acc_mag": float(values["acc_mag"][i]),
                    "acc_x": float(values["acc_x"][i]),
                    "acc_y": float(values["acc_y"][i]),
                    "acc_z": float(values["acc_z"][i]),
                    "gyro_mag": float(values["gyro_mag"][i]),
                    "acc_mag_deriv": float(deriv_acc[i]),
                    "gold_left_on": int(left_on[i]),
                    "gold_right_on": int(right_on[i]),
                    "gold_ds_label": int(ds_label[i]),
                    "gold_ss_label": int(ss_label[i]),
                    "gold_cycle_double_support_time_sec": ds_time,
                    "gold_cycle_single_support_time_sec": ss_time,
                }
            )
    return cycle_rows, sample_rows


def _feature_columns() -> List[str]:
    return ["acc_mag", "acc_x", "acc_y", "acc_z", "gyro_mag", "acc_mag_deriv"]


def _standardize_fit(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(x, axis=0)
    std = np.nanstd(x, axis=0)
    std = np.where(np.isfinite(std) & (std > 0), std, 1.0)
    return mean.astype(float), std.astype(float)


def _standardize_apply(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.nan_to_num((x - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(float)


def _augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = x.astype(float).copy()
    out *= rng.normal(1.0, 0.04, size=(len(out), 1))
    out += rng.normal(0.0, 0.03, size=out.shape)
    if out.shape[1] > 4:
        mask = rng.random(out.shape) < 0.04
        out[mask] = 0.0
    return out


def _init_model(dim: int, hidden: int, embed: int, proj: int, rng: np.random.Generator) -> ContrastiveModel:
    w1 = rng.normal(0.0, math.sqrt(2.0 / max(dim, 1)), size=(dim, hidden))
    b1 = np.zeros(hidden)
    w2 = rng.normal(0.0, math.sqrt(2.0 / max(hidden, 1)), size=(hidden, embed))
    b2 = np.zeros(embed)
    wp = rng.normal(0.0, math.sqrt(2.0 / max(embed, 1)), size=(embed, proj))
    bp = np.zeros(proj)
    return ContrastiveModel([], np.array([]), np.array([]), w1, b1, w2, b2, wp, bp)


def _forward_model(model: ContrastiveModel, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    z1 = x @ model.w1 + model.b1
    h1 = np.maximum(z1, 0.0)
    emb = h1 @ model.w2 + model.b2
    proj = emb @ model.wp + model.bp
    return emb, proj, {"x": x, "z1": z1, "h1": h1, "emb": emb, "proj": proj}


def _backprop_from_emb(model: ContrastiveModel, cache: Dict[str, np.ndarray], demb: np.ndarray, lr: float, scale: float) -> None:
    h1 = cache["h1"]
    z1 = cache["z1"]
    x = cache["x"]
    dw2 = h1.T @ demb
    db2 = np.sum(demb, axis=0)
    dh1 = demb @ model.w2.T
    dz1 = dh1 * (z1 > 0)
    dw1 = x.T @ dz1
    db1 = np.sum(dz1, axis=0)
    model.w2 -= lr * dw2 * scale
    model.b2 -= lr * db2 * scale
    model.w1 -= lr * dw1 * scale
    model.b1 -= lr * db1 * scale


def _nt_xent_loss_and_grad(proj: np.ndarray, temperature: float) -> Tuple[float, np.ndarray]:
    n = proj.shape[0]
    if n % 2 != 0:
        raise ValueError("NT-Xent batch must contain 2N views.")
    half = n // 2
    norm = np.linalg.norm(proj, axis=1, keepdims=True) + 1e-12
    q = proj / norm
    logits = (q @ q.T) / float(temperature)
    np.fill_diagonal(logits, -1e9)
    pos = np.arange(n)
    pos[:half] += half
    pos[half:] -= half
    logits_shift = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits_shift)
    exp_logits[np.arange(n), np.arange(n)] = 0.0
    probs = exp_logits / (np.sum(exp_logits, axis=1, keepdims=True) + 1e-12)
    loss = float(-np.mean(np.log(probs[np.arange(n), pos] + 1e-12)))
    dlogits = probs
    dlogits[np.arange(n), pos] -= 1.0
    dlogits /= float(n)
    dq = (dlogits + dlogits.T) @ q / float(temperature)
    dot = np.sum(dq * q, axis=1, keepdims=True)
    dproj = (dq - q * dot) / norm
    return loss, dproj


def _contrastive_loss_pairwise(a: np.ndarray, b: np.ndarray, temperature: float) -> Tuple[float, np.ndarray, np.ndarray]:
    norm_a = np.linalg.norm(a, axis=1, keepdims=True) + 1e-12
    norm_b = np.linalg.norm(b, axis=1, keepdims=True) + 1e-12
    qa = a / norm_a
    qb = b / norm_b
    logits = (qa @ qb.T) / float(temperature)
    logits_shift = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits_shift)
    probs = exp_logits / (np.sum(exp_logits, axis=1, keepdims=True) + 1e-12)
    n = logits.shape[0]
    loss = float(-np.mean(np.log(probs[np.arange(n), np.arange(n)] + 1e-12)))
    dlogits = probs
    dlogits[np.arange(n), np.arange(n)] -= 1.0
    dlogits /= float(n)
    dqa = dlogits @ qb / float(temperature)
    dqb = dlogits.T @ qa / float(temperature)
    dot_a = np.sum(dqa * qa, axis=1, keepdims=True)
    dot_b = np.sum(dqb * qb, axis=1, keepdims=True)
    da = (dqa - qa * dot_a) / norm_a
    db = (dqb - qb * dot_b) / norm_b
    return loss, da, db


def _embed(model: ContrastiveModel, df: pd.DataFrame) -> np.ndarray:
    x = _standardize_apply(df[model.feature_cols].to_numpy(dtype=float), model.mean, model.std)
    emb, _proj, _cache = _forward_model(model, x)
    return emb.astype(float)


def _kmeans_fit(x: np.ndarray, k: int, seed: int, max_iter: int = 50) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if len(x) < k:
        raise RuntimeError("Not enough rows for k-means.")
    centers = x[rng.choice(len(x), size=k, replace=False)].copy()
    for _ in range(max_iter):
        dist = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dist, axis=1)
        new = centers.copy()
        for j in range(k):
            if np.any(labels == j):
                new[j] = np.mean(x[labels == j], axis=0)
        if np.allclose(new, centers):
            break
        centers = new
    return centers.astype(float)


def _kmeans_predict(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    dist = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    return np.argmin(dist, axis=1).astype(int)


def _choose_ds_like_by_prior(train_labels: np.ndarray) -> int:
    vals, counts = np.unique(train_labels, return_counts=True)
    return int(vals[int(np.argmin(counts))])


def _mutual_information_binary(x: np.ndarray, y: np.ndarray) -> float:
    mask = (x >= 0) & (y >= 0)
    x = x[mask].astype(int)
    y = y[mask].astype(int)
    if len(x) == 0:
        return float("nan")
    mi = 0.0
    for xv in np.unique(x):
        for yv in np.unique(y):
            pxy = np.mean((x == xv) & (y == yv))
            if pxy <= 0:
                continue
            px = np.mean(x == xv)
            py = np.mean(y == yv)
            mi += float(pxy * np.log2(pxy / max(px * py, 1e-12)))
    return mi


def _legacy_trial_predictions(eval_samples: pd.DataFrame, labels: np.ndarray, ds_proto: int, variant: str) -> pd.DataFrame:
    work = eval_samples.copy()
    work[f"{variant}_prototype"] = labels.astype(int)
    work[f"{variant}_ds_like"] = (labels.astype(int) == int(ds_proto)).astype(int)
    rows: List[Dict[str, Any]] = []
    for (record_id, cycle_index), sdf in work.groupby(["record_id", "cycle_index"], observed=False):
        dur = float(sdf["cycle_duration_sec"].iloc[0])
        pred_ds = float(sdf[f"{variant}_ds_like"].mean() * dur)
        pred_ss = float((1.0 - sdf[f"{variant}_ds_like"].mean()) * dur)
        rows.append(
            {
                "record_id": record_id,
                "cycle_index": int(cycle_index),
                f"{variant}_double_support_time_sec": pred_ds,
                f"{variant}_single_support_time_sec": pred_ss,
                "gold_double_support_time_sec": float(sdf["gold_cycle_double_support_time_sec"].iloc[0]),
                "gold_single_support_time_sec": float(sdf["gold_cycle_single_support_time_sec"].iloc[0]),
            }
        )
    return pd.DataFrame(rows).groupby("record_id", observed=False).mean(numeric_only=True).reset_index()


def _add_errors(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    out = df.copy()
    for metric in ["double_support_time_sec", "single_support_time_sec"]:
        rows = [error_metrics(p, r) for p, r in zip(out[f"{variant}_{metric}"], out[f"gold_{metric}"], strict=False)]
        for key in ["signed_error", "abs_error", "rel_error_pct", "abs_rel_error_pct"]:
            out[f"{variant}_{metric}_{key}"] = [row[key] for row in rows]
    return out


def _aggregate(df: pd.DataFrame, variant: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for metric, name in [("double_support_time_sec", "double_support"), ("single_support_time_sec", "single_support")]:
        out[name] = aggregate_metric_pair(df, f"{variant}_{metric}", f"gold_{metric}", f"{variant}_{metric}")
    return out


def _clinical_eval_records(gt_dir: Path, max_records: int) -> List[Tuple[str, Path, Path]]:
    out: List[Tuple[str, Path, Path]] = []
    for trial_dir in sorted(gt_dir.iterdir()):
        if not trial_dir.is_dir():
            continue
        raw_csv = trial_dir / "Data 1" / "Raw Data.csv"
        gt_json = trial_dir / "ground_truth.json"
        if raw_csv.is_file() and gt_json.is_file():
            out.append((trial_dir.name, raw_csv, gt_json))
        if max_records > 0 and len(out) >= max_records:
            break
    return out


def _load_eval_samples(gt_dir: Path, args: argparse.Namespace) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    trial_rows: List[Dict[str, Any]] = []
    sample_rows: List[Dict[str, Any]] = []
    for record_id, raw_csv, gt_json in _clinical_eval_records(gt_dir, int(args.max_eval_records)):
        t, channels, fs = _load_eval_signal(raw_csv)
        qa = assess_time_series_quality(
            t,
            channels["acc_mag"],
            min_duration_sec=float(args.qa_min_duration_sec),
            max_missing_ratio=float(args.qa_max_missing_ratio),
            max_gap_sec=float(args.qa_max_gap_sec),
            resample_sampling_cv=float(args.qa_resample_sampling_cv),
            max_sampling_cv=float(args.qa_max_sampling_cv),
            max_abnormal_ratio=float(args.qa_max_abnormal_ratio),
        )
        with open(gt_json, "r", encoding="utf-8") as f:
            gt = json.load(f)
        left = reconstruct_support_events(t, gt.get("left_hs_indices", []), gt.get("left_to_indices", []))
        right = reconstruct_support_events(t, gt.get("right_hs_indices", []), gt.get("right_to_indices", []))
        cycle_rows, rows = _cycle_rows_for_signal(
            record_id=record_id,
            placement="clinical_eval",
            subject=record_id.split("_")[1] if "_" in record_id else record_id,
            t=t,
            channels=channels,
            fs=fs,
            phase_bins=int(args.phase_bins),
            min_sep_sec=float(args.min_sep_sec),
            band_low=float(args.band_low),
            band_high=float(args.band_high),
            max_cycles_per_record=int(args.max_cycles_per_record),
            left_stance=left["stance_intervals"],
            right_stance=right["stance_intervals"],
        )
        stats = support_stats_for_windows(
            stride_windows_from_events(finite_sorted_times(list(left["hs_times"]) + list(right["hs_times"])), window_mode="sliding"),
            left["stance_intervals"],
            right["stance_intervals"],
        )
        trial_rows.append(
            {
                "record_id": record_id,
                "qa_status": qa.status,
                "qa_reason": qa.reason,
                "n_candidate_cycles": len(cycle_rows),
                "canonical_double_support_time_sec": stats["double_support_time_sec"],
                "canonical_single_support_time_sec": stats["single_support_time_sec"],
            }
        )
        if qa.status == "pass":
            sample_rows.extend(rows)
    qa_summary = summarize_qa([{"qa_status": row["qa_status"], "qa_reason": row["qa_reason"]} for row in trial_rows])
    return pd.DataFrame(trial_rows), pd.DataFrame(sample_rows), qa_summary


def _sample_rows_subset(rng: np.random.Generator, n_rows: int, max_rows: int) -> np.ndarray:
    if max_rows <= 0 or n_rows <= max_rows:
        return np.arange(n_rows, dtype=int)
    return np.sort(rng.choice(n_rows, size=max_rows, replace=False))


def _build_cycle_metadata(samples: pd.DataFrame) -> List[Dict[str, Any]]:
    cycles: List[Dict[str, Any]] = []
    for (record_id, cycle_index), sdf in samples.groupby(["record_id", "cycle_index"], observed=False):
        sdf = sdf.sort_values("phase_index")
        cycles.append(
            {
                "record_id": record_id,
                "cycle_index": int(cycle_index),
                "row_indices": sdf.index.to_numpy(dtype=int),
            }
        )
    cycles.sort(key=lambda x: (x["record_id"], x["cycle_index"]))
    return cycles


def _build_record_cycle_neighbors(cycles: List[Dict[str, Any]]) -> Dict[Tuple[str, int], Dict[str, Any]]:
    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    by_record: Dict[str, List[Dict[str, Any]]] = {}
    for meta in cycles:
        by_record.setdefault(str(meta["record_id"]), []).append(meta)
    for record_id, items in by_record.items():
        items = sorted(items, key=lambda x: x["cycle_index"])
        for i, meta in enumerate(items):
            out[(record_id, int(meta["cycle_index"]))] = {
                "prev": items[i - 1]["row_indices"] if i > 0 else None,
                "next": items[i + 1]["row_indices"] if i + 1 < len(items) else None,
            }
    return out


def _train_legacy_contrastive(
    features: pd.DataFrame,
    feature_cols: List[str],
    *,
    epochs: int,
    batch_size: int,
    hidden_dim: int,
    embed_dim: int,
    proj_dim: int,
    lr: float,
    temperature: float,
    seed: int,
    max_train_samples: int,
) -> Tuple[ContrastiveModel, List[float]]:
    rng = np.random.default_rng(seed)
    x_all = features[feature_cols].to_numpy(dtype=float)
    mean, std = _standardize_fit(x_all)
    x_all = _standardize_apply(x_all, mean, std)
    idx = _sample_rows_subset(rng, len(x_all), int(max_train_samples))
    x_all = x_all[idx]
    model = _init_model(x_all.shape[1], hidden_dim, embed_dim, proj_dim, rng)
    losses: List[float] = []
    bs = max(4, int(batch_size))
    for _epoch in range(int(epochs)):
        order = rng.permutation(len(x_all))
        for start in range(0, len(order), bs):
            batch_idx = order[start : start + bs]
            if len(batch_idx) < 4:
                continue
            xb = x_all[batch_idx]
            views = np.vstack([_augment(xb, rng), _augment(xb, rng)])
            _emb, proj, cache = _forward_model(model, views)
            loss, dproj = _nt_xent_loss_and_grad(proj, temperature)
            losses.append(loss)
            emb = cache["emb"]
            dwp = emb.T @ dproj
            dbp = np.sum(dproj, axis=0)
            demb = dproj @ model.wp.T
            scale = 1.0 / float(len(views))
            model.wp -= lr * dwp * scale
            model.bp -= lr * dbp * scale
            _backprop_from_emb(model, cache, demb, lr, scale)
    model.feature_cols = list(feature_cols)
    model.mean = mean
    model.std = std
    return model, losses


def _train_temporal_cooccurrence(
    features: pd.DataFrame,
    feature_cols: List[str],
    *,
    epochs: int,
    batch_size: int,
    hidden_dim: int,
    embed_dim: int,
    proj_dim: int,
    lr: float,
    temperature: float,
    seed: int,
    max_train_samples: int,
) -> Tuple[ContrastiveModel, List[float]]:
    rng = np.random.default_rng(seed)
    work = features.copy().reset_index(drop=True)
    x_all = work[feature_cols].to_numpy(dtype=float)
    mean, std = _standardize_fit(x_all)
    x_all = _standardize_apply(x_all, mean, std)
    work.index = np.arange(len(work), dtype=int)
    cycles_all = _build_cycle_metadata(work)
    max_cycles = max(1, int(max_train_samples) // max(1, len(cycles_all[0]["row_indices"])) ) if max_train_samples > 0 else len(cycles_all)
    if max_cycles < len(cycles_all):
        keep = rng.choice(len(cycles_all), size=max_cycles, replace=False)
        keep_set = {int(i) for i in keep.tolist()}
        cycles = [cycles_all[i] for i in range(len(cycles_all)) if i in keep_set]
    else:
        cycles = cycles_all
    neighbor_map = _build_record_cycle_neighbors(cycles)
    model = _init_model(x_all.shape[1], hidden_dim, embed_dim, proj_dim, rng)
    model.feature_cols = list(feature_cols)
    model.mean = mean
    model.std = std
    losses: List[float] = []
    bs = max(8, int(batch_size))

    def sample_pairs() -> Tuple[np.ndarray, np.ndarray]:
        first: List[int] = []
        second: List[int] = []
        trials = 0
        while len(first) < bs and trials < bs * 20:
            trials += 1
            meta = cycles[int(rng.integers(0, len(cycles)))]
            rows = meta["row_indices"]
            use_adjacent = bool(rng.random() < 0.5)
            if use_adjacent:
                neigh = neighbor_map[(str(meta["record_id"]), int(meta["cycle_index"]))]
                neigh_rows = neigh["prev"] if rng.random() < 0.5 else neigh["next"]
                if neigh_rows is None:
                    continue
                t = int(rng.integers(0, min(len(rows), len(neigh_rows))))
                jitter = int(rng.integers(-1, 2))
                j = min(max(t + jitter, 0), min(len(rows), len(neigh_rows)) - 1)
                first.append(int(rows[t]))
                second.append(int(neigh_rows[j]))
            else:
                if len(rows) < 4:
                    continue
                t = int(rng.integers(0, len(rows)))
                shifts = [d for d in [-2, -1, 1, 2] if 0 <= t + d < len(rows)]
                if not shifts:
                    continue
                d = int(shifts[int(rng.integers(0, len(shifts)))])
                first.append(int(rows[t]))
                second.append(int(rows[t + d]))
        return np.asarray(first, dtype=int), np.asarray(second, dtype=int)

    for _epoch in range(int(epochs)):
        n_steps = max(1, len(cycles) // max(1, bs))
        for _ in range(n_steps):
            idx1, idx2 = sample_pairs()
            if len(idx1) < 4:
                continue
            x1 = _augment(x_all[idx1], rng)
            x2 = _augment(x_all[idx2], rng)
            emb1, proj1, cache1 = _forward_model(model, x1)
            emb2, proj2, cache2 = _forward_model(model, x2)
            loss, dproj1, dproj2 = _contrastive_loss_pairwise(proj1, proj2, temperature)
            losses.append(loss)
            dwp = emb1.T @ dproj1 + emb2.T @ dproj2
            dbp = np.sum(dproj1, axis=0) + np.sum(dproj2, axis=0)
            demb1 = dproj1 @ model.wp.T
            demb2 = dproj2 @ model.wp.T
            scale = 1.0 / float(len(idx1) + len(idx2))
            model.wp -= lr * dwp * scale
            model.bp -= lr * dbp * scale
            _backprop_from_emb(model, cache1, demb1, lr, scale)
            _backprop_from_emb(model, cache2, demb2, lr, scale)
    return model, losses


def _cpc_loss_and_grad(context: np.ndarray, target: np.ndarray, predictor: np.ndarray, temperature: float) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    pred = context @ predictor
    norm_c = np.linalg.norm(pred, axis=1, keepdims=True) + 1e-12
    norm_t = np.linalg.norm(target, axis=1, keepdims=True) + 1e-12
    qc = pred / norm_c
    qt = target / norm_t
    logits = (qc @ qt.T) / float(temperature)
    logits_shift = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits_shift)
    probs = exp_logits / (np.sum(exp_logits, axis=1, keepdims=True) + 1e-12)
    n = logits.shape[0]
    loss = float(-np.mean(np.log(probs[np.arange(n), np.arange(n)] + 1e-12)))
    dlogits = probs
    dlogits[np.arange(n), np.arange(n)] -= 1.0
    dlogits /= float(n)
    dqc = dlogits @ qt / float(temperature)
    dqt = dlogits.T @ qc / float(temperature)
    dot_c = np.sum(dqc * qc, axis=1, keepdims=True)
    dot_t = np.sum(dqt * qt, axis=1, keepdims=True)
    dpred = (dqc - qc * dot_c) / norm_c
    dtarget = (dqt - qt * dot_t) / norm_t
    dcontext = dpred @ predictor.T
    dpredictor = context.T @ dpred
    return loss, dcontext, dtarget, dpredictor


def _train_cpc(
    features: pd.DataFrame,
    feature_cols: List[str],
    *,
    epochs: int,
    batch_size: int,
    hidden_dim: int,
    embed_dim: int,
    proj_dim: int,
    lr: float,
    temperature: float,
    seed: int,
    max_train_samples: int,
    min_context: int,
    max_future: int,
) -> Tuple[ContrastiveModel, List[float], np.ndarray]:
    del proj_dim
    rng = np.random.default_rng(seed)
    work = features.copy().reset_index(drop=True)
    x_all = work[feature_cols].to_numpy(dtype=float)
    mean, std = _standardize_fit(x_all)
    x_all = _standardize_apply(x_all, mean, std)
    work.index = np.arange(len(work), dtype=int)
    cycles_all = _build_cycle_metadata(work)
    phase_len = len(cycles_all[0]["row_indices"]) if cycles_all else 101
    max_cycles = max(1, int(max_train_samples) // max(1, phase_len)) if max_train_samples > 0 else len(cycles_all)
    if max_cycles < len(cycles_all):
        keep = rng.choice(len(cycles_all), size=max_cycles, replace=False)
        keep_set = {int(i) for i in keep.tolist()}
        cycles = [cycles_all[i] for i in range(len(cycles_all)) if i in keep_set]
    else:
        cycles = cycles_all
    model = _init_model(x_all.shape[1], hidden_dim, embed_dim, embed_dim, rng)
    model.feature_cols = list(feature_cols)
    model.mean = mean
    model.std = std
    predictor = rng.normal(0.0, math.sqrt(2.0 / max(embed_dim, 1)), size=(embed_dim, embed_dim))
    losses: List[float] = []
    bs = max(8, int(batch_size))
    for _epoch in range(int(epochs)):
        order = rng.permutation(len(cycles))
        for start in range(0, len(order), bs):
            batch_cycles = [cycles[int(i)] for i in order[start : start + bs]]
            if len(batch_cycles) < 4:
                continue
            all_rows = np.concatenate([meta["row_indices"] for meta in batch_cycles], axis=0)
            x_batch = x_all[all_rows]
            emb, _proj, cache = _forward_model(model, x_batch)
            demb = np.zeros_like(emb)
            contexts: List[np.ndarray] = []
            targets: List[np.ndarray] = []
            spans: List[Tuple[int, int, int, int]] = []
            offset = 0
            for meta in batch_cycles:
                rows = meta["row_indices"]
                n = len(rows)
                if n <= min_context + 1:
                    offset += n
                    continue
                t = int(rng.integers(min_context, n - 1))
                delta = int(rng.integers(1, min(max_future, n - t - 1) + 1))
                local = emb[offset : offset + n]
                contexts.append(np.mean(local[: t + 1], axis=0))
                targets.append(local[t + delta].copy())
                spans.append((offset, n, t, delta))
                offset += n
            if len(contexts) < 4:
                continue
            context_arr = np.vstack(contexts)
            target_arr = np.vstack(targets)
            loss, dcontext, dtarget, dpredictor = _cpc_loss_and_grad(context_arr, target_arr, predictor, temperature)
            losses.append(loss)
            predictor -= lr * dpredictor * (1.0 / float(len(contexts)))
            for i, (offset, n, t, delta) in enumerate(spans):
                demb[offset : offset + t + 1] += dcontext[i] / float(t + 1)
                demb[offset + t + delta] += dtarget[i]
            _backprop_from_emb(model, cache, demb, lr, 1.0 / float(len(all_rows)))
    return model, losses, predictor


def _write_summary(out_dir: Path, aggregate: Dict[str, Any]) -> None:
    lines = [
        "# V3 Temporal Objective Search",
        "",
        "## Claim Boundary",
        "",
        "- Training uses only WalkRec main-phone ACC/GYRO.",
        "- Candidate 1 is used only for cycle windowing and phase normalization.",
        "- No HS/TO or DS/SS labels are used during training or model selection.",
        "- DS/SS labels are loaded only after representation artifacts are frozen.",
        "",
        "## Headline Comparison",
        "",
        "| variant | DS median abs rel err | DS ICC | SS median abs rel err | SS ICC |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for variant in VARIANTS:
        ds = aggregate["headline"][variant]["double_support"]
        ss = aggregate["headline"][variant]["single_support"]
        lines.append(
            f"| {variant} | {ds['median_abs_rel_error_pct']:.2f}% | {ds['icc_2_1']:.3f} | {ss['median_abs_rel_error_pct']:.2f}% | {ss['icc_2_1']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- best variant: `{aggregate['verdict']['best_variant']}`",
            f"- temporal objective improved DS over legacy baseline: `{str(bool(aggregate['verdict']['temporal_improves_ds'])).lower()}`",
            f"- CPC objective improved DS over legacy baseline: `{str(bool(aggregate['verdict']['cpc_improves_ds'])).lower()}`",
            f"- SS materially regressed for the best temporal arm: `{str(bool(aggregate['verdict']['ss_regressed'])).lower()}`",
            "",
            "## Not Evaluated",
            "",
            "- stance time",
            "- swing time",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zero-GT V3 temporal objective search.")
    p.add_argument("--walkrec-root", default=str(REPO_ROOT / "data/public_datasets/walkrec/DATA"))
    p.add_argument("--eval-ground-truth-dir", default=str(REPO_ROOT / "data/public_datasets/clinical_gait/converted"))
    p.add_argument("--output-dir", default="")
    p.add_argument("--max-walkrec-records", type=int, default=0)
    p.add_argument("--max-eval-records", type=int, default=0)
    p.add_argument("--max-cycles-per-record", type=int, default=0)
    p.add_argument("--max-train-samples", type=int, default=100000)
    p.add_argument("--phase-bins", type=int, default=101)
    p.add_argument("--min-sep-sec", type=float, default=0.30)
    p.add_argument("--band-low", type=float, default=0.6)
    p.add_argument("--band-high", type=float, default=3.0)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--embed-dim", type=int, default=16)
    p.add_argument("--proj-dim", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--cpc-min-context", type=int, default=12)
    p.add_argument("--cpc-max-future", type=int, default=4)
    p.add_argument("--qa-min-duration-sec", type=float, default=10.0)
    p.add_argument("--qa-max-missing-ratio", type=float, default=0.02)
    p.add_argument("--qa-max-gap-sec", type=float, default=0.50)
    p.add_argument("--qa-resample-sampling-cv", type=float, default=0.05)
    p.add_argument("--qa-max-sampling-cv", type=float, default=0.10)
    p.add_argument("--qa-max-abnormal-ratio", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / f"label_free_gait_representation_v3_temporal_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    records, audit = _discover_walkrec_records(Path(args.walkrec_root).expanduser().resolve(), int(args.max_walkrec_records))
    if audit["n_forbidden_training_files_opened"] != 0:
        raise RuntimeError("Forbidden GT/foot files were opened in training discovery.")
    (out_dir / "training_data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    train_cycle_rows: List[Dict[str, Any]] = []
    train_sample_rows: List[Dict[str, Any]] = []
    for rec in records:
        t, channels, fs = _load_walkrec_record(rec)
        crows, srows = _cycle_rows_for_signal(
            record_id=rec.record_id,
            placement=rec.placement,
            subject=rec.subject,
            t=t,
            channels=channels,
            fs=fs,
            phase_bins=int(args.phase_bins),
            min_sep_sec=float(args.min_sep_sec),
            band_low=float(args.band_low),
            band_high=float(args.band_high),
            max_cycles_per_record=int(args.max_cycles_per_record),
        )
        train_cycle_rows.extend(crows)
        train_sample_rows.extend(srows)
    train_cycles = pd.DataFrame(train_cycle_rows)
    train_samples = pd.DataFrame(train_sample_rows)
    if train_samples.empty:
        raise RuntimeError("No WalkRec training samples built.")
    train_cycles.to_csv(out_dir / "walkrec_cycle_manifest.csv", index=False)

    feature_cols = _feature_columns()
    models: Dict[str, Any] = {}
    train_labels: Dict[str, np.ndarray] = {}
    sample_state_rows: List[Dict[str, Any]] = []

    legacy_model, legacy_losses = _train_legacy_contrastive(
        train_samples,
        feature_cols,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        hidden_dim=int(args.hidden_dim),
        embed_dim=int(args.embed_dim),
        proj_dim=int(args.proj_dim),
        lr=float(args.lr),
        temperature=float(args.temperature),
        seed=int(args.seed),
        max_train_samples=int(args.max_train_samples),
    )
    legacy_emb_train = _embed(legacy_model, train_samples)
    legacy_centers = _kmeans_fit(legacy_emb_train, 2, int(args.seed))
    legacy_labels = _kmeans_predict(legacy_emb_train, legacy_centers)
    models["raw_cycle_contrastive_v1_legacy"] = {
        "feature_cols": legacy_model.feature_cols,
        "mean": legacy_model.mean.tolist(),
        "std": legacy_model.std.tolist(),
        "w1": legacy_model.w1.tolist(),
        "b1": legacy_model.b1.tolist(),
        "w2": legacy_model.w2.tolist(),
        "b2": legacy_model.b2.tolist(),
        "wp": legacy_model.wp.tolist(),
        "bp": legacy_model.bp.tolist(),
        "centers": legacy_centers.tolist(),
        "loss_tail_mean": float(np.mean(legacy_losses[-50:])) if legacy_losses else float("nan"),
    }
    train_labels["raw_cycle_contrastive_v1_legacy"] = legacy_labels

    temporal_model, temporal_losses = _train_temporal_cooccurrence(
        train_samples,
        feature_cols,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        hidden_dim=int(args.hidden_dim),
        embed_dim=int(args.embed_dim),
        proj_dim=int(args.proj_dim),
        lr=float(args.lr),
        temperature=float(args.temperature),
        seed=int(args.seed),
        max_train_samples=int(args.max_train_samples),
    )
    temporal_emb_train = _embed(temporal_model, train_samples)
    temporal_centers = _kmeans_fit(temporal_emb_train, 2, int(args.seed))
    temporal_labels = _kmeans_predict(temporal_emb_train, temporal_centers)
    models["raw_cycle_temporal_cooccurrence_v3"] = {
        "feature_cols": temporal_model.feature_cols,
        "mean": temporal_model.mean.tolist(),
        "std": temporal_model.std.tolist(),
        "w1": temporal_model.w1.tolist(),
        "b1": temporal_model.b1.tolist(),
        "w2": temporal_model.w2.tolist(),
        "b2": temporal_model.b2.tolist(),
        "wp": temporal_model.wp.tolist(),
        "bp": temporal_model.bp.tolist(),
        "centers": temporal_centers.tolist(),
        "loss_tail_mean": float(np.mean(temporal_losses[-50:])) if temporal_losses else float("nan"),
    }
    train_labels["raw_cycle_temporal_cooccurrence_v3"] = temporal_labels

    cpc_model, cpc_losses, cpc_predictor = _train_cpc(
        train_samples,
        feature_cols,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        hidden_dim=int(args.hidden_dim),
        embed_dim=int(args.embed_dim),
        proj_dim=int(args.proj_dim),
        lr=float(args.lr),
        temperature=float(args.temperature),
        seed=int(args.seed),
        max_train_samples=int(args.max_train_samples),
        min_context=int(args.cpc_min_context),
        max_future=int(args.cpc_max_future),
    )
    cpc_emb_train = _embed(cpc_model, train_samples)
    cpc_centers = _kmeans_fit(cpc_emb_train, 2, int(args.seed))
    cpc_labels = _kmeans_predict(cpc_emb_train, cpc_centers)
    models["raw_cycle_cpc_v3"] = {
        "feature_cols": cpc_model.feature_cols,
        "mean": cpc_model.mean.tolist(),
        "std": cpc_model.std.tolist(),
        "w1": cpc_model.w1.tolist(),
        "b1": cpc_model.b1.tolist(),
        "w2": cpc_model.w2.tolist(),
        "b2": cpc_model.b2.tolist(),
        "wp": cpc_model.wp.tolist(),
        "bp": cpc_model.bp.tolist(),
        "centers": cpc_centers.tolist(),
        "cpc_predictor": cpc_predictor.tolist(),
        "loss_tail_mean": float(np.mean(cpc_losses[-50:])) if cpc_losses else float("nan"),
    }
    train_labels["raw_cycle_cpc_v3"] = cpc_labels

    representation_artifacts = {
        "frozen_before_eval_gold_loaded": True,
        "variants": models,
        "args": vars(args),
    }
    (out_dir / "representation_artifacts.json").write_text(json.dumps(representation_artifacts), encoding="utf-8")

    _eval_trials, eval_samples, eval_qa = _load_eval_samples(Path(args.eval_ground_truth_dir).expanduser().resolve(), args)
    if eval_samples.empty:
        raise RuntimeError("No evaluation samples built.")

    headline_rows: List[pd.DataFrame] = []
    headline_stats: Dict[str, Any] = {}
    eval_state_rows: List[Dict[str, Any]] = []

    for variant in VARIANTS:
        m = models[variant]
        model = ContrastiveModel(
            feature_cols=list(m["feature_cols"]),
            mean=np.asarray(m["mean"], dtype=float),
            std=np.asarray(m["std"], dtype=float),
            w1=np.asarray(m["w1"], dtype=float),
            b1=np.asarray(m["b1"], dtype=float),
            w2=np.asarray(m["w2"], dtype=float),
            b2=np.asarray(m["b2"], dtype=float),
            wp=np.asarray(m["wp"], dtype=float),
            bp=np.asarray(m["bp"], dtype=float),
        )
        emb_eval = _embed(model, eval_samples)
        labels_eval = _kmeans_predict(emb_eval, np.asarray(m["centers"], dtype=float))
        ds_proto = _choose_ds_like_by_prior(train_labels[variant])
        per_trial = _legacy_trial_predictions(eval_samples, labels_eval, ds_proto, variant)
        per_trial = _add_errors(per_trial, variant)
        headline_rows.append(per_trial)
        headline_stats[variant] = _aggregate(per_trial, variant)
        eval_state_rows.append(
            {
                "variant": variant,
                "mutual_information_eval_only": _mutual_information_binary(labels_eval, eval_samples["gold_ds_label"].to_numpy(dtype=int)),
                "prototype_ds_prior": int(ds_proto),
                "eval_ds_rate": float(np.mean(eval_samples["gold_ds_label"].to_numpy(dtype=int) == 1)),
                "loss_tail_mean": float(m["loss_tail_mean"]),
            }
        )

    merged = None
    for df in headline_rows:
        if merged is None:
            merged = df.copy()
        else:
            merged = merged.merge(df, on=["record_id", "gold_double_support_time_sec", "gold_single_support_time_sec"], how="outer")
    if merged is None:
        raise RuntimeError("No headline results built.")
    merged.to_csv(out_dir / "eval_per_trial_results.csv", index=False)
    pd.DataFrame(eval_state_rows).to_csv(out_dir / "eval_sample_state_summary.csv", index=False)

    agreement_rows: List[Dict[str, Any]] = []
    for variant, stats in headline_stats.items():
        for metric, bundle in stats.items():
            agreement_rows.append({"variant": variant, "metric": metric, **bundle})
    pd.DataFrame(agreement_rows).to_csv(out_dir / "headline_agreement_summary.csv", index=False)

    ba_dir = out_dir / "bland_altman_figures"
    ba_dir.mkdir(exist_ok=True)
    for variant in VARIANTS:
        plot_bland_altman(
            merged[f"{variant}_double_support_time_sec"],
            merged["gold_double_support_time_sec"],
            ba_dir / f"{variant}_double_support_time_sec.png",
            title=f"{variant}: double_support_time_sec",
            ylabel="Prediction - gold",
        )
        plot_bland_altman(
            merged[f"{variant}_single_support_time_sec"],
            merged["gold_single_support_time_sec"],
            ba_dir / f"{variant}_single_support_time_sec.png",
            title=f"{variant}: single_support_time_sec",
            ylabel="Prediction - gold",
        )

    legacy = headline_stats["raw_cycle_contrastive_v1_legacy"]
    temporal = headline_stats["raw_cycle_temporal_cooccurrence_v3"]
    cpc = headline_stats["raw_cycle_cpc_v3"]
    best_variant = min(
        VARIANTS,
        key=lambda name: (
            headline_stats[name]["double_support"]["median_abs_rel_error_pct"],
            -headline_stats[name]["double_support"]["icc_2_1"],
        ),
    )
    verdict = {
        "best_variant": best_variant,
        "temporal_improves_ds": bool(
            temporal["double_support"]["median_abs_rel_error_pct"] < legacy["double_support"]["median_abs_rel_error_pct"]
            and temporal["double_support"]["icc_2_1"] > legacy["double_support"]["icc_2_1"]
        ),
        "cpc_improves_ds": bool(
            cpc["double_support"]["median_abs_rel_error_pct"] < legacy["double_support"]["median_abs_rel_error_pct"]
            and cpc["double_support"]["icc_2_1"] > legacy["double_support"]["icc_2_1"]
        ),
        "ss_regressed": bool(
            headline_stats[best_variant]["single_support"]["median_abs_rel_error_pct"] > legacy["single_support"]["median_abs_rel_error_pct"]
            and headline_stats[best_variant]["single_support"]["icc_2_1"] < legacy["single_support"]["icc_2_1"]
        ),
    }

    aggregate = {
        "claim_boundary": "strict zero-GT representation training; DS/SS used only in final evaluation",
        "training_data_audit": audit,
        "eval_qa_summary": eval_qa,
        "headline": headline_stats,
        "verdict": verdict,
    }
    (out_dir / "aggregate_results.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    _write_summary(out_dir, aggregate)
    print(out_dir)


if __name__ == "__main__":
    main()
