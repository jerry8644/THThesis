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
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt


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
    iqr,
    plot_bland_altman,
    safe_corr,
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
    "candidate1_timing_only",
    "pca_kmeans_baseline",
    "raw_cycle_contrastive",
    "raw_cycle_temporal_contrastive",
    "raw_cycle_contrastive_domain_invariant",
    "bodyframe_contrastive",
    "candidate1_assisted_contrastive",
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
    s = str(path)
    return any(pat in s for pat in FORBIDDEN_TRAIN_PATTERNS)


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
        # These are the only training files the script is allowed to open.
        opened.extend([str(acc_csv), str(gyro_csv)])
        parts = acc_csv.parts
        subject = next((p for p in parts if p.startswith("user")), "unknown_subject")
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
    # WalkRec local_timestamp is nanosecond-like. Fallback if that assumption fails.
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
    if {"acc_x", "acc_y", "acc_z"}.issubset(channels.keys()):
        body = _gravity_bodyframe_signals(channels, fs)
        for key, sig in body.items():
            x = demean_and_scale(np.asarray(sig, dtype=float))
            if np.isfinite(fs) and fs > 2 * band_high:
                try:
                    x = bandpass(x, fs, band_low, band_high)
                except Exception:
                    pass
            out[key] = x.astype(float)
    return out


def _lowpass(sig: np.ndarray, fs: float, cutoff_hz: float = 0.4, order: int = 2) -> np.ndarray:
    x = np.asarray(sig, dtype=float)
    if not np.isfinite(fs) or fs <= 2 * cutoff_hz or x.size < max(8, 3 * order + 1):
        return x
    try:
        b, a = butter(order, cutoff_hz / (fs / 2.0), btype="low")
        return filtfilt(b, a, x).astype(float)
    except Exception:
        return x


def _gravity_bodyframe_signals(channels: Dict[str, np.ndarray], fs: float) -> Dict[str, np.ndarray]:
    ax = np.asarray(channels["acc_x"], dtype=float)
    ay = np.asarray(channels["acc_y"], dtype=float)
    az = np.asarray(channels["acc_z"], dtype=float)
    amag = np.asarray(channels.get("acc_mag", np.sqrt(ax**2 + ay**2 + az**2)), dtype=float)
    raw = np.column_stack([ax, ay, az])
    g = np.column_stack([
        _lowpass(ax, fs),
        _lowpass(ay, fs),
        _lowpass(az, fs),
    ])
    gnorm = np.linalg.norm(g, axis=1)
    raw_norm = np.linalg.norm(raw, axis=1)
    gravity_strength = float(np.nanmedian(gnorm)) if np.any(np.isfinite(gnorm)) else float("nan")
    motion_strength = float(np.nanmedian(raw_norm)) if np.any(np.isfinite(raw_norm)) else float("nan")
    use_gravity = np.isfinite(gravity_strength) and np.isfinite(motion_strength) and gravity_strength > 0.25 * max(motion_strength, 1e-12)

    if use_gravity:
        unit = g / (gnorm[:, None] + 1e-12)
        vert = np.sum(raw * unit, axis=1)
        residual = raw - vert[:, None] * unit
        horiz = np.linalg.norm(residual, axis=1)
    else:
        centered = raw - np.mean(raw, axis=0, keepdims=True)
        _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
        unit = vt[0]
        if float(np.sum(raw @ unit)) < 0.0:
            unit = -unit
        vert = raw @ unit
        residual = raw - vert[:, None] * unit
        horiz = np.linalg.norm(residual, axis=1)

    return {
        "acc_vert": vert.astype(float),
        "acc_vert_abs": np.abs(vert).astype(float),
        "acc_horiz": horiz.astype(float),
    }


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
        deriv_vert = np.gradient(values["acc_vert"], phase) if "acc_vert" in values else np.full_like(phase, np.nan)
        deriv_horiz = np.gradient(values["acc_horiz"], phase) if "acc_horiz" in values else np.full_like(phase, np.nan)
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
                    "acc_vert": float(values["acc_vert"][i]) if "acc_vert" in values else float("nan"),
                    "acc_vert_abs": float(values["acc_vert_abs"][i]) if "acc_vert_abs" in values else float("nan"),
                    "acc_horiz": float(values["acc_horiz"][i]) if "acc_horiz" in values else float("nan"),
                    "acc_vert_deriv": float(deriv_vert[i]) if np.isfinite(deriv_vert[i]) else float("nan"),
                    "acc_horiz_deriv": float(deriv_horiz[i]) if np.isfinite(deriv_horiz[i]) else float("nan"),
                    "gold_left_on": int(left_on[i]),
                    "gold_right_on": int(right_on[i]),
                    "gold_ds_label": int(ds_label[i]),
                    "gold_ss_label": int(ss_label[i]),
                    "gold_cycle_double_support_time_sec": ds_time,
                    "gold_cycle_single_support_time_sec": ss_time,
                }
            )
    return cycle_rows, sample_rows


def _feature_columns(variant: str) -> List[str]:
    timing = ["phase", "sin1", "cos1", "sin2", "cos2", "cycle_duration_sec", "cycle_rms"]
    raw = ["acc_mag", "acc_x", "acc_y", "acc_z", "gyro_mag", "acc_mag_deriv"]
    body = ["acc_vert", "acc_vert_abs", "acc_horiz", "gyro_mag", "acc_vert_deriv", "acc_horiz_deriv", "acc_mag_deriv"]
    if variant == "candidate1_timing_only":
        return timing
    if variant in {"raw_cycle_contrastive", "raw_cycle_temporal_contrastive", "raw_cycle_contrastive_domain_invariant"}:
        return raw
    if variant == "bodyframe_contrastive":
        return timing + body
    if variant == "candidate1_assisted_contrastive" or variant == "pca_kmeans_baseline":
        return timing + raw
    raise ValueError(f"Unknown variant: {variant}")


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


def _balanced_batch_indices(labels: np.ndarray, batch_size: int, rng: np.random.Generator) -> np.ndarray:
    labels = np.asarray(labels, dtype=object)
    uniq = np.unique(labels)
    if uniq.size <= 1:
        return rng.choice(len(labels), size=int(batch_size), replace=len(labels) < int(batch_size))

    group_indices = {u: np.flatnonzero(labels == u) for u in uniq}
    n_groups = int(len(uniq))
    per_group = max(2, int(batch_size) // n_groups)
    parts: List[np.ndarray] = []
    for u in uniq:
        idx = group_indices[u]
        if len(idx) == 0:
            continue
        parts.append(rng.choice(idx, size=per_group, replace=len(idx) < per_group))
    out = np.concatenate(parts) if parts else np.array([], dtype=int)
    if len(out) < int(batch_size):
        extra = rng.choice(len(labels), size=int(batch_size) - len(out), replace=len(labels) < (int(batch_size) - len(out)))
        out = np.concatenate([out, extra])
    rng.shuffle(out)
    return out[: int(batch_size)]


def _placement_centroid_stats(emb: np.ndarray, placements: Sequence[str]) -> Dict[str, float]:
    placements = np.asarray(list(placements), dtype=object)
    emb = np.asarray(emb, dtype=float)
    uniq = np.unique(placements)
    if emb.size == 0 or uniq.size <= 1:
        return {
            "n_groups": float(len(uniq)),
            "placement_centroid_spread": float("nan"),
            "placement_pairwise_centroid_dist": float("nan"),
        }
    global_mean = np.mean(emb, axis=0)
    centroids = []
    weights = []
    for u in uniq:
        idx = np.flatnonzero(placements == u)
        if len(idx) == 0:
            continue
        centroids.append(np.mean(emb[idx], axis=0))
        weights.append(len(idx))
    cents = np.asarray(centroids, dtype=float)
    weights = np.asarray(weights, dtype=float)
    spread = float(np.average(np.sum((cents - global_mean) ** 2, axis=1), weights=weights / max(1.0, float(np.sum(weights)))))
    pairwise: List[float] = []
    for i in range(len(cents)):
        for j in range(i + 1, len(cents)):
            pairwise.append(float(np.linalg.norm(cents[i] - cents[j])))
    return {
        "n_groups": float(len(cents)),
        "placement_centroid_spread": spread,
        "placement_pairwise_centroid_dist": float(np.mean(pairwise)) if pairwise else float("nan"),
    }


def _placement_alignment_loss_and_grad(emb: np.ndarray, placements: np.ndarray) -> Tuple[float, np.ndarray, Dict[str, Any]]:
    """
    Penalise between-placement mean separation within a batch.

    The batch global mean is treated as detached to keep the implementation
    lightweight and stable for a small experiment.
    """
    placements = np.asarray(placements, dtype=object)
    emb = np.asarray(emb, dtype=float)
    uniq = np.unique(placements)
    if emb.shape[0] == 0 or uniq.size <= 1:
        return 0.0, np.zeros_like(emb), {"n_groups": int(uniq.size), "group_loss": 0.0}

    global_mean = np.mean(emb, axis=0, keepdims=True)
    grad = np.zeros_like(emb)
    group_losses: Dict[str, float] = {}
    loss = 0.0
    for u in uniq:
        idx = np.flatnonzero(placements == u)
        if len(idx) == 0:
            continue
        mean_u = np.mean(emb[idx], axis=0, keepdims=True)
        diff = mean_u - global_mean
        group_loss = float(np.sum(np.square(diff)))
        group_losses[str(u)] = group_loss
        loss += group_loss
        grad[idx] += (2.0 / float(len(idx))) * diff
    loss /= float(len(uniq))
    grad /= float(len(uniq))
    return loss, grad, {"n_groups": int(len(uniq)), "group_loss": float(loss), "group_losses": group_losses}


def _build_temporal_positive_indices(
    features: pd.DataFrame,
    *,
    same_cycle_radius: int,
    same_cycle_prob: float,
    seed: int,
) -> np.ndarray:
    """
    Build zero-GT positive partners that emphasize temporal co-occurrence:
    nearby phase samples in the same cycle, or corresponding phase samples in adjacent cycles.
    """
    rng = np.random.default_rng(seed)
    df = features.reset_index(drop=True)
    if df.empty:
        return np.array([], dtype=int)

    # Exact lookup for adjacent-cycle, same-phase correspondence.
    exact_lookup: Dict[Tuple[str, int, int], List[int]] = {}
    same_cycle_lookup: Dict[Tuple[str, int], List[int]] = {}
    phase_arr = df["phase_index"].to_numpy(dtype=int)
    cycle_arr = df["cycle_index"].to_numpy(dtype=int)
    record_arr = df["record_id"].astype(str).to_numpy()
    for idx in range(len(df)):
        rid = str(record_arr[idx])
        cyc = int(cycle_arr[idx])
        phase_idx = int(phase_arr[idx])
        exact_lookup.setdefault((rid, cyc, phase_idx), []).append(int(idx))
        same_cycle_lookup.setdefault((rid, cyc), []).append(int(idx))

    positive = np.arange(len(df), dtype=int)
    for idx in range(len(df)):
        rid = record_arr[int(idx)]
        cyc = int(cycle_arr[int(idx)])
        phase_idx = int(phase_arr[int(idx)])

        same_cycle_pool: List[int] = []
        for cand_idx in same_cycle_lookup.get((rid, cyc), []):
            if cand_idx == idx:
                continue
            cand_phase = int(phase_arr[int(cand_idx)])
            if abs(cand_phase - phase_idx) <= int(same_cycle_radius):
                same_cycle_pool.append(int(cand_idx))

        adjacent_pool: List[int] = []
        for shift in (-1, 1):
            adjacent_pool.extend(exact_lookup.get((rid, cyc + shift, phase_idx), []))

        pool: List[int]
        if same_cycle_pool and adjacent_pool:
            if rng.random() < float(same_cycle_prob):
                pool = same_cycle_pool
            else:
                pool = adjacent_pool
        elif same_cycle_pool:
            pool = same_cycle_pool
        elif adjacent_pool:
            pool = adjacent_pool
        else:
            pool = [int(idx)]

        positive[idx] = int(rng.choice(pool))
    return positive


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
    cache = {"x": x, "z1": z1, "h1": h1, "emb": emb, "proj": proj}
    return emb, proj, cache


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


def _train_contrastive(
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
    if max_train_samples > 0 and len(x_all) > max_train_samples:
        idx = rng.choice(len(x_all), size=max_train_samples, replace=False)
        x_all = x_all[idx]
    model = _init_model(x_all.shape[1], hidden_dim, embed_dim, proj_dim, rng)
    losses: List[float] = []
    base_bs = max(4, int(batch_size))
    for _epoch in range(int(epochs)):
        order = rng.permutation(len(x_all))
        for start in range(0, len(order), base_bs):
            idx = order[start : start + base_bs]
            if len(idx) < 4:
                continue
            xb = x_all[idx]
            x1 = _augment(xb, rng)
            x2 = _augment(xb, rng)
            views = np.vstack([x1, x2])
            _emb, proj, cache = _forward_model(model, views)
            loss, dproj = _nt_xent_loss_and_grad(proj, temperature)
            losses.append(loss)
            emb = cache["emb"]
            h1 = cache["h1"]
            z1 = cache["z1"]
            x = cache["x"]
            dwp = emb.T @ dproj
            dbp = np.sum(dproj, axis=0)
            demb = dproj @ model.wp.T
            dw2 = h1.T @ demb
            db2 = np.sum(demb, axis=0)
            dh1 = demb @ model.w2.T
            dz1 = dh1 * (z1 > 0)
            dw1 = x.T @ dz1
            db1 = np.sum(dz1, axis=0)
            scale = 1.0 / float(len(views))
            model.wp -= lr * dwp * scale
            model.bp -= lr * dbp * scale
            model.w2 -= lr * dw2 * scale
            model.b2 -= lr * db2 * scale
            model.w1 -= lr * dw1 * scale
            model.b1 -= lr * db1 * scale
    model.feature_cols = list(feature_cols)
    model.mean = mean
    model.std = std
    return model, losses


def _train_contrastive_domain_invariant(
    features: pd.DataFrame,
    feature_cols: List[str],
    placements: Sequence[str],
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
    align_weight: float,
) -> Tuple[ContrastiveModel, List[float], Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    work = features.reset_index(drop=True).copy()
    place = np.asarray(list(placements), dtype=object)
    if len(work) != len(place):
        raise RuntimeError("Placement labels must align with training features.")
    if max_train_samples > 0 and len(work) > max_train_samples:
        idx = rng.choice(len(work), size=max_train_samples, replace=False)
        work = work.iloc[np.sort(idx)].reset_index(drop=True)
        place = place[np.sort(idx)]
    x_all = work[feature_cols].to_numpy(dtype=float)
    mean, std = _standardize_fit(x_all)
    x_all = _standardize_apply(x_all, mean, std)

    model = _init_model(x_all.shape[1], hidden_dim, embed_dim, proj_dim, rng)
    losses: List[float] = []
    align_losses: List[float] = []
    base_bs = max(4, int(batch_size))
    steps_per_epoch = max(1, int(math.ceil(len(x_all) / base_bs)))
    for _epoch in range(int(epochs)):
        for _step in range(steps_per_epoch):
            idx = _balanced_batch_indices(place, base_bs, rng)
            xb = x_all[idx]
            pb = place[idx]
            x1 = _augment(xb, rng)
            x2 = _augment(xb, rng)
            views = np.vstack([x1, x2])
            view_places = np.concatenate([pb, pb], axis=0)
            _emb, proj, cache = _forward_model(model, views)
            ntx_loss, dproj = _nt_xent_loss_and_grad(proj, temperature)
            align_loss, demb_align, _align_meta = _placement_alignment_loss_and_grad(cache["emb"], view_places)
            losses.append(float(ntx_loss + float(align_weight) * align_loss))
            align_losses.append(float(align_loss))
            emb = cache["emb"]
            h1 = cache["h1"]
            z1 = cache["z1"]
            x = cache["x"]
            dwp = emb.T @ dproj
            dbp = np.sum(dproj, axis=0)
            demb = dproj @ model.wp.T
            demb += float(align_weight) * demb_align
            dw2 = h1.T @ demb
            db2 = np.sum(demb, axis=0)
            dh1 = demb @ model.w2.T
            dz1 = dh1 * (z1 > 0)
            dw1 = x.T @ dz1
            db1 = np.sum(dz1, axis=0)
            scale = 1.0 / float(len(views))
            model.wp -= lr * dwp * scale
            model.bp -= lr * dbp * scale
            model.w2 -= lr * dw2 * scale
            model.b2 -= lr * db2 * scale
            model.w1 -= lr * dw1 * scale
            model.b1 -= lr * db1 * scale
    model.feature_cols = list(feature_cols)
    model.mean = mean
    model.std = std
    aux = {
        "align_weight": float(align_weight),
        "placement_balanced_batches": True,
        "training_rows_used": int(len(work)),
        "loss_tail_mean": float(np.mean(losses[-50:])) if losses else float("nan"),
        "align_loss_tail_mean": float(np.mean(align_losses[-50:])) if align_losses else float("nan"),
    }
    return model, losses, aux


def _train_temporal_contrastive(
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
    same_cycle_radius: int,
    same_cycle_prob: float,
) -> Tuple[ContrastiveModel, List[float], Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    work = features.reset_index(drop=True).copy()
    if max_train_samples > 0 and len(work) > max_train_samples:
        idx = rng.choice(len(work), size=max_train_samples, replace=False)
        work = work.iloc[np.sort(idx)].reset_index(drop=True)
    x_all = work[feature_cols].to_numpy(dtype=float)
    mean, std = _standardize_fit(x_all)
    x_all = _standardize_apply(x_all, mean, std)
    pos_idx = _build_temporal_positive_indices(
        work,
        same_cycle_radius=int(same_cycle_radius),
        same_cycle_prob=float(same_cycle_prob),
        seed=int(seed),
    )
    if len(pos_idx) != len(x_all):
        raise RuntimeError("Temporal positive index construction failed.")

    model = _init_model(x_all.shape[1], hidden_dim, embed_dim, proj_dim, rng)
    losses: List[float] = []
    base_bs = max(4, int(batch_size))
    same_cycle_hits = 0
    adjacent_hits = 0
    for _epoch in range(int(epochs)):
        order = rng.permutation(len(x_all))
        for start in range(0, len(order), base_bs):
            idx = order[start : start + base_bs]
            if len(idx) < 4:
                continue
            pos = pos_idx[idx]
            same_cycle_hits += int(np.sum(work.iloc[idx]["cycle_index"].to_numpy(dtype=int) == work.iloc[pos]["cycle_index"].to_numpy(dtype=int)))
            adjacent_hits += int(np.sum(np.abs(work.iloc[idx]["cycle_index"].to_numpy(dtype=int) - work.iloc[pos]["cycle_index"].to_numpy(dtype=int)) == 1))
            x1 = _augment(x_all[idx], rng)
            x2 = _augment(x_all[pos], rng)
            views = np.vstack([x1, x2])
            _emb, proj, cache = _forward_model(model, views)
            loss, dproj = _nt_xent_loss_and_grad(proj, temperature)
            losses.append(loss)
            emb = cache["emb"]
            h1 = cache["h1"]
            z1 = cache["z1"]
            x = cache["x"]
            dwp = emb.T @ dproj
            dbp = np.sum(dproj, axis=0)
            demb = dproj @ model.wp.T
            dw2 = h1.T @ demb
            db2 = np.sum(demb, axis=0)
            dh1 = demb @ model.w2.T
            dz1 = dh1 * (z1 > 0)
            dw1 = x.T @ dz1
            db1 = np.sum(dz1, axis=0)
            scale = 1.0 / float(len(views))
            model.wp -= lr * dwp * scale
            model.bp -= lr * dbp * scale
            model.w2 -= lr * dw2 * scale
            model.b2 -= lr * db2 * scale
            model.w1 -= lr * dw1 * scale
            model.b1 -= lr * db1 * scale
    model.feature_cols = list(feature_cols)
    model.mean = mean
    model.std = std
    aux = {
        "same_cycle_radius": int(same_cycle_radius),
        "same_cycle_prob": float(same_cycle_prob),
        "pairing_same_cycle_rate": float(same_cycle_hits / max(1, same_cycle_hits + adjacent_hits)),
        "pairing_adjacent_cycle_rate": float(adjacent_hits / max(1, same_cycle_hits + adjacent_hits)),
        "training_rows_used": int(len(work)),
    }
    return model, losses, aux


def _embed(model: ContrastiveModel, df: pd.DataFrame) -> np.ndarray:
    x = _standardize_apply(df[model.feature_cols].to_numpy(dtype=float), model.mean, model.std)
    emb, _proj, _cache = _forward_model(model, x)
    return emb.astype(float)


def _pca_fit(x: np.ndarray, n_components: int) -> Dict[str, np.ndarray]:
    mean, std = _standardize_fit(x)
    xs = _standardize_apply(x, mean, std)
    _u, _s, vt = np.linalg.svd(xs, full_matrices=False)
    comps = vt[: int(n_components)]
    return {"mean": mean, "std": std, "components": comps}


def _pca_transform(model: Dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    return _standardize_apply(x, model["mean"], model["std"]) @ model["components"].T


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


def _prototype_entropy(labels: np.ndarray, groups: Sequence[str], k: int) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    g = np.asarray(list(groups), dtype=object)
    for j in range(k):
        mask = labels == j
        sub = g[mask]
        vals, counts = np.unique(sub, return_counts=True)
        probs = counts / max(1, np.sum(counts))
        entropy = float(-np.sum(probs * np.log2(probs + 1e-12)))
        rows.append({"prototype": int(j), "n_samples": int(np.sum(mask)), "placement_entropy": entropy, "placement_counts": json.dumps(dict(zip(vals.tolist(), counts.astype(int).tolist())))})
    return pd.DataFrame(rows)


def _choose_ds_like_by_prior(train_labels: np.ndarray) -> int:
    vals, counts = np.unique(train_labels, return_counts=True)
    # DS is shorter than SS, so the less frequent latent prototype is declared DS-like.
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


def _eval_trial_predictions(eval_samples: pd.DataFrame, labels: np.ndarray, ds_proto: int, variant: str) -> pd.DataFrame:
    work = eval_samples.copy()
    work[f"{variant}_prototype"] = labels.astype(int)
    work[f"{variant}_ds_like"] = (labels.astype(int) == int(ds_proto)).astype(int)
    rows: List[Dict[str, Any]] = []
    for (record_id, cycle_index), sdf in work.groupby(["record_id", "cycle_index"], observed=False):
        sdf = sdf.sort_values("phase_index")
        dur = float(sdf["cycle_duration_sec"].iloc[0])
        pred_ds = float(sdf[f"{variant}_ds_like"].mean() * dur)
        pred_ss = float((1.0 - sdf[f"{variant}_ds_like"].mean()) * dur)
        gold_ds = float(sdf["gold_cycle_double_support_time_sec"].iloc[0])
        gold_ss = float(sdf["gold_cycle_single_support_time_sec"].iloc[0])
        rows.append(
            {
                "record_id": record_id,
                "cycle_index": int(cycle_index),
                f"{variant}_double_support_time_sec": pred_ds,
                f"{variant}_single_support_time_sec": pred_ss,
                "gold_double_support_time_sec": gold_ds,
                "gold_single_support_time_sec": gold_ss,
            }
        )
    cycle_df = pd.DataFrame(rows)
    return (
        cycle_df.groupby("record_id", observed=False)
        .mean(numeric_only=True)
        .reset_index()
    )


def _add_errors(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    out = df.copy()
    for metric in ["double_support_time_sec", "single_support_time_sec"]:
        rows = [
            error_metrics(p, r)
            for p, r in zip(out[f"{variant}_{metric}"], out[f"gold_{metric}"], strict=False)
        ]
        for key in ["signed_error", "abs_error", "rel_error_pct", "abs_rel_error_pct"]:
            out[f"{variant}_{metric}_{key}"] = [row[key] for row in rows]
    return out


def _aggregate(df: pd.DataFrame, variant: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for metric, name in [("double_support_time_sec", "double_support"), ("single_support_time_sec", "single_support")]:
        out[name] = aggregate_metric_pair(df, f"{variant}_{metric}", f"gold_{metric}", f"{variant}_{metric}")
    return out


def _choose_ds_like_by_oracle_agreement(eval_samples: pd.DataFrame, labels: np.ndarray, variant: str) -> Tuple[int, Dict[str, Any]]:
    best_proto = int(np.unique(labels)[0])
    best_stats: Dict[str, Any] | None = None
    best_key: Tuple[float, float] | None = None
    for proto in np.unique(labels):
        pred_df = _eval_trial_predictions(eval_samples, labels, int(proto), variant)
        pred_df = _add_errors(pred_df, variant)
        stats = _aggregate(pred_df, variant)
        ds = stats["double_support"]
        key = (
            float(ds["median_abs_rel_error_pct"]),
            -float(ds["icc_2_1"]) if np.isfinite(ds["icc_2_1"]) else float("inf"),
        )
        if best_key is None or key < best_key:
            best_key = key
            best_proto = int(proto)
            best_stats = stats
    return best_proto, best_stats or {}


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
        qa = assess_time_series_quality(t, channels["acc_mag"], min_duration_sec=10.0)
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
    return pd.DataFrame(trial_rows), pd.DataFrame(sample_rows), summarize_qa([{"qa_status": r["qa_status"], "qa_reason": r["qa_reason"]} for r in trial_rows])


def _write_summary(out_dir: Path, aggregate: Dict[str, Any]) -> None:
    lines = [
        "# Zero-GT Label-Free Candidate 1 Gait Representation",
        "",
        "## Claim Boundary",
        "",
        "- This is representation evaluation, not DS/SS estimator training.",
        "- WalkRec training uses only main-phone ACC/GYRO.",
        "- DS/SS labels are loaded only after frozen representation artifacts are written.",
        "- Oracle diagnostics are excluded from the headline verdict.",
        "",
        "## Headline",
        "",
        "| variant | DS median abs rel err | DS ICC | SS median abs rel err | SS ICC |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for variant, stats in aggregate["headline"].items():
        ds = stats["double_support"]
        ss = stats["single_support"]
        lines.append(
            f"| {variant} | {ds['median_abs_rel_error_pct']:.2f}% | {ds['icc_2_1']:.3f} | {ss['median_abs_rel_error_pct']:.2f}% | {ss['icc_2_1']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"- minimum viability met: `{str(bool(aggregate['verdict']['minimum_viability_met'])).lower()}`",
            f"- strong claim met: `{str(bool(aggregate['verdict']['strong_claim_met'])).lower()}`",
            f"- best headline variant: `{aggregate['verdict']['best_variant']}`",
            "",
            "## Diagnostics",
            "",
            "- Oracle alignment is written to `diagnostic_oracle_summary.csv` only.",
            "- Stance/swing are not evaluated in this run.",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zero-GT label-free Candidate 1 gait representation.")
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
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--embed-dim", type=int, default=16)
    p.add_argument("--proj-dim", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--n-prototypes", type=int, default=2)
    p.add_argument("--temporal-same-cycle-radius", type=int, default=3)
    p.add_argument("--temporal-same-cycle-prob", type=float, default=0.7)
    p.add_argument("--domain-align-weight", type=float, default=0.2)
    p.add_argument(
        "--variants",
        default="",
        help="Comma-separated variants to run. Empty means all current variants.",
    )
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / "label_free_gait_representation" / f"zero_gt_candidate1_ssl_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    records, audit = _discover_walkrec_records(Path(args.walkrec_root).expanduser().resolve(), int(args.max_walkrec_records))
    if audit["n_forbidden_training_files_opened"] != 0:
        raise RuntimeError("Forbidden GT/foot files were opened in training discovery.")
    (out_dir / "training_data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    cycle_rows: List[Dict[str, Any]] = []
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
        cycle_rows.extend(crows)
        train_sample_rows.extend(srows)

    train_cycles = pd.DataFrame(cycle_rows)
    train_samples = pd.DataFrame(train_sample_rows)
    if train_samples.empty:
        raise RuntimeError("No WalkRec training samples built.")
    train_cycles.to_csv(out_dir / "walkrec_cycle_manifest.csv", index=False)

    rng = np.random.default_rng(int(args.seed))
    models: Dict[str, Any] = {}
    train_embeddings: Dict[str, np.ndarray] = {}
    train_labels: Dict[str, np.ndarray] = {}
    proto_rows: List[pd.DataFrame] = []
    requested_variants = [v.strip() for v in str(args.variants).split(",") if v.strip()]
    selected_variants = requested_variants if requested_variants else list(VARIANTS)

    # Timing-only and PCA/k-means baselines are deterministic frozen representations.
    for variant in [v for v in ["candidate1_timing_only", "pca_kmeans_baseline"] if v in selected_variants]:
        cols = _feature_columns(variant)
        x = train_samples[cols].to_numpy(dtype=float)
        pca = _pca_fit(x, n_components=min(16, x.shape[1]))
        emb = _pca_transform(pca, x)
        centers = _kmeans_fit(emb, int(args.n_prototypes), int(args.seed))
        labels = _kmeans_predict(emb, centers)
        models[variant] = {"type": "pca_kmeans", "feature_cols": cols, "pca": {k: v.tolist() for k, v in pca.items()}, "centers": centers.tolist()}
        train_embeddings[variant] = emb
        train_labels[variant] = labels
        proto_rows.append(_prototype_entropy(labels, train_samples["placement"].tolist(), int(args.n_prototypes)).assign(variant=variant))

    for variant in [
        v
        for v in [
            "raw_cycle_contrastive",
            "raw_cycle_contrastive_domain_invariant",
            "bodyframe_contrastive",
            "candidate1_assisted_contrastive",
        ]
        if v in selected_variants
    ]:
        cols = _feature_columns(variant)
        if variant == "raw_cycle_contrastive_domain_invariant":
            model, losses, aux = _train_contrastive_domain_invariant(
                train_samples,
                cols,
                train_samples["placement"].tolist(),
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                hidden_dim=int(args.hidden_dim),
                embed_dim=int(args.embed_dim),
                proj_dim=int(args.proj_dim),
                lr=float(args.lr),
                temperature=float(args.temperature),
                seed=int(args.seed),
                max_train_samples=int(args.max_train_samples),
                align_weight=float(args.domain_align_weight),
            )
        else:
            model, losses = _train_contrastive(
                train_samples,
                cols,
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
            aux = {"loss_tail_mean": float(np.mean(losses[-50:])) if losses else float("nan")}
        emb = _embed(model, train_samples)
        centers = _kmeans_fit(emb, int(args.n_prototypes), int(args.seed))
        labels = _kmeans_predict(emb, centers)
        models[variant] = {
            "type": "simclr_lite",
            "feature_cols": model.feature_cols,
            "mean": model.mean.tolist(),
            "std": model.std.tolist(),
            "w1": model.w1.tolist(),
            "b1": model.b1.tolist(),
            "w2": model.w2.tolist(),
            "b2": model.b2.tolist(),
            "wp": model.wp.tolist(),
            "bp": model.bp.tolist(),
            "centers": centers.tolist(),
            **aux,
        }
        train_embeddings[variant] = emb
        train_labels[variant] = labels
        proto_rows.append(_prototype_entropy(labels, train_samples["placement"].tolist(), int(args.n_prototypes)).assign(variant=variant))

    temporal_aux: Dict[str, Any] = {}
    if "raw_cycle_temporal_contrastive" in selected_variants:
        cols = _feature_columns("raw_cycle_temporal_contrastive")
        model, losses, aux = _train_temporal_contrastive(
            train_samples,
            cols,
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            hidden_dim=int(args.hidden_dim),
            embed_dim=int(args.embed_dim),
            proj_dim=int(args.proj_dim),
            lr=float(args.lr),
            temperature=float(args.temperature),
            seed=int(args.seed),
            max_train_samples=int(args.max_train_samples),
            same_cycle_radius=int(args.temporal_same_cycle_radius),
            same_cycle_prob=float(args.temporal_same_cycle_prob),
        )
        emb = _embed(model, train_samples)
        centers = _kmeans_fit(emb, int(args.n_prototypes), int(args.seed))
        labels = _kmeans_predict(emb, centers)
        models["raw_cycle_temporal_contrastive"] = {
            "type": "simclr_temporal_lite",
            "feature_cols": model.feature_cols,
            "mean": model.mean.tolist(),
            "std": model.std.tolist(),
            "w1": model.w1.tolist(),
            "b1": model.b1.tolist(),
            "w2": model.w2.tolist(),
            "b2": model.b2.tolist(),
            "wp": model.wp.tolist(),
            "bp": model.bp.tolist(),
            "centers": centers.tolist(),
            "loss_tail_mean": float(np.mean(losses[-50:])) if losses else float("nan"),
            "temporal_positive_config": aux,
        }
        temporal_aux = aux
        train_embeddings["raw_cycle_temporal_contrastive"] = emb
        train_labels["raw_cycle_temporal_contrastive"] = labels
        proto_rows.append(_prototype_entropy(labels, train_samples["placement"].tolist(), int(args.n_prototypes)).assign(variant="raw_cycle_temporal_contrastive"))

    pd.concat(proto_rows, ignore_index=True).to_csv(out_dir / "prototype_summary.csv", index=False)
    rep_rows: List[Dict[str, Any]] = []
    for variant, emb in train_embeddings.items():
        stats = _placement_centroid_stats(emb, train_samples["placement"].tolist())
        rep_rows.append(
            {
                "variant": variant,
                "n_samples": int(len(emb)),
                "placement_centroid_spread": stats["placement_centroid_spread"],
                "placement_pairwise_centroid_dist": stats["placement_pairwise_centroid_dist"],
                "n_groups": int(stats["n_groups"]),
                "loss_tail_mean": float(models[variant].get("loss_tail_mean", float("nan"))),
            }
        )
    pd.DataFrame(rep_rows).to_csv(out_dir / "representation_summary.csv", index=False)
    representation_artifacts = {
        "frozen_before_eval_gold_loaded": True,
        "variants": models,
        "args": vars(args),
        "temporal_positive_aux": temporal_aux,
    }
    (out_dir / "representation_artifacts.json").write_text(json.dumps(representation_artifacts), encoding="utf-8")

    # Evaluation begins only after representation artifacts are frozen on disk.
    eval_trials, eval_samples, eval_qa = _load_eval_samples(Path(args.eval_ground_truth_dir).expanduser().resolve(), args)
    if eval_samples.empty:
        raise RuntimeError("No evaluation samples built.")

    headline_rows: List[Dict[str, Any]] = []
    oracle_rows: List[Dict[str, Any]] = []
    headline_stats: Dict[str, Any] = {}
    oracle_stats: Dict[str, Any] = {}
    sample_state_rows: List[Dict[str, Any]] = []

    for variant in selected_variants:
        if variant in {"candidate1_timing_only", "pca_kmeans_baseline"}:
            cols = models[variant]["feature_cols"]
            pca_model = {k: np.asarray(v, dtype=float) for k, v in models[variant]["pca"].items()}
            emb_eval = _pca_transform(pca_model, eval_samples[cols].to_numpy(dtype=float))
        else:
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
        centers = np.asarray(models[variant]["centers"], dtype=float)
        labels_eval = _kmeans_predict(emb_eval, centers)
        ds_prior = _choose_ds_like_by_prior(train_labels[variant])
        pred_df = _eval_trial_predictions(eval_samples, labels_eval, ds_prior, variant)
        pred_df = _add_errors(pred_df, variant)
        stats = _aggregate(pred_df, variant)
        headline_stats[variant] = stats
        for rec in pred_df.to_dict(orient="records"):
            rec["variant"] = variant
            headline_rows.append(rec)
        sample_state_rows.append(
            {
                "variant": variant,
                "mutual_information_eval_only": _mutual_information_binary(labels_eval, eval_samples["gold_ds_label"].to_numpy(dtype=int)),
                "prototype_ds_prior": int(ds_prior),
                "eval_ds_rate": float(np.mean(eval_samples["gold_ds_label"].to_numpy(dtype=int) == 1)),
            }
        )

        # Diagnostic only: choose prototype assignment using gold agreement.
        best_proto, _ = _choose_ds_like_by_oracle_agreement(eval_samples, labels_eval, variant)
        oracle_df = _eval_trial_predictions(eval_samples, labels_eval, best_proto, variant)
        oracle_df = _add_errors(oracle_df, variant)
        oracle_stats[variant] = _aggregate(oracle_df, variant)
        for rec in oracle_df.to_dict(orient="records"):
            rec["variant"] = variant
            rec["oracle_ds_proto"] = int(best_proto)
            oracle_rows.append(rec)

        for metric in ["double_support", "single_support"]:
            row = {
                "variant": variant,
                "metric": metric,
                **stats[metric],
            }
            headline_rows.append({})  # separator ignored when writing detailed csv? removed below.

    headline_results = pd.DataFrame([r for r in headline_rows if r])
    oracle_results = pd.DataFrame(oracle_rows)
    headline_results.to_csv(out_dir / "eval_per_trial_results.csv", index=False)
    oracle_results.to_csv(out_dir / "diagnostic_oracle_per_trial_results.csv", index=False)
    pd.DataFrame(sample_state_rows).to_csv(out_dir / "eval_sample_state_summary.csv", index=False)

    agreement_rows: List[Dict[str, Any]] = []
    diagnostic_rows: List[Dict[str, Any]] = []
    for variant, stats in headline_stats.items():
        for metric, bundle in stats.items():
            agreement_rows.append({"variant": variant, "metric": metric, **bundle})
    for variant, stats in oracle_stats.items():
        for metric, bundle in stats.items():
            diagnostic_rows.append({"variant": variant, "metric": metric, **bundle})
    pd.DataFrame(agreement_rows).to_csv(out_dir / "headline_agreement_summary.csv", index=False)
    pd.DataFrame(diagnostic_rows).to_csv(out_dir / "diagnostic_oracle_summary.csv", index=False)

    ba_dir = out_dir / "bland_altman_figures"
    ba_dir.mkdir(exist_ok=True)
    for variant in selected_variants:
        sdf = headline_results[headline_results["variant"] == variant]
        if sdf.empty:
            continue
        for metric in ["double_support_time_sec", "single_support_time_sec"]:
            plot_bland_altman(
                sdf[f"{variant}_{metric}"],
                sdf[f"gold_{metric}"],
                ba_dir / f"{variant}_{metric}.png",
                title=f"{variant}: {metric}",
                ylabel="Prediction - gold",
            )

    best_variant = min(
        selected_variants,
        key=lambda v: (
            headline_stats[v]["double_support"]["median_abs_rel_error_pct"],
            -headline_stats[v]["double_support"]["icc_2_1"],
        ),
    )
    best = headline_stats[best_variant]
    verdict = {
        "best_variant": best_variant,
        "minimum_viability_met": bool(
            best["double_support"]["median_abs_rel_error_pct"] <= 25.0
            and best["double_support"]["icc_2_1"] >= 0.40
        ),
        "strong_claim_met": bool(
            best["double_support"]["median_abs_rel_error_pct"] <= 20.0
            and best["single_support"]["median_abs_rel_error_pct"] <= 20.0
            and best["double_support"]["icc_2_1"] >= 0.60
            and best["single_support"]["icc_2_1"] >= 0.60
        ),
    }
    aggregate = {
        "training_data_audit": audit,
        "eval_qa_summary": eval_qa,
        "headline": headline_stats,
        "diagnostic_oracle_artifact": "diagnostic_oracle_summary.csv",
        "verdict": verdict,
        "claim_boundary": "representation evaluation, not DS/SS estimator training",
    }
    (out_dir / "aggregate_results.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    _write_summary(out_dir, aggregate)
    print(out_dir)


if __name__ == "__main__":
    main()
