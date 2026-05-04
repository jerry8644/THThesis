#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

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
    support_level,
)
from src.phase3_event_proxies import bandpass, demean_and_scale  # noqa: E402


ALPHA_GRID = [0.1, 1.0, 10.0, 100.0, 1000.0]
METRIC_SPECS = [
    ("double_support_time_sec", "double_support"),
    ("single_support_time_sec", "single_support"),
]
VARIANTS = ["v1_baseline", "v2_ridge", "oracle_projection"]


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _trial_name_from_per_dataset_dir(per_ds_name: str) -> str:
    parts = per_ds_name.split("__")
    while parts and parts[-1].startswith("Data "):
        parts = parts[:-1]
    return "__".join(parts) if parts else per_ds_name


def _discover_pairs(refined_run: Path, gt_dir: Path) -> List[Tuple[str, Path, Path, Path]]:
    per_ds = refined_run / "per_dataset"
    if not per_ds.is_dir():
        raise FileNotFoundError(f"No per_dataset/ directory found in {refined_run}")
    pairs: List[Tuple[str, Path, Path, Path]] = []
    for ds_dir in sorted(per_ds.iterdir()):
        if not ds_dir.is_dir():
            continue
        events_csv = ds_dir / "events.csv"
        if not events_csv.is_file():
            continue
        trial_name = _trial_name_from_per_dataset_dir(ds_dir.name)
        gt_trial_dir = gt_dir / trial_name
        gt_json = gt_trial_dir / "ground_truth.json"
        raw_csv = gt_trial_dir / "Data 1" / "Raw Data.csv"
        if gt_json.is_file() and raw_csv.is_file():
            pairs.append((trial_name, events_csv, gt_json, raw_csv))
    return pairs


def _load_signal_for_qa(raw_csv: Path) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(raw_csv)
    t = df["Time (s)"].to_numpy(dtype=float)
    t = t - float(t[0])
    if "Absolute acceleration (m/s^2)" in df.columns:
        sig = df["Absolute acceleration (m/s^2)"].to_numpy(dtype=float)
    else:
        ax = df["Linear Acceleration x (m/s^2)"].to_numpy(dtype=float)
        ay = df["Linear Acceleration y (m/s^2)"].to_numpy(dtype=float)
        az = df["Linear Acceleration z (m/s^2)"].to_numpy(dtype=float)
        sig = np.sqrt(ax**2 + ay**2 + az**2)
    return t, sig


def _stable_split(trial_name: str, calibration_fraction: float) -> str:
    if calibration_fraction <= 0:
        return "test"
    digest = hashlib.md5(trial_name.encode("utf-8")).hexdigest()
    score = int(digest[:8], 16) / float(0xFFFFFFFF)
    return "calibration" if score < float(calibration_fraction) else "test"


def _finite_sorted_times(times: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(times), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.array([], dtype=float)
    return np.sort(arr.astype(float))


def _indexed_times(event_times: np.ndarray, idxs: List[int]) -> np.ndarray:
    n = len(event_times)
    vals: List[float] = []
    for idx in idxs:
        ii = int(idx)
        if 0 <= ii < n:
            tt = float(event_times[ii])
            if np.isfinite(tt):
                vals.append(tt)
    return _finite_sorted_times(vals)


def _reconstruct_support_events(
    event_times: np.ndarray,
    event_a_indices: List[int],
    event_b_indices: List[int],
) -> Dict[str, Any]:
    to_raw = _indexed_times(event_times, event_a_indices)
    hs_raw = _indexed_times(event_times, event_b_indices)
    stance_intervals: List[Tuple[float, float]] = []
    swing_intervals: List[Tuple[float, float]] = []

    n_swing = int(min(len(to_raw), len(hs_raw)))
    for i in range(n_swing):
        to_t = float(to_raw[i])
        hs_t = float(hs_raw[i])
        if hs_t > to_t:
            swing_intervals.append((to_t, hs_t))

    n_stance = int(min(len(hs_raw), max(len(to_raw) - 1, 0)))
    for i in range(n_stance):
        hs_t = float(hs_raw[i])
        to_t = float(to_raw[i + 1])
        if to_t > hs_t:
            stance_intervals.append((hs_t, to_t))

    return {
        "hs_times": hs_raw,
        "to_times": to_raw,
        "stance_intervals": stance_intervals,
        "swing_intervals": swing_intervals,
    }


def _stride_windows_from_events(times: np.ndarray) -> List[Tuple[float, float]]:
    x = _finite_sorted_times(times)
    windows: List[Tuple[float, float]] = []
    if x.size < 3:
        return windows
    for i in range(int(x.size) - 2):
        a = float(x[i])
        b = float(x[i + 2])
        if np.isfinite(a) and np.isfinite(b) and b > a:
            windows.append((a, b))
    return windows


def _interval_union_duration(intervals: List[Tuple[float, float]], start: float, end: float) -> float:
    clipped: List[Tuple[float, float]] = []
    for a, b in intervals:
        aa = max(float(start), float(a))
        bb = min(float(end), float(b))
        if bb > aa:
            clipped.append((aa, bb))
    if not clipped:
        return 0.0
    clipped.sort()
    merged: List[List[float]] = [[clipped[0][0], clipped[0][1]]]
    for a, b in clipped[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return float(sum(b - a for a, b in merged))


def _interval_overlap_duration(
    left_intervals: List[Tuple[float, float]],
    right_intervals: List[Tuple[float, float]],
    start: float,
    end: float,
) -> float:
    total = 0.0
    for la, lb in left_intervals:
        aa = max(float(start), float(la))
        bb = min(float(end), float(lb))
        if bb <= aa:
            continue
        for ra, rb in right_intervals:
            cc = max(aa, float(ra))
            dd = min(bb, float(rb), float(end))
            if dd > cc:
                total += float(dd - cc)
    return total


def _support_stats_for_window(
    start: float,
    end: float,
    left_stance: List[Tuple[float, float]],
    right_stance: List[Tuple[float, float]],
) -> Dict[str, float]:
    dur = float(end - start)
    if dur <= 0:
        return {
            "duration_sec": float("nan"),
            "double_support_time_sec": float("nan"),
            "single_support_time_sec": float("nan"),
            "double_support_fraction": float("nan"),
            "single_support_fraction": float("nan"),
        }
    left_dur = _interval_union_duration(left_stance, start, end)
    right_dur = _interval_union_duration(right_stance, start, end)
    ds_dur = _interval_overlap_duration(left_stance, right_stance, start, end)
    ss_dur = max(0.0, left_dur + right_dur - 2.0 * ds_dur)
    ds_frac = float(ds_dur / dur) if dur > 0 else float("nan")
    ss_frac = float(1.0 - ds_frac) if np.isfinite(ds_frac) else float("nan")
    return {
        "duration_sec": dur,
        "double_support_time_sec": float(ds_dur),
        "single_support_time_sec": float(ss_dur),
        "double_support_fraction": ds_frac,
        "single_support_fraction": ss_frac,
    }


def _support_stats_for_windows(
    stride_windows: List[Tuple[float, float]],
    left_stance: List[Tuple[float, float]],
    right_stance: List[Tuple[float, float]],
) -> Dict[str, float]:
    rows = [_support_stats_for_window(start, end, left_stance, right_stance) for start, end in stride_windows]
    rows = [row for row in rows if np.isfinite(float(row["duration_sec"]))]
    if not rows:
        return {
            "n_stride_windows": 0,
            "mean_stride_time_sec": float("nan"),
            "double_support_time_sec": float("nan"),
            "single_support_time_sec": float("nan"),
            "double_support_fraction": float("nan"),
            "single_support_fraction": float("nan"),
        }
    durations = np.asarray([row["duration_sec"] for row in rows], dtype=float)
    ds_times = np.asarray([row["double_support_time_sec"] for row in rows], dtype=float)
    ss_times = np.asarray([row["single_support_time_sec"] for row in rows], dtype=float)
    total_dur = float(np.sum(durations))
    total_ds = float(np.sum(ds_times))
    return {
        "n_stride_windows": int(len(rows)),
        "mean_stride_time_sec": float(np.mean(durations)),
        "double_support_time_sec": float(np.mean(ds_times)),
        "single_support_time_sec": float(np.mean(ss_times)),
        "double_support_fraction": float(total_ds / total_dur) if total_dur > 0 else float("nan"),
        "single_support_fraction": float(1.0 - (total_ds / total_dur)) if total_dur > 0 else float("nan"),
    }


def _candidate_stride_metrics(pred_times: np.ndarray) -> Dict[str, float]:
    x = _finite_sorted_times(pred_times)
    if x.size < 3:
        return {
            "candidate_n_events": int(x.size),
            "candidate_step_time_sec": float("nan"),
            "candidate_stride_time_sec": float("nan"),
            "candidate_n_stride_windows": 0,
        }
    step = np.diff(x)
    stride = x[2:] - x[:-2]
    return {
        "candidate_n_events": int(x.size),
        "candidate_step_time_sec": float(np.median(step)) if step.size else float("nan"),
        "candidate_stride_time_sec": float(np.median(stride)) if stride.size else float("nan"),
        "candidate_n_stride_windows": int(max(0, x.size - 2)),
    }


def _extract_cycle_waveform_features(
    t: np.ndarray,
    bp_sig: np.ndarray,
    start: float,
    end: float,
    n_bins: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    grid_t = np.linspace(float(start), float(end), int(n_bins), dtype=float)
    wave = np.interp(grid_t, t, bp_sig).astype(float)
    deriv = np.diff(wave, prepend=wave[0]).astype(float)
    mask = (t >= float(start)) & (t <= float(end))
    seg = bp_sig[mask]
    if seg.size == 0:
        seg = wave
    rms = float(np.sqrt(np.mean(np.square(seg.astype(float))))) if seg.size else float("nan")
    return wave, deriv, rms


def _evaluate_trial(
    trial_name: str,
    events_csv: Path,
    gt_json: Path,
    raw_csv: Path,
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    t, sig = _load_signal_for_qa(raw_csv)
    qa = assess_time_series_quality(
        t,
        sig,
        min_duration_sec=float(args.qa_min_duration_sec),
        max_missing_ratio=float(args.qa_max_missing_ratio),
        max_gap_sec=float(args.qa_max_gap_sec),
        resample_sampling_cv=float(args.qa_resample_sampling_cv),
        max_sampling_cv=float(args.qa_max_sampling_cv),
        max_abnormal_ratio=float(args.qa_max_abnormal_ratio),
    )

    with open(gt_json, "r", encoding="utf-8") as f:
        gt = json.load(f)
    ev_df = pd.read_csv(events_csv)
    pred_times = ev_df["event_time_sec"].to_numpy(dtype=float) if "event_time_sec" in ev_df.columns else np.array([], dtype=float)

    left_support = _reconstruct_support_events(t, gt.get("left_hs_indices", []), gt.get("left_to_indices", []))
    right_support = _reconstruct_support_events(t, gt.get("right_hs_indices", []), gt.get("right_to_indices", []))
    left_stance = left_support["stance_intervals"]
    right_stance = right_support["stance_intervals"]
    gold_hs_times = _finite_sorted_times(list(left_support["hs_times"]) + list(right_support["hs_times"]))
    gold_stride_windows = _stride_windows_from_events(gold_hs_times)
    candidate_stride_windows = _stride_windows_from_events(pred_times)

    gold_stats = _support_stats_for_windows(gold_stride_windows, left_stance, right_stance)
    projected_stats = _support_stats_for_windows(candidate_stride_windows, left_stance, right_stance)
    cand_stride = _candidate_stride_metrics(pred_times)

    row: Dict[str, Any] = {
        "trial": trial_name,
        "qa_status": qa.status,
        "qa_reason": qa.reason,
        "qa_resampled": False,
        "qa_resample_recommended": bool(qa.resampled),
        "qa_missing_ratio": qa.missing_ratio,
        "qa_duration_sec": qa.duration_sec,
        "qa_sampling_rate_hz": qa.sampling_rate_hz,
        "qa_sampling_cv": qa.sampling_cv,
        "qa_max_gap_sec": qa.max_gap_sec,
        "qa_abnormal_ratio": qa.abnormal_ratio,
        "left_stance_intervals": int(len(left_stance)),
        "right_stance_intervals": int(len(right_stance)),
        "left_hs_reconstructed": int(len(left_support["hs_times"])),
        "right_hs_reconstructed": int(len(right_support["hs_times"])),
        "gold_n_stride_windows": gold_stats["n_stride_windows"],
        "candidate_proj_n_stride_windows": projected_stats["n_stride_windows"],
        **cand_stride,
        "gold_stride_time_sec": gold_stats["mean_stride_time_sec"],
        "gold_double_support_time_sec": gold_stats["double_support_time_sec"],
        "gold_single_support_time_sec": gold_stats["single_support_time_sec"],
        "gold_double_support_fraction": gold_stats["double_support_fraction"],
        "gold_single_support_fraction": gold_stats["single_support_fraction"],
        "candidate_projected_double_support_fraction": projected_stats["double_support_fraction"],
        "candidate_projected_single_support_fraction": projected_stats["single_support_fraction"],
    }

    cycle_rows: List[Dict[str, Any]] = []
    if qa.status != "pass" or candidate_stride_windows == [] or not np.isfinite(float(qa.sampling_rate_hz)):
        row["candidate_valid_cycle_count"] = 0
        return row, cycle_rows

    fs = float(qa.sampling_rate_hz)
    try:
        bp_sig = bandpass(demean_and_scale(sig), fs, float(args.band_low), float(args.band_high))
    except Exception:
        row["candidate_valid_cycle_count"] = 0
        return row, cycle_rows

    for cycle_index, (start, end) in enumerate(candidate_stride_windows):
        support = _support_stats_for_window(start, end, left_stance, right_stance)
        ds_frac = float(support["double_support_fraction"])
        ss_frac = float(support["single_support_fraction"])
        dur = float(support["duration_sec"])
        if not np.isfinite(dur) or dur <= 0:
            continue
        if not np.isfinite(ds_frac) or not np.isfinite(ss_frac):
            continue
        if ds_frac < 0.0 or ds_frac > 1.0 or ss_frac < 0.0 or ss_frac > 1.0:
            continue
        if abs((ds_frac + ss_frac) - 1.0) > 0.05:
            continue
        wave, deriv, rms = _extract_cycle_waveform_features(t, bp_sig, start, end, int(args.n_phase_bins))
        cycle_row: Dict[str, Any] = {
            "trial": trial_name,
            "cycle_index": int(cycle_index),
            "candidate_cycle_start_sec": float(start),
            "candidate_cycle_end_sec": float(end),
            "candidate_cycle_duration_sec": dur,
            "candidate_cycle_rms": rms,
            "gold_cycle_ds_fraction": ds_frac,
            "gold_cycle_ss_fraction": ss_frac,
            "gold_cycle_ds_time_sec": float(support["double_support_time_sec"]),
            "gold_cycle_ss_time_sec": float(support["single_support_time_sec"]),
        }
        for i, v in enumerate(wave.tolist()):
            cycle_row[f"wave_bin_{i:02d}"] = float(v)
        for i, v in enumerate(deriv.tolist()):
            cycle_row[f"deriv_bin_{i:02d}"] = float(v)
        cycle_rows.append(cycle_row)

    row["candidate_valid_cycle_count"] = int(len(cycle_rows))
    return row, cycle_rows


def _build_speed_bins(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[float]]:
    out = df.copy()
    stride_key = pd.to_numeric(out["candidate_stride_time_sec"], errors="coerce")
    if int(np.sum(np.isfinite(stride_key))) < 3:
        raise RuntimeError("Not enough finite candidate stride times to compute speed bins.")
    labels = ["fast_like", "mid_like", "slow_like"]
    out["speed_bin"], bins = pd.qcut(stride_key, 3, labels=labels, retbins=True, duplicates="drop")
    observed_bins = [str(x) for x in pd.Series(out["speed_bin"]).dropna().unique().tolist()]
    if len(observed_bins) != 3:
        raise RuntimeError(f"Expected 3 populated speed bins, got {observed_bins}")
    return out, [float(x) for x in bins]


def _fit_standardizer(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    std = np.where(np.isfinite(std) & (std > 0), std, 1.0)
    return mean.astype(float), std.astype(float)


def _apply_standardizer(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(float)


def _fit_ridge_closed_form(x: np.ndarray, y: np.ndarray, alpha: float) -> Tuple[np.ndarray, float]:
    xtx = x.T @ x
    reg = float(alpha) * np.eye(x.shape[1], dtype=float)
    coef = np.linalg.solve(xtx + reg, x.T @ y)
    intercept = float(np.mean(y))
    return coef.astype(float), intercept


def _predict_ridge(x: np.ndarray, coef: np.ndarray, intercept: float) -> np.ndarray:
    return (x @ coef + float(intercept)).astype(float)


def _feature_columns(df_cycles: pd.DataFrame) -> List[str]:
    wave_cols = sorted([c for c in df_cycles.columns if c.startswith("wave_bin_")])
    deriv_cols = sorted([c for c in df_cycles.columns if c.startswith("deriv_bin_")])
    return wave_cols + deriv_cols + ["candidate_cycle_duration_sec", "candidate_cycle_rms"]


def _select_alpha(df_calib: pd.DataFrame, feature_cols: List[str]) -> Dict[str, Any]:
    trials = sorted(df_calib["trial"].dropna().astype(str).unique().tolist())
    rows: List[Dict[str, Any]] = []
    best_alpha = None
    best_score = None
    for alpha in ALPHA_GRID:
        fold_errors: List[float] = []
        fold_rows: List[Dict[str, Any]] = []
        for heldout in trials:
            train_df = df_calib[df_calib["trial"] != heldout].copy()
            val_df = df_calib[df_calib["trial"] == heldout].copy()
            if train_df.empty or val_df.empty:
                continue
            x_train = train_df[feature_cols].to_numpy(dtype=float)
            y_train = train_df["gold_cycle_ds_fraction"].to_numpy(dtype=float)
            x_val = val_df[feature_cols].to_numpy(dtype=float)
            y_val = val_df["gold_cycle_ds_fraction"].to_numpy(dtype=float)
            mean, std = _fit_standardizer(x_train)
            x_train_std = _apply_standardizer(x_train, mean, std)
            x_val_std = _apply_standardizer(x_val, mean, std)
            y_train_centered = y_train - float(np.mean(y_train))
            coef, intercept = _fit_ridge_closed_form(x_train_std, y_train_centered, float(alpha))
            pred = np.clip(_predict_ridge(x_val_std, coef, intercept), 0.0, 1.0)
            abs_err = np.abs(pred - y_val)
            fold_mae = float(np.median(abs_err)) if abs_err.size else float("nan")
            if np.isfinite(fold_mae):
                fold_errors.append(fold_mae)
            fold_rows.append(
                {
                    "heldout_trial": heldout,
                    "n_train_cycles": int(len(train_df)),
                    "n_val_cycles": int(len(val_df)),
                    "median_abs_error": fold_mae,
                }
            )
        score = float(np.median(fold_errors)) if fold_errors else float("nan")
        rows.append(
            {
                "alpha": float(alpha),
                "median_abs_error_cv": score,
                "folds": fold_rows,
            }
        )
        if np.isfinite(score) and (best_score is None or score < best_score or (score == best_score and float(alpha) < float(best_alpha))):
            best_score = score
            best_alpha = float(alpha)
    if best_alpha is None:
        raise RuntimeError("Could not select a ridge alpha from calibration cycles.")
    return {
        "alpha_grid": [float(a) for a in ALPHA_GRID],
        "rows": rows,
        "selected_alpha": float(best_alpha),
        "selected_score": float(best_score),
    }


def _metric_bundle(df: pd.DataFrame, pred_col: str, ref_col: str, err_prefix: str) -> Dict[str, Any]:
    bundle = aggregate_metric_pair(df, pred_col, ref_col, err_prefix)
    bundle["support_level"] = support_level(bundle["median_abs_rel_error_pct"], bundle["icc_2_1"])
    return bundle


def _write_agreement_summary(out_dir: Path, all_bundles: Dict[str, Dict[str, Dict[str, Any]]]) -> None:
    rows: List[Dict[str, Any]] = []
    for variant, bundle in all_bundles.items():
        for metric_name, stats in bundle.items():
            rows.append(
                {
                    "variant": variant,
                    "metric": metric_name,
                    "median_abs_rel_error_pct": stats["median_abs_rel_error_pct"],
                    "iqr_abs_rel_error_pct": stats["iqr_abs_rel_error_pct"],
                    "median_abs_error": stats["median_abs_error"],
                    "mean_signed_error": stats["mean_signed_error"],
                    "pearson_corr": stats["pearson_corr"],
                    "icc_2_1": stats["icc_2_1"],
                    "ba_bias": stats["ba_bias"],
                    "ba_loa_lower": stats["ba_loa_lower"],
                    "ba_loa_upper": stats["ba_loa_upper"],
                    "support_level": stats["support_level"],
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "agreement_summary.csv", index=False)


def _write_icc_summary(out_dir: Path, all_bundles: Dict[str, Dict[str, Dict[str, Any]]]) -> None:
    rows: List[Dict[str, Any]] = []
    for variant, bundle in all_bundles.items():
        for metric_name, stats in bundle.items():
            rows.append(
                {
                    "variant": variant,
                    "metric": metric_name,
                    "icc_2_1": stats["icc_2_1"],
                    "pearson_corr": stats["pearson_corr"],
                    "support_level": stats["support_level"],
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "icc_summary.csv", index=False)


def _write_bland_altman_figures(out_dir: Path, df_test: pd.DataFrame) -> None:
    ba_root = out_dir / "bland_altman_figures"
    ba_root.mkdir(parents=True, exist_ok=True)
    for variant in VARIANTS:
        for metric_col, metric_name in METRIC_SPECS:
            pred_col = f"{variant}_pred_{metric_col}"
            gold_col = f"gold_{metric_col}"
            plot_bland_altman(
                df_test[pred_col],
                df_test[gold_col],
                ba_root / f"{variant}_{metric_name}.png",
                title=f"{variant}: {metric_name}",
                ylabel="Prediction - reference",
            )


def _variant_verdict(bundle: Dict[str, Dict[str, Any]]) -> str:
    levels = [bundle[name]["support_level"] for _metric_col, name in METRIC_SPECS]
    if all(level == "supported" for level in levels):
        return "supported by current evidence"
    if all(level in {"supported", "partially supported"} for level in levels) and any(level == "supported" for level in levels):
        return "partially supported"
    return "not supported"


def _format_metric_block(lines: List[str], heading: str, stats: Dict[str, Any]) -> None:
    lines.extend(
        [
            f"### {heading}",
            f"- median abs relative error: `{stats['median_abs_rel_error_pct']:.2f}%`",
            f"- IQR abs relative error: `{stats['iqr_abs_rel_error_pct']:.2f}%`",
            f"- mean signed error: `{stats['mean_signed_error']:.4f}`",
            f"- Pearson correlation: `{stats['pearson_corr']:.3f}`",
            f"- ICC(2,1): `{stats['icc_2_1']:.3f}`",
            f"- Bland-Altman bias: `{stats['ba_bias']:.4f}`",
            f"- support level: `{stats['support_level']}`",
            "",
        ]
    )


def _write_summary(
    out_dir: Path,
    args: argparse.Namespace,
    qa_summary: Dict[str, int],
    trial_counts: Dict[str, int],
    speed_bins: List[float],
    template_df: pd.DataFrame,
    model_selection: Dict[str, Any],
    all_bundles: Dict[str, Dict[str, Dict[str, Any]]],
) -> None:
    baseline_ds = all_bundles["v1_baseline"]["double_support"]
    v2_ds = all_bundles["v2_ridge"]["double_support"]
    baseline_ss = all_bundles["v1_baseline"]["single_support"]
    v2_ss = all_bundles["v2_ridge"]["single_support"]
    ds_improved = (
        v2_ds["median_abs_rel_error_pct"] < baseline_ds["median_abs_rel_error_pct"]
        and v2_ds["icc_2_1"] > baseline_ds["icc_2_1"]
    )
    ss_regressed = (
        v2_ss["median_abs_rel_error_pct"] > baseline_ss["median_abs_rel_error_pct"]
        and v2_ss["icc_2_1"] < baseline_ss["icc_2_1"]
    )

    lines: List[str] = [
        "# Candidate 1 Support Parameter Evaluation V2",
        "",
        "## Gold Reference Definition",
        "",
        f"- refined_run: `{args.refined_run}`",
        f"- ground_truth_dir: `{args.ground_truth_dir}`",
        "- source per-foot event pairs are reconstructed as `TO -> HS` from the original dataset plots/metadata order.",
        "- gold stance intervals are reconstructed as `HS[i] -> TO[i+1]` for each foot.",
        "- gold double support is the overlap duration of left/right stance within each gold stride window.",
        "- gold single support is the exactly-one-foot stance duration within each gold stride window.",
        "- gold stride windows are defined from reconstructed combined `HS` times using every-other event (`HS[i] -> HS[i+2]`).",
        "",
        "## Cycle-Level Feature Model",
        "",
        f"- calibration_fraction: `{float(args.calibration_fraction):.2f}`",
        f"- QA-retained trials: `{qa_summary['n_retained_tests']}` / `{qa_summary['n_total_tests']}`",
        f"- valid-cycle trials after QA: `{trial_counts['n_trials_with_valid_cycles']}`",
        f"- valid test trials in headline comparison: `{trial_counts['n_test_trials_with_valid_cycles']}`",
        f"- phase bins per cycle: `{int(args.n_phase_bins)}`",
        f"- bandpass_hz: `{float(args.band_low):.1f}-{float(args.band_high):.1f}`",
        f"- ridge alpha grid: `{[float(x) for x in ALPHA_GRID]}`",
        f"- selected alpha: `{float(model_selection['selected_alpha']):.1f}`",
        f"- selected calibration CV median abs error: `{float(model_selection['selected_score']):.4f}`",
        f"- speed bin edges (candidate stride sec): `{[round(x, 4) for x in speed_bins]}`",
        "",
        "| speed_bin | n_trials | mean_ds_fraction | mean_ss_fraction |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in template_df.to_dict(orient="records"):
        lines.append(
            f"| {row['speed_bin']} | {int(row['n_trials'])} | {float(row['mean_ds_fraction']):.4f} | {float(row['mean_ss_fraction']):.4f} |"
        )
    lines.extend(["", "## Baseline vs V2 Comparison", ""])
    for variant in VARIANTS:
        lines.append(f"### {variant}")
        lines.append(f"- verdict: `{_variant_verdict(all_bundles[variant])}`")
        lines.append("")
        for _metric_col, metric_name in METRIC_SPECS:
            _format_metric_block(lines, metric_name, all_bundles[variant][metric_name])

    lines.extend(
        [
            "## Error Summary",
            "",
            f"- DS primary improvement check passed: `{str(bool(ds_improved)).lower()}`",
            f"- SS material regression observed: `{str(bool(ss_regressed)).lower()}`",
            f"- baseline DS median abs relative error: `{baseline_ds['median_abs_rel_error_pct']:.2f}%`",
            f"- v2 DS median abs relative error: `{v2_ds['median_abs_rel_error_pct']:.2f}%`",
            f"- baseline DS ICC(2,1): `{baseline_ds['icc_2_1']:.3f}`",
            f"- v2 DS ICC(2,1): `{v2_ds['icc_2_1']:.3f}`",
            "- `oracle_projection` is a diagnostic ceiling only and is not deployable.",
            "",
            "## Interpretation",
            "",
            "- `v1_baseline` reproduces the current speed-bin constant-template approach inside the same script and same split.",
            "- `v2_ridge` preserves candidate-cycle structure by predicting cycle-level DS fraction from normalized waveform features instead of assigning one constant fraction per speed bin.",
            "- A positive result here supports richer phase-to-support mapping sufficiency, not canonical HS/TO equivalence.",
            "- Single support remains total exactly-one-foot stance per stride, not side-specific single support.",
            "",
            "## Not Yet Evaluated",
            "",
            "- `stance time`",
            "- `swing time`",
            "",
            "These remain deferred because v2 is still a `DS/SS-only` validation step.",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Candidate 1 support recovery using a cycle-level ridge mapping.")
    p.add_argument(
        "--refined-run",
        default=str(REPO_ROOT / "results/phase3/phase3_candidate1_refined_public_apply_20260408_global_mainline"),
    )
    p.add_argument(
        "--ground-truth-dir",
        default=str(REPO_ROOT / "data/public_datasets/clinical_gait/converted"),
    )
    p.add_argument("--calibration-fraction", type=float, default=0.20)
    p.add_argument("--qa-min-duration-sec", type=float, default=10.0)
    p.add_argument("--qa-max-missing-ratio", type=float, default=0.02)
    p.add_argument("--qa-max-gap-sec", type=float, default=0.50)
    p.add_argument("--qa-resample-sampling-cv", type=float, default=0.05)
    p.add_argument("--qa-max-sampling-cv", type=float, default=0.10)
    p.add_argument("--qa-max-abnormal-ratio", type=float, default=0.02)
    p.add_argument("--band-low", type=float, default=0.6)
    p.add_argument("--band-high", type=float, default=3.0)
    p.add_argument("--n-phase-bins", type=int, default=24)
    p.add_argument(
        "--output-dir",
        default="",
        help="Default: results/phase3/phase3_candidate1_support_parameter_eval_v2_<tag>",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    refined_run = Path(args.refined_run).expanduser().resolve()
    gt_dir = Path(args.ground_truth_dir).expanduser().resolve()
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / f"phase3_candidate1_support_parameter_eval_v2_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = _discover_pairs(refined_run, gt_dir)
    trial_rows: List[Dict[str, Any]] = []
    cycle_rows: List[Dict[str, Any]] = []
    for trial_name, events_csv, gt_json, raw_csv in pairs:
        trial_row, one_cycle_rows = _evaluate_trial(trial_name, events_csv, gt_json, raw_csv, args)
        trial_rows.append(trial_row)
        cycle_rows.extend(one_cycle_rows)
    trial_df = pd.DataFrame(trial_rows).sort_values("trial").reset_index(drop=True)
    if trial_df.empty:
        raise FileNotFoundError(f"No matched refined/ground-truth pairs found for {refined_run}")

    trial_df["split"] = [_stable_split(str(trial), float(args.calibration_fraction)) for trial in trial_df["trial"]]
    retained_trials = trial_df[trial_df["qa_status"] == "pass"].copy()
    if retained_trials.empty:
        raise RuntimeError("All trials failed QA; nothing to evaluate.")

    cycle_df = pd.DataFrame(cycle_rows)
    if cycle_df.empty:
        raise RuntimeError("No valid candidate cycles available after feature extraction.")
    cycle_df["split"] = cycle_df["trial"].map(dict(zip(trial_df["trial"], trial_df["split"], strict=False)))
    cycle_df["qa_status"] = cycle_df["trial"].map(dict(zip(trial_df["trial"], trial_df["qa_status"], strict=False)))
    retained_cycles = cycle_df[cycle_df["qa_status"] == "pass"].copy()
    if retained_cycles.empty:
        raise RuntimeError("No valid cycles remain after QA filtering.")

    retained_trials, speed_bins = _build_speed_bins(retained_trials)
    speed_bin_map = dict(zip(retained_trials["trial"], retained_trials["speed_bin"], strict=False))
    cycle_df["speed_bin"] = cycle_df["trial"].map(speed_bin_map)
    retained_cycles["speed_bin"] = retained_cycles["trial"].map(speed_bin_map)

    calibration_trials = retained_trials[retained_trials["split"] == "calibration"].copy()
    test_trials = retained_trials[retained_trials["split"] == "test"].copy()
    if calibration_trials.empty or test_trials.empty:
        raise RuntimeError("Need non-empty calibration and test trial sets.")

    template_df = (
        calibration_trials.groupby("speed_bin", observed=False)["candidate_projected_double_support_fraction"]
        .agg(["count", "mean"])
        .reset_index()
        .rename(columns={"count": "n_trials", "mean": "mean_ds_fraction"})
    )
    template_df["mean_ss_fraction"] = 1.0 - template_df["mean_ds_fraction"].astype(float)
    template_df.to_csv(out_dir / "template_summary.csv", index=False)
    template_map = {
        str(row["speed_bin"]): {
            "mean_ds_fraction": float(row["mean_ds_fraction"]),
            "mean_ss_fraction": float(row["mean_ss_fraction"]),
        }
        for row in template_df.to_dict(orient="records")
    }
    missing_bins = sorted(set(["fast_like", "mid_like", "slow_like"]) - set(template_map))
    if missing_bins:
        raise RuntimeError(f"Calibration trials do not cover all speed bins: {missing_bins}")

    feature_cols = _feature_columns(retained_cycles)
    feature_schema = {
        "n_phase_bins": int(args.n_phase_bins),
        "feature_columns": feature_cols,
        "wave_columns": [c for c in feature_cols if c.startswith("wave_bin_")],
        "derivative_columns": [c for c in feature_cols if c.startswith("deriv_bin_")],
        "scalar_columns": ["candidate_cycle_duration_sec", "candidate_cycle_rms"],
    }
    (out_dir / "feature_schema.json").write_text(json.dumps(feature_schema, indent=2), encoding="utf-8")

    calib_cycles = retained_cycles[retained_cycles["split"] == "calibration"].copy()
    test_cycles = retained_cycles[retained_cycles["split"] == "test"].copy()
    if calib_cycles.empty or test_cycles.empty:
        raise RuntimeError("Need non-empty calibration and test cycle sets.")

    model_selection = _select_alpha(calib_cycles, feature_cols)
    x_calib = calib_cycles[feature_cols].to_numpy(dtype=float)
    y_calib = calib_cycles["gold_cycle_ds_fraction"].to_numpy(dtype=float)
    scaler_mean, scaler_std = _fit_standardizer(x_calib)
    y_calib_centered = y_calib - float(np.mean(y_calib))
    coef, intercept = _fit_ridge_closed_form(
        _apply_standardizer(x_calib, scaler_mean, scaler_std),
        y_calib_centered,
        float(model_selection["selected_alpha"]),
    )

    x_all = retained_cycles[feature_cols].to_numpy(dtype=float)
    pred_cycle_ds = np.clip(_predict_ridge(_apply_standardizer(x_all, scaler_mean, scaler_std), coef, intercept), 0.0, 1.0)
    retained_cycles = retained_cycles.copy()
    retained_cycles["v2_ridge_pred_cycle_ds_fraction"] = pred_cycle_ds
    retained_cycles["v2_ridge_pred_cycle_ss_fraction"] = 1.0 - retained_cycles["v2_ridge_pred_cycle_ds_fraction"]
    retained_cycles["v2_ridge_pred_cycle_ds_time_sec"] = retained_cycles["v2_ridge_pred_cycle_ds_fraction"] * retained_cycles["candidate_cycle_duration_sec"]
    retained_cycles["v2_ridge_pred_cycle_ss_time_sec"] = retained_cycles["v2_ridge_pred_cycle_ss_fraction"] * retained_cycles["candidate_cycle_duration_sec"]

    retained_cycles["oracle_projection_pred_cycle_ds_fraction"] = retained_cycles["gold_cycle_ds_fraction"]
    retained_cycles["oracle_projection_pred_cycle_ss_fraction"] = 1.0 - retained_cycles["oracle_projection_pred_cycle_ds_fraction"]
    retained_cycles["oracle_projection_pred_cycle_ds_time_sec"] = retained_cycles["gold_cycle_ds_time_sec"]
    retained_cycles["oracle_projection_pred_cycle_ss_time_sec"] = retained_cycles["gold_cycle_ss_time_sec"]

    retained_cycles["template_ds_fraction"] = retained_cycles["speed_bin"].map({k: v["mean_ds_fraction"] for k, v in template_map.items()})
    retained_cycles["template_ss_fraction"] = retained_cycles["speed_bin"].map({k: v["mean_ss_fraction"] for k, v in template_map.items()})
    retained_cycles["v1_baseline_pred_cycle_ds_fraction"] = retained_cycles["template_ds_fraction"].astype(float)
    retained_cycles["v1_baseline_pred_cycle_ss_fraction"] = retained_cycles["template_ss_fraction"].astype(float)
    retained_cycles["v1_baseline_pred_cycle_ds_time_sec"] = retained_cycles["v1_baseline_pred_cycle_ds_fraction"] * retained_cycles["candidate_cycle_duration_sec"]
    retained_cycles["v1_baseline_pred_cycle_ss_time_sec"] = retained_cycles["v1_baseline_pred_cycle_ss_fraction"] * retained_cycles["candidate_cycle_duration_sec"]

    per_cycle_cols = [
        "trial",
        "split",
        "speed_bin",
        "cycle_index",
        "candidate_cycle_start_sec",
        "candidate_cycle_end_sec",
        "candidate_cycle_duration_sec",
        "candidate_cycle_rms",
        "gold_cycle_ds_fraction",
        "gold_cycle_ss_fraction",
        "gold_cycle_ds_time_sec",
        "gold_cycle_ss_time_sec",
    ] + feature_cols + [
        "template_ds_fraction",
        "template_ss_fraction",
        "v1_baseline_pred_cycle_ds_fraction",
        "v1_baseline_pred_cycle_ss_fraction",
        "v1_baseline_pred_cycle_ds_time_sec",
        "v1_baseline_pred_cycle_ss_time_sec",
        "v2_ridge_pred_cycle_ds_fraction",
        "v2_ridge_pred_cycle_ss_fraction",
        "v2_ridge_pred_cycle_ds_time_sec",
        "v2_ridge_pred_cycle_ss_time_sec",
        "oracle_projection_pred_cycle_ds_fraction",
        "oracle_projection_pred_cycle_ss_fraction",
        "oracle_projection_pred_cycle_ds_time_sec",
        "oracle_projection_pred_cycle_ss_time_sec",
    ]
    retained_cycles[per_cycle_cols].sort_values(["trial", "cycle_index"]).to_csv(out_dir / "per_cycle_results.csv", index=False)

    cycle_trial_agg = (
        retained_cycles.groupby("trial", observed=False)
        .agg(
            valid_cycle_count=("cycle_index", "count"),
            cycle_mean_duration_sec=("candidate_cycle_duration_sec", "mean"),
            baseline_pred_double_support_time_sec=("v1_baseline_pred_cycle_ds_time_sec", "mean"),
            baseline_pred_single_support_time_sec=("v1_baseline_pred_cycle_ss_time_sec", "mean"),
            v2_pred_double_support_time_sec=("v2_ridge_pred_cycle_ds_time_sec", "mean"),
            v2_pred_single_support_time_sec=("v2_ridge_pred_cycle_ss_time_sec", "mean"),
            oracle_pred_double_support_time_sec=("oracle_projection_pred_cycle_ds_time_sec", "mean"),
            oracle_pred_single_support_time_sec=("oracle_projection_pred_cycle_ss_time_sec", "mean"),
            v2_pred_mean_ds_fraction=("v2_ridge_pred_cycle_ds_fraction", "mean"),
            oracle_mean_ds_fraction=("oracle_projection_pred_cycle_ds_fraction", "mean"),
        )
        .reset_index()
    )

    merged = retained_trials.merge(cycle_trial_agg, on="trial", how="left").sort_values("trial").reset_index(drop=True)
    if merged["valid_cycle_count"].isna().any():
        no_cycle = merged[merged["valid_cycle_count"].isna()]["trial"].tolist()
        raise RuntimeError(f"Some QA-pass trials have no valid cycles: {no_cycle[:5]}")

    merged["template_ds_fraction"] = pd.to_numeric(
        merged["speed_bin"].map({k: v["mean_ds_fraction"] for k, v in template_map.items()}),
        errors="coerce",
    )
    merged["template_ss_fraction"] = pd.to_numeric(
        merged["speed_bin"].map({k: v["mean_ss_fraction"] for k, v in template_map.items()}),
        errors="coerce",
    )
    merged["v1_baseline_pred_double_support_time_sec"] = merged["template_ds_fraction"].astype(float) * merged["candidate_stride_time_sec"].astype(float)
    merged["v1_baseline_pred_single_support_time_sec"] = merged["template_ss_fraction"].astype(float) * merged["candidate_stride_time_sec"].astype(float)
    merged["v1_baseline_pred_ds_plus_ss_sec"] = (
        merged["v1_baseline_pred_double_support_time_sec"] + merged["v1_baseline_pred_single_support_time_sec"]
    )
    merged["v2_ridge_pred_double_support_time_sec"] = merged["v2_pred_double_support_time_sec"]
    merged["v2_ridge_pred_single_support_time_sec"] = merged["v2_pred_single_support_time_sec"]
    merged["v2_ridge_pred_ds_plus_ss_sec"] = (
        merged["v2_ridge_pred_double_support_time_sec"] + merged["v2_ridge_pred_single_support_time_sec"]
    )
    merged["oracle_projection_pred_double_support_time_sec"] = merged["oracle_pred_double_support_time_sec"]
    merged["oracle_projection_pred_single_support_time_sec"] = merged["oracle_pred_single_support_time_sec"]
    merged["oracle_projection_pred_ds_plus_ss_sec"] = (
        merged["oracle_projection_pred_double_support_time_sec"] + merged["oracle_projection_pred_single_support_time_sec"]
    )

    for variant in VARIANTS:
        for metric_col, _metric_name in METRIC_SPECS:
            pred_col = f"{variant}_pred_{metric_col}"
            gold_col = f"gold_{metric_col}"
            metrics_rows = [
                error_metrics(pred, gold)
                for pred, gold in zip(merged[pred_col].tolist(), merged[gold_col].tolist(), strict=False)
            ]
            for mk in ["signed_error", "abs_error", "rel_error_pct", "abs_rel_error_pct"]:
                merged[f"{variant}_{metric_col}_{mk}"] = [row[mk] for row in metrics_rows]

    merged.to_csv(out_dir / "per_trial_results.csv", index=False)

    qa_summary = summarize_qa(trial_df.to_dict(orient="records"))
    qa_summary["n_trials_with_valid_cycles"] = int(merged["valid_cycle_count"].notna().sum())
    qa_summary["n_test_trials_with_valid_cycles"] = int(np.sum(merged["split"] == "test"))
    (out_dir / "qa_summary.json").write_text(json.dumps(qa_summary, indent=2), encoding="utf-8")

    df_test = merged[merged["split"] == "test"].copy()
    if df_test.empty:
        raise RuntimeError("No test trials available after cycle aggregation.")

    all_bundles: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for variant in VARIANTS:
        bundle: Dict[str, Dict[str, Any]] = {}
        for metric_col, metric_name in METRIC_SPECS:
            bundle[metric_name] = _metric_bundle(
                df_test,
                pred_col=f"{variant}_pred_{metric_col}",
                ref_col=f"gold_{metric_col}",
                err_prefix=f"{variant}_{metric_col}",
            )
        all_bundles[variant] = bundle

    _write_agreement_summary(out_dir, all_bundles)
    _write_icc_summary(out_dir, all_bundles)
    _write_bland_altman_figures(out_dir, df_test)

    model_selection_out = {
        "alpha_grid": model_selection["alpha_grid"],
        "selected_alpha": model_selection["selected_alpha"],
        "selected_score": model_selection["selected_score"],
        "calibration_trial_count": int(calibration_trials.shape[0]),
        "calibration_cycle_count": int(calib_cycles.shape[0]),
        "feature_count": int(len(feature_cols)),
        "feature_scaler_mean": scaler_mean.tolist(),
        "feature_scaler_std": scaler_std.tolist(),
        "ridge_intercept": float(intercept),
        "ridge_coefficients": coef.tolist(),
        "rows": model_selection["rows"],
    }
    (out_dir / "model_selection.json").write_text(json.dumps(model_selection_out, indent=2), encoding="utf-8")

    trial_counts = {
        "n_trials_with_valid_cycles": int(merged["valid_cycle_count"].notna().sum()),
        "n_test_trials_with_valid_cycles": int(np.sum(merged["split"] == "test")),
    }
    _write_summary(out_dir, args, qa_summary, trial_counts, speed_bins, template_df, model_selection, all_bundles)

    aggregate = {
        "candidate": "derivative_phase_magnitude_refined",
        "refined_run": str(refined_run),
        "ground_truth_dir": str(gt_dir),
        "qa_summary": qa_summary,
        "calibration_fraction": float(args.calibration_fraction),
        "n_phase_bins": int(args.n_phase_bins),
        "bandpass_hz": [float(args.band_low), float(args.band_high)],
        "n_trials_all": int(trial_df.shape[0]),
        "n_trials_retained": int(retained_trials.shape[0]),
        "n_trials_calibration": int(calibration_trials.shape[0]),
        "n_trials_test": int(df_test.shape[0]),
        "n_cycles_retained": int(retained_cycles.shape[0]),
        "n_cycles_calibration": int(calib_cycles.shape[0]),
        "n_cycles_test": int(test_cycles.shape[0]),
        "speed_bin_edges_sec": [float(x) for x in speed_bins],
        "template_summary": template_df.to_dict(orient="records"),
        "model_selection": {
            "alpha_grid": model_selection["alpha_grid"],
            "selected_alpha": model_selection["selected_alpha"],
            "selected_score": model_selection["selected_score"],
        },
        "test_eval": all_bundles,
        "variant_verdicts": {variant: _variant_verdict(bundle) for variant, bundle in all_bundles.items()},
    }
    (out_dir / "aggregate_results.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
