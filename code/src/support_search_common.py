from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.phase3_eval_utils import (
    aggregate_metric_pair,
    assess_time_series_quality,
    error_metrics,
    plot_bland_altman,
    summarize_qa,
    support_level,
)
from src.phase3_event_proxies import bandpass, demean_and_scale


METRIC_SPECS_DS_SS = [
    ("double_support_time_sec", "double_support"),
    ("single_support_time_sec", "single_support"),
]
METRIC_SPECS_WITH_PHASE = [
    ("double_support_time_sec", "double_support"),
    ("single_support_time_sec", "single_support"),
    ("mean_stance_time_sec", "mean_stance"),
    ("mean_swing_time_sec", "mean_swing"),
]


@dataclass(frozen=True)
class SearchBuildResult:
    trial_df: pd.DataFrame
    cycle_df: pd.DataFrame
    sample_df: pd.DataFrame


def trial_name_from_per_dataset_dir(per_ds_name: str) -> str:
    parts = per_ds_name.split("__")
    while parts and parts[-1].startswith("Data "):
        parts = parts[:-1]
    return "__".join(parts) if parts else per_ds_name


def discover_pairs(refined_run: Path, gt_dir: Path) -> List[Tuple[str, Path, Path, Path]]:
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
        trial_name = trial_name_from_per_dataset_dir(ds_dir.name)
        gt_trial_dir = gt_dir / trial_name
        gt_json = gt_trial_dir / "ground_truth.json"
        raw_csv = gt_trial_dir / "Data 1" / "Raw Data.csv"
        if gt_json.is_file() and raw_csv.is_file():
            pairs.append((trial_name, events_csv, gt_json, raw_csv))
    return pairs


def load_signal_for_qa(raw_csv: Path) -> Tuple[np.ndarray, np.ndarray]:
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


def stable_split(trial_name: str, calibration_fraction: float) -> str:
    if calibration_fraction <= 0:
        return "test"
    digest = hashlib.md5(trial_name.encode("utf-8")).hexdigest()
    score = int(digest[:8], 16) / float(0xFFFFFFFF)
    return "calibration" if score < float(calibration_fraction) else "test"


def finite_sorted_times(times: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(times), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.array([], dtype=float)
    return np.sort(arr.astype(float))


def indexed_times(event_times: np.ndarray, idxs: List[int]) -> np.ndarray:
    n = len(event_times)
    vals: List[float] = []
    for idx in idxs:
        ii = int(idx)
        if 0 <= ii < n:
            tt = float(event_times[ii])
            if np.isfinite(tt):
                vals.append(tt)
    return finite_sorted_times(vals)


def reconstruct_support_events(
    event_times: np.ndarray,
    event_a_indices: List[int],
    event_b_indices: List[int],
) -> Dict[str, Any]:
    to_raw = indexed_times(event_times, event_a_indices)
    hs_raw = indexed_times(event_times, event_b_indices)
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


def stride_windows_from_events(times: np.ndarray, window_mode: str = "sliding") -> List[Tuple[int, float, float]]:
    x = finite_sorted_times(times)
    windows: List[Tuple[int, float, float]] = []
    if x.size < 3:
        return windows
    if window_mode == "sliding":
        starts = range(int(x.size) - 2)
    elif window_mode == "even":
        starts = range(0, int(x.size) - 2, 2)
    elif window_mode == "odd":
        starts = range(1, int(x.size) - 2, 2)
    else:
        raise ValueError(f"Unsupported window_mode: {window_mode}")
    for i in starts:
        a = float(x[i])
        b = float(x[i + 2])
        if np.isfinite(a) and np.isfinite(b) and b > a:
            windows.append((int(i), a, b))
    return windows


def interval_union_duration(intervals: List[Tuple[float, float]], start: float, end: float) -> float:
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


def interval_overlap_duration(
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


def support_stats_for_window(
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
    left_dur = interval_union_duration(left_stance, start, end)
    right_dur = interval_union_duration(right_stance, start, end)
    ds_dur = interval_overlap_duration(left_stance, right_stance, start, end)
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


def support_stats_for_windows(
    stride_windows: List[Tuple[int, float, float]],
    left_stance: List[Tuple[float, float]],
    right_stance: List[Tuple[float, float]],
) -> Dict[str, float]:
    rows = [support_stats_for_window(start, end, left_stance, right_stance) for _idx, start, end in stride_windows]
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


def candidate_stride_metrics(pred_times: np.ndarray) -> Dict[str, float]:
    x = finite_sorted_times(pred_times)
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


def build_speed_bins(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[float]]:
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


def derive_mean_phase_metrics(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    out = df.copy()
    out[f"{prefix}mean_swing_time_sec"] = 0.5 * out[f"{prefix}single_support_time_sec"].astype(float)
    out[f"{prefix}mean_stance_time_sec"] = (
        out[f"{prefix}double_support_time_sec"].astype(float) + out[f"{prefix}mean_swing_time_sec"].astype(float)
    )
    return out


def extract_cycle_waveform_features(
    t: np.ndarray,
    bp_sig: np.ndarray,
    start: float,
    end: float,
    n_bins: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    phase = np.linspace(0.0, 1.0, int(n_bins), dtype=float)
    grid_t = float(start) + phase * float(end - start)
    wave = np.interp(grid_t, t, bp_sig).astype(float)
    deriv = np.gradient(wave, phase)
    deriv2 = np.gradient(deriv, phase)
    mask = (t >= float(start)) & (t <= float(end))
    seg = bp_sig[mask]
    if seg.size == 0:
        seg = wave
    rms = float(np.sqrt(np.mean(np.square(seg.astype(float))))) if seg.size else float("nan")
    return phase, wave, deriv.astype(float), deriv2.astype(float), rms


def support_flags_on_grid(
    grid_t: np.ndarray,
    left_stance: List[Tuple[float, float]],
    right_stance: List[Tuple[float, float]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    left = np.zeros(len(grid_t), dtype=int)
    right = np.zeros(len(grid_t), dtype=int)
    for i, tt in enumerate(grid_t.astype(float)):
        left[i] = int(any(float(a) <= tt < float(b) for a, b in left_stance))
        right[i] = int(any(float(a) <= tt < float(b) for a, b in right_stance))
    ds = ((left == 1) & (right == 1)).astype(int)
    ss = ((left + right) == 1).astype(int)
    return left, right, ds, ss


def ordered_cycle_state_labels(ds: np.ndarray, ss: np.ndarray) -> np.ndarray:
    n = int(len(ds))
    labels = np.full(n, -1, dtype=int)
    idxs = np.arange(n, dtype=int)
    ds_idxs = idxs[ds.astype(bool)]
    ss_idxs = idxs[ss.astype(bool)]
    if ds_idxs.size == 0:
        labels[ss.astype(bool)] = np.where(idxs[ss.astype(bool)] < n / 2.0, 1, 3)
        return labels
    if ds_idxs.size == n:
        labels[:] = np.where(idxs < n / 2.0, 0, 2)
        return labels

    ds_gap = np.where(np.diff(ds_idxs) > 1)[0]
    if ds_gap.size == 0:
        split_ds = float(np.median(ds_idxs))
        labels[ds.astype(bool)] = np.where(idxs[ds.astype(bool)] <= split_ds, 0, 2)
    else:
        cut = int(ds_gap[0])
        first_ds = ds_idxs[: cut + 1]
        second_ds = ds_idxs[cut + 1 :]
        labels[first_ds] = 0
        labels[second_ds] = 2

    remaining_ss = ss.astype(bool) & (labels == -1)
    ss_idxs = idxs[remaining_ss]
    if ss_idxs.size > 0:
        ss_gap = np.where(np.diff(ss_idxs) > 1)[0]
        if ss_gap.size == 0:
            split_ss = float(np.median(ss_idxs))
            labels[remaining_ss] = np.where(idxs[remaining_ss] <= split_ss, 1, 3)
        else:
            cut = int(ss_gap[0])
            first_ss = ss_idxs[: cut + 1]
            second_ss = ss_idxs[cut + 1 :]
            labels[first_ss] = 1
            labels[second_ss] = 3

    for i in range(n):
        if labels[i] >= 0:
            continue
        if i == 0:
            labels[i] = 1
        else:
            labels[i] = labels[i - 1]
    return labels


def fit_standardizer(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    std = np.where(np.isfinite(std) & (std > 0), std, 1.0)
    return mean.astype(float), std.astype(float)


def apply_standardizer(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(float)


def fit_ridge_closed_form(x: np.ndarray, y: np.ndarray, alpha: float) -> Tuple[np.ndarray, float]:
    y_mean = float(np.mean(y))
    y_centered = y.astype(float) - y_mean
    xtx = x.T @ x
    reg = float(alpha) * np.eye(x.shape[1], dtype=float)
    coef = np.linalg.solve(xtx + reg, x.T @ y_centered)
    intercept = y_mean
    return coef.astype(float), float(intercept)


def predict_ridge(x: np.ndarray, coef: np.ndarray, intercept: float) -> np.ndarray:
    return (x @ coef + float(intercept)).astype(float)


def aggregate_variant_metrics(
    df: pd.DataFrame,
    variant_prefix: str,
    metric_specs: Sequence[Tuple[str, str]],
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for metric_col, metric_name in metric_specs:
        bundle = aggregate_metric_pair(
            df,
            pred_col=f"{variant_prefix}{metric_col}",
            ref_col=f"gold_{metric_col}",
            err_prefix=f"{variant_prefix}{metric_col}",
        )
        bundle["support_level"] = support_level(bundle["median_abs_rel_error_pct"], bundle["icc_2_1"])
        out[metric_name] = bundle
    return out


def add_variant_error_columns(
    df: pd.DataFrame,
    variant_prefix: str,
    metric_specs: Sequence[Tuple[str, str]],
) -> pd.DataFrame:
    out = df.copy()
    for metric_col, _metric_name in metric_specs:
        pred_col = f"{variant_prefix}{metric_col}"
        gold_col = f"gold_{metric_col}"
        metrics_rows = [
            error_metrics(pred, gold)
            for pred, gold in zip(out[pred_col].tolist(), out[gold_col].tolist(), strict=False)
        ]
        for mk in ["signed_error", "abs_error", "rel_error_pct", "abs_rel_error_pct"]:
            out[f"{variant_prefix}{metric_col}_{mk}"] = [row[mk] for row in metrics_rows]
    return out


def bundle_verdict(bundle: Dict[str, Dict[str, Any]], metric_names: Sequence[str]) -> str:
    levels = [bundle[name]["support_level"] for name in metric_names]
    if all(level == "supported" for level in levels):
        return "supported by current evidence"
    if all(level in {"supported", "partially supported"} for level in levels) and any(
        level == "supported" for level in levels
    ):
        return "partially supported"
    return "not supported"


def speed_bin_summary(
    df_test: pd.DataFrame,
    variant_prefix: str,
    metric_specs: Sequence[Tuple[str, str]],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for speed_bin, sdf in df_test.groupby("speed_bin", observed=False):
        for metric_col, metric_name in metric_specs:
            bundle = aggregate_metric_pair(
                sdf,
                pred_col=f"{variant_prefix}{metric_col}",
                ref_col=f"gold_{metric_col}",
                err_prefix=f"{variant_prefix}{metric_col}",
            )
            rows.append(
                {
                    "speed_bin": str(speed_bin),
                    "metric": metric_name,
                    "n_trials": int(bundle["n_trials"]),
                    "median_abs_rel_error_pct": bundle["median_abs_rel_error_pct"],
                    "icc_2_1": bundle["icc_2_1"],
                    "pearson_corr": bundle["pearson_corr"],
                }
            )
    return pd.DataFrame(rows)


def write_bland_altman_figures(
    out_dir: Path,
    df_test: pd.DataFrame,
    variant_prefix: str,
    metric_specs: Sequence[Tuple[str, str]],
) -> None:
    ba_root = out_dir / "bland_altman_figures"
    ba_root.mkdir(parents=True, exist_ok=True)
    stem = variant_prefix.rstrip("_")
    for metric_col, metric_name in metric_specs:
        plot_bland_altman(
            df_test[f"{variant_prefix}{metric_col}"],
            df_test[f"gold_{metric_col}"],
            ba_root / f"{stem}_{metric_name}.png",
            title=f"{stem}: {metric_name}",
            ylabel="Prediction - reference",
        )


def build_support_dataset(
    refined_run: Path,
    gt_dir: Path,
    *,
    qa_min_duration_sec: float,
    qa_max_missing_ratio: float,
    qa_max_gap_sec: float,
    qa_resample_sampling_cv: float,
    qa_max_sampling_cv: float,
    qa_max_abnormal_ratio: float,
    band_low: float,
    band_high: float,
    cycle_phase_bins: int,
    sample_phase_bins: int,
    window_mode: str,
) -> SearchBuildResult:
    pairs = discover_pairs(refined_run, gt_dir)
    trial_rows: List[Dict[str, Any]] = []
    cycle_rows: List[Dict[str, Any]] = []
    sample_rows: List[Dict[str, Any]] = []

    for trial_name, events_csv, gt_json, raw_csv in pairs:
        t, sig = load_signal_for_qa(raw_csv)
        qa = assess_time_series_quality(
            t,
            sig,
            min_duration_sec=float(qa_min_duration_sec),
            max_missing_ratio=float(qa_max_missing_ratio),
            max_gap_sec=float(qa_max_gap_sec),
            resample_sampling_cv=float(qa_resample_sampling_cv),
            max_sampling_cv=float(qa_max_sampling_cv),
            max_abnormal_ratio=float(qa_max_abnormal_ratio),
        )

        with open(gt_json, "r", encoding="utf-8") as f:
            gt = json.load(f)
        ev_df = pd.read_csv(events_csv)
        pred_times = ev_df["event_time_sec"].to_numpy(dtype=float) if "event_time_sec" in ev_df.columns else np.array([], dtype=float)

        left_support = reconstruct_support_events(t, gt.get("left_hs_indices", []), gt.get("left_to_indices", []))
        right_support = reconstruct_support_events(t, gt.get("right_hs_indices", []), gt.get("right_to_indices", []))
        left_stance = left_support["stance_intervals"]
        right_stance = right_support["stance_intervals"]
        gold_hs_times = finite_sorted_times(list(left_support["hs_times"]) + list(right_support["hs_times"]))
        gold_stride_windows = stride_windows_from_events(gold_hs_times, window_mode=window_mode)
        candidate_stride_windows = stride_windows_from_events(pred_times, window_mode=window_mode)

        gold_stats = support_stats_for_windows(gold_stride_windows, left_stance, right_stance)
        projected_stats = support_stats_for_windows(candidate_stride_windows, left_stance, right_stance)
        cand_stride = candidate_stride_metrics(pred_times)

        trial_row: Dict[str, Any] = {
            "trial": trial_name,
            "window_mode": window_mode,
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
            "candidate_projected_double_support_time_sec": projected_stats["double_support_time_sec"],
            "candidate_projected_single_support_time_sec": projected_stats["single_support_time_sec"],
            "candidate_projected_double_support_fraction": projected_stats["double_support_fraction"],
            "candidate_projected_single_support_fraction": projected_stats["single_support_fraction"],
        }
        trial_row = derive_mean_phase_metrics(pd.DataFrame([trial_row]), "gold_").iloc[0].to_dict()
        trial_row = derive_mean_phase_metrics(pd.DataFrame([trial_row]), "candidate_projected_").iloc[0].to_dict()
        trial_rows.append(trial_row)

        if qa.status != "pass" or not np.isfinite(float(qa.sampling_rate_hz)) or len(candidate_stride_windows) == 0:
            continue
        try:
            bp_sig = bandpass(demean_and_scale(sig), float(qa.sampling_rate_hz), float(band_low), float(band_high))
        except Exception:
            continue

        for cycle_index, (_start_idx, start, end) in enumerate(candidate_stride_windows):
            support = support_stats_for_window(start, end, left_stance, right_stance)
            dur = float(support["duration_sec"])
            ds_frac = float(support["double_support_fraction"])
            ss_frac = float(support["single_support_fraction"])
            if not np.isfinite(dur) or dur <= 0:
                continue
            if not np.isfinite(ds_frac) or not np.isfinite(ss_frac):
                continue
            if ds_frac < 0.0 or ds_frac > 1.0 or ss_frac < 0.0 or ss_frac > 1.0:
                continue
            if abs((ds_frac + ss_frac) - 1.0) > 0.05:
                continue

            phase_c, wave_c, deriv_c, deriv2_c, cycle_rms = extract_cycle_waveform_features(
                t,
                bp_sig,
                start,
                end,
                int(cycle_phase_bins),
            )
            cycle_row: Dict[str, Any] = {
                "trial": trial_name,
                "window_mode": window_mode,
                "cycle_index": int(cycle_index),
                "candidate_cycle_start_sec": float(start),
                "candidate_cycle_end_sec": float(end),
                "candidate_cycle_duration_sec": dur,
                "candidate_cycle_rms": cycle_rms,
                "gold_cycle_ds_fraction": ds_frac,
                "gold_cycle_ss_fraction": ss_frac,
                "gold_cycle_ds_time_sec": float(support["double_support_time_sec"]),
                "gold_cycle_ss_time_sec": float(support["single_support_time_sec"]),
                "gold_cycle_mean_swing_time_sec": 0.5 * float(support["single_support_time_sec"]),
                "gold_cycle_mean_stance_time_sec": float(support["double_support_time_sec"]) + 0.5 * float(support["single_support_time_sec"]),
            }
            for i, v in enumerate(wave_c.tolist()):
                cycle_row[f"wave_bin_{i:02d}"] = float(v)
            for i, v in enumerate(deriv_c.tolist()):
                cycle_row[f"deriv_bin_{i:02d}"] = float(v)
            cycle_rows.append(cycle_row)

            if int(sample_phase_bins) > 0:
                phase_s, wave_s, deriv_s, deriv2_s, sample_rms = extract_cycle_waveform_features(
                    t,
                    bp_sig,
                    start,
                    end,
                    int(sample_phase_bins),
                )
                grid_t = float(start) + phase_s * float(end - start)
                left_on, right_on, ds_label, ss_label = support_flags_on_grid(grid_t, left_stance, right_stance)
                state4 = ordered_cycle_state_labels(ds_label, ss_label)
                for i in range(len(phase_s)):
                    sample_rows.append(
                        {
                            "trial": trial_name,
                            "window_mode": window_mode,
                            "cycle_index": int(cycle_index),
                            "phase_index": int(i),
                            "phase": float(phase_s[i]),
                            "candidate_cycle_start_sec": float(start),
                            "candidate_cycle_end_sec": float(end),
                            "candidate_cycle_duration_sec": dur,
                            "candidate_cycle_rms": sample_rms,
                            "wave": float(wave_s[i]),
                            "deriv": float(deriv_s[i]),
                            "deriv2": float(deriv2_s[i]),
                            "gold_left_on": int(left_on[i]),
                            "gold_right_on": int(right_on[i]),
                            "gold_ds_label": int(ds_label[i]),
                            "gold_ss_label": int(ss_label[i]),
                            "gold_state4_label": int(state4[i]),
                        }
                    )

    trial_df = pd.DataFrame(trial_rows).sort_values("trial").reset_index(drop=True)
    cycle_df = pd.DataFrame(cycle_rows).sort_values(["trial", "cycle_index"]).reset_index(drop=True) if cycle_rows else pd.DataFrame()
    sample_df = pd.DataFrame(sample_rows).sort_values(["trial", "cycle_index", "phase_index"]).reset_index(drop=True) if sample_rows else pd.DataFrame()
    return SearchBuildResult(trial_df=trial_df, cycle_df=cycle_df, sample_df=sample_df)
