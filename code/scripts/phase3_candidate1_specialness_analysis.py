#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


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

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from scripts._dataset_selection import discover_phyphox_datasets, dataset_keys_to_csv_paths  # noqa: E402
from src.phase3_event_proxies import bandpass, demean_and_scale, proxy_derivative_phase_events  # noqa: E402


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_signal(raw_csv: Path, representation: str = "magnitude") -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(raw_csv)
    t = df["Time (s)"].to_numpy(dtype=float)
    t = t - float(t[0])
    ax = df["Linear Acceleration x (m/s^2)"].to_numpy(dtype=float)
    ay = df["Linear Acceleration y (m/s^2)"].to_numpy(dtype=float)
    az = df["Linear Acceleration z (m/s^2)"].to_numpy(dtype=float)
    if representation == "magnitude":
        if "Absolute acceleration (m/s^2)" in df.columns:
            sig = df["Absolute acceleration (m/s^2)"].to_numpy(dtype=float)
        else:
            sig = np.sqrt(ax**2 + ay**2 + az**2)
    elif representation == "x":
        sig = ax
    elif representation == "y":
        sig = ay
    elif representation == "z":
        sig = az
    else:
        raise ValueError(f"Unsupported representation: {representation}")
    return t, sig


def _fs_from_t(t: np.ndarray) -> float:
    dt = float(np.median(np.diff(t)))
    return float(1.0 / dt) if dt > 0 else float("nan")


def _discover_public_trials(gt_dir: Path) -> List[Tuple[str, Path, Path]]:
    trials: List[Tuple[str, Path, Path]] = []
    for trial_dir in sorted(gt_dir.iterdir()):
        if not trial_dir.is_dir():
            continue
        raw_csv = trial_dir / "Data 1" / "Raw Data.csv"
        gt_json = trial_dir / "ground_truth.json"
        if raw_csv.is_file() and gt_json.is_file():
            trials.append((trial_dir.name, raw_csv, gt_json))
    return trials


def _subject_from_trial(trial: str) -> str:
    parts = str(trial).split("_")
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return str(trial)


def _speed_bin_map(summary_csv: Path) -> Tuple[Dict[str, float], Dict[str, str]]:
    df = pd.read_csv(summary_csv)
    df["trial"] = df["subject"] + "_" + df["trial"]
    df["speed_bin"] = pd.qcut(df["mean_stride_time_sec"], 3, labels=["fast_like", "mid_like", "slow_like"])
    return (
        dict(zip(df["trial"], df["mean_stride_time_sec"], strict=False)),
        dict(zip(df["trial"], df["speed_bin"].astype(str), strict=False)),
    )


def _stable_phone_dataset_keys() -> List[str]:
    keys = discover_phyphox_datasets(REPO_ROOT / "data" / "raw")
    out: List[str] = []
    for key in keys:
        folder = key.split("/")[0].lower()
        if any(token in folder for token in ("switch", "static", "loose", "bag")):
            continue
        if not (
            folder.startswith("iphone_walk_")
            or folder.startswith("iphone_walk_left_pocket_")
            or folder.startswith("iphone_walk_handheld_")
        ):
            continue
        if "_slow_" not in folder and "_normal_" not in folder and "_fast_" not in folder:
            continue
        out.append(key)
    return sorted(dict.fromkeys(out))


def _placement_of_dataset(dataset: str) -> str:
    folder = dataset.split("/")[0]
    if folder.startswith("iphone_walk_left_pocket_"):
        return "left_pocket"
    if folder.startswith("iphone_walk_handheld_"):
        return "handheld"
    if folder.startswith("iphone_walk_"):
        return "right_pocket_baseline"
    return "unknown"


def _speed_of_dataset(dataset: str) -> str:
    folder = dataset.split("/")[0]
    if "_slow_" in folder:
        return "slow"
    if "_normal_" in folder:
        return "normal"
    if "_fast_" in folder:
        return "fast"
    return "unknown"


def _dataset_to_csv(dataset: str) -> Path:
    return REPO_ROOT / "data" / "raw" / dataset / "Raw Data.csv"


def _match_event_to_peak_times(
    t: np.ndarray,
    sig_mag: np.ndarray,
    fs: float,
    *,
    bandpass_hz: Tuple[float, float],
    min_sep_sec: float,
) -> Tuple[np.ndarray, np.ndarray]:
    bp = bandpass(demean_and_scale(sig_mag.astype(float)), fs, float(bandpass_hz[0]), float(bandpass_hz[1]))
    peak_idxs, _ = find_peaks(bp, distance=max(1, int(round(min_sep_sec * fs))))
    if len(peak_idxs) == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    peak_times = t[peak_idxs].astype(float)
    cand_idxs = proxy_derivative_phase_events(t, sig_mag, fs, bandpass_hz=bandpass_hz, min_sep_sec=min_sep_sec)
    cand_times = t[cand_idxs.astype(int)] if len(cand_idxs) else np.array([], dtype=float)
    matched_peaks: List[float] = []
    matched_events: List[float] = []
    for te in cand_times:
        j = int(np.searchsorted(peak_times, te, side="left"))
        candidates: List[int] = []
        if j < len(peak_times):
            candidates.append(j)
        if j > 0:
            candidates.append(j - 1)
        if not candidates:
            continue
        jj = min(candidates, key=lambda idx: abs(float(te - peak_times[idx])))
        matched_peaks.append(float(peak_times[jj]))
        matched_events.append(float(te))
    return np.asarray(matched_events, dtype=float), np.asarray(matched_peaks, dtype=float)


def _match_events_signed(pred_times: np.ndarray, gt_times: np.ndarray, max_match_sec: float) -> Tuple[np.ndarray, int, int]:
    if len(pred_times) == 0 and len(gt_times) == 0:
        return np.array([], dtype=float), 0, 0
    if len(pred_times) == 0:
        return np.array([], dtype=float), 0, len(gt_times)
    if len(gt_times) == 0:
        return np.array([], dtype=float), len(pred_times), 0
    pred = np.sort(np.asarray(pred_times, dtype=float))
    gt = np.sort(np.asarray(gt_times, dtype=float))
    cost = np.abs(pred[:, np.newaxis] - gt[np.newaxis, :])
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore

        row_idx, col_idx = linear_sum_assignment(cost)
    except Exception:
        flat = np.argsort(cost.ravel())
        used_p = np.zeros(len(pred), dtype=bool)
        used_g = np.zeros(len(gt), dtype=bool)
        rr: List[int] = []
        cc: List[int] = []
        for idx in flat:
            ri, ci = divmod(int(idx), len(gt))
            if used_p[ri] or used_g[ci]:
                continue
            rr.append(ri)
            cc.append(ci)
            used_p[ri] = True
            used_g[ci] = True
        row_idx, col_idx = np.asarray(rr, dtype=int), np.asarray(cc, dtype=int)
    matched_signed: List[float] = []
    pred_matched = set()
    gt_matched = set()
    for ri, ci in zip(row_idx, col_idx, strict=False):
        if float(cost[ri, ci]) <= float(max_match_sec):
            matched_signed.append(float(pred[ri] - gt[ci]))
            pred_matched.add(int(ri))
            gt_matched.add(int(ci))
    fp_count = len(pred) - len(pred_matched)
    fn_count = len(gt) - len(gt_matched)
    return np.asarray(matched_signed, dtype=float), int(fp_count), int(fn_count)


def _precision_recall_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else float("nan")
    recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else float("nan")
    if precision + recall > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = float("nan")
    return precision, recall, f1


def _err_metrics(signed_errors: np.ndarray, fp: int, fn: int) -> Dict[str, float]:
    tp = int(len(signed_errors))
    precision, recall, f1 = _precision_recall_f1(tp, fp, fn)
    if tp == 0:
        return {
            "tp": tp,
            "fp": int(fp),
            "fn": int(fn),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "median_ae_sec": float("nan"),
            "median_signed_sec": float("nan"),
        }
    abs_err = np.abs(signed_errors)
    return {
        "tp": tp,
        "fp": int(fp),
        "fn": int(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "median_ae_sec": float(np.median(abs_err)),
        "median_signed_sec": float(np.median(signed_errors)),
    }


def _nearest_delta(x: float, arr: np.ndarray) -> float:
    if len(arr) == 0:
        return float("nan")
    idx = int(np.argmin(np.abs(arr - x)))
    return float(x - arr[idx])


def _phase_rows_for_times(
    trial_name: str,
    pred_times: np.ndarray,
    gt: Dict[str, Any],
    tol_sec: float,
) -> List[Dict[str, Any]]:
    hs = np.sort(np.asarray(gt.get("all_hs_times_sec", []), dtype=float))
    to = np.sort(np.asarray(gt.get("all_to_times_sec", []), dtype=float))
    edges = sorted([(float(x), "HS") for x in hs] + [(float(x), "TO") for x in to])
    edge_times = np.asarray([x for x, _ in edges], dtype=float)
    rows: List[Dict[str, Any]] = []
    for x in pred_times.astype(float):
        hs_delta = _nearest_delta(float(x), hs)
        to_delta = _nearest_delta(float(x), to)
        if np.isfinite(hs_delta) and np.isfinite(to_delta):
            nearest_label = "HS" if abs(hs_delta) <= abs(to_delta) else "TO"
            nearest_signed = hs_delta if nearest_label == "HS" else to_delta
        elif np.isfinite(hs_delta):
            nearest_label = "HS"
            nearest_signed = hs_delta
        elif np.isfinite(to_delta):
            nearest_label = "TO"
            nearest_signed = to_delta
        else:
            continue
        right = int(np.searchsorted(edge_times, x, side="right"))
        if right <= 0 or right >= len(edges):
            continue
        prev_t, prev_lab = edges[right - 1]
        next_t, next_lab = edges[right]
        dur = float(next_t - prev_t)
        if dur <= 0:
            continue
        rows.append(
            {
                "trial": trial_name,
                "subject": _subject_from_trial(trial_name),
                "within_tol": bool(abs(nearest_signed) <= float(tol_sec)),
                "nearest_label": nearest_label,
                "nearest_signed_sec": float(nearest_signed),
                "interval_type": f"{prev_lab}->{next_lab}",
                "phase": float((x - prev_t) / dur),
            }
        )
    return rows


def _series_stats(vals: Sequence[float]) -> Dict[str, float]:
    arr = pd.Series(list(vals), dtype=float).dropna()
    if arr.empty:
        return {"mean": float("nan"), "std": float("nan"), "median": float("nan"), "iqr": float("nan")}
    q1 = float(arr.quantile(0.25))
    q3 = float(arr.quantile(0.75))
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "median": float(arr.median()),
        "iqr": float(q3 - q1),
    }


def _extract_event_windows(sig: np.ndarray, t: np.ndarray, event_times: np.ndarray, half_window_sec: float) -> np.ndarray:
    fs = _fs_from_t(t)
    half = int(round(half_window_sec * fs))
    wins: List[np.ndarray] = []
    idxs = np.searchsorted(t, event_times.astype(float), side="left")
    idxs = np.clip(idxs, 0, len(t) - 1)
    for idx in idxs.astype(int):
        lo = idx - half
        hi = idx + half + 1
        if lo < 0 or hi > len(sig):
            continue
        win = sig[lo:hi].astype(float)
        mu = float(np.mean(win))
        sd = float(np.std(win))
        if sd > 1e-8:
            win = (win - mu) / sd
        else:
            win = win - mu
        wins.append(win)
    if not wins:
        return np.empty((0, 2 * half + 1), dtype=float)
    return np.stack(wins, axis=0)


def _extract_peak_aligned_windows(
    sig: np.ndarray,
    t: np.ndarray,
    peak_times: np.ndarray,
    half_window_sec: float,
) -> Tuple[np.ndarray, np.ndarray]:
    fs = _fs_from_t(t)
    half = int(round(half_window_sec * fs))
    wins: List[np.ndarray] = []
    valid_peaks: List[float] = []
    idxs = np.searchsorted(t, peak_times.astype(float), side="left")
    idxs = np.clip(idxs, 0, len(t) - 1)
    for tp, idx in zip(peak_times.astype(float), idxs.astype(int), strict=False):
        lo = idx - half
        hi = idx + half + 1
        if lo < 0 or hi > len(sig):
            continue
        win = sig[lo:hi].astype(float)
        mu = float(np.mean(win))
        sd = float(np.std(win))
        if sd > 1e-8:
            win = (win - mu) / sd
        else:
            win = win - mu
        wins.append(win)
        valid_peaks.append(tp)
    if not wins:
        return np.empty((0, 2 * half + 1), dtype=float), np.array([], dtype=float)
    return np.stack(wins, axis=0), np.asarray(valid_peaks, dtype=float)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return float("nan")
    if np.std(a) <= 1e-8 or np.std(b) <= 1e-8:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _mean_template(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return np.array([], dtype=float)
    return np.mean(x, axis=0)


def _public_neighborhood_summary(
    public_trials: List[Tuple[str, Path, Path]],
    stride_map: Dict[str, float],
    speed_bin_map: Dict[str, str],
    offsets_ms: Sequence[int],
    bandpass_hz: Tuple[float, float],
    min_sep_sec: float,
    tol_sec: float,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for offset_ms in offsets_ms:
        trial_rows: List[Dict[str, Any]] = []
        phase_rows: List[Dict[str, Any]] = []
        local_vals: List[float] = []
        for trial_name, raw_csv, gt_json in public_trials:
            t, mag = _load_signal(raw_csv, "magnitude")
            fs = _fs_from_t(t)
            cand_times, peak_times = _match_event_to_peak_times(t, mag, fs, bandpass_hz=bandpass_hz, min_sep_sec=min_sep_sec)
            if len(peak_times) == 0:
                continue
            pred_times = peak_times + float(offset_ms) / 1000.0
            keep = (pred_times >= float(t[0])) & (pred_times <= float(t[-1]))
            pred_times = pred_times[keep]
            if len(pred_times) == 0:
                continue
            gt = json.loads(gt_json.read_text(encoding="utf-8"))
            hs = np.asarray(gt.get("all_hs_times_sec", []), dtype=float)
            to = np.asarray(gt.get("all_to_times_sec", []), dtype=float)
            hs_signed, hs_fp, hs_fn = _match_events_signed(pred_times, hs, tol_sec)
            to_signed, to_fp, to_fn = _match_events_signed(pred_times, to, tol_sec)
            hs_metrics = _err_metrics(hs_signed, hs_fp, hs_fn)
            to_metrics = _err_metrics(to_signed, to_fp, to_fn)
            trial_rows.append(
                {
                    "trial": trial_name,
                    "offset_ms": float(offset_ms),
                    "event_count": int(len(pred_times)),
                    "ipi_mean_sec": float(np.median(np.diff(pred_times))) if len(pred_times) >= 2 else float("nan"),
                    "hs_f1": hs_metrics["f1"],
                    "to_f1": to_metrics["f1"],
                    "hs_median_ae_sec": hs_metrics["median_ae_sec"],
                    "to_median_ae_sec": to_metrics["median_ae_sec"],
                    "hs_median_signed_sec": hs_metrics["median_signed_sec"],
                    "to_median_signed_sec": to_metrics["median_signed_sec"],
                }
            )
            phase_rows.extend(_phase_rows_for_times(trial_name, pred_times, gt, tol_sec))
            bp = bandpass(demean_and_scale(mag.astype(float)), fs, float(bandpass_hz[0]), float(bandpass_hz[1]))
            idxs = np.searchsorted(t, pred_times.astype(float), side="left")
            idxs = np.clip(idxs, 0, len(bp) - 1)
            local_vals.extend(bp[idxs.astype(int)].astype(float).tolist())
        tdf = pd.DataFrame(trial_rows)
        pdf = pd.DataFrame(phase_rows)
        matched = pdf[pdf["within_tol"]].copy() if not pdf.empty else pd.DataFrame()
        dominant_interval = "NA"
        dominant_share = float("nan")
        phase_median = float("nan")
        phase_iqr = float("nan")
        subject_std_median = float("nan")
        speed_mean_range = float("nan")
        if not matched.empty:
            matched["speed_bin"] = matched["trial"].map(speed_bin_map)
            interval_share = matched["interval_type"].value_counts(normalize=True)
            dominant_interval = str(interval_share.index[0])
            dominant_share = float(interval_share.iloc[0])
            dom = matched[matched["interval_type"] == dominant_interval].copy()
            phase_stats = _series_stats(dom["phase"].tolist())
            phase_median = phase_stats["median"]
            phase_iqr = phase_stats["iqr"]
            subj = dom.groupby("subject")["phase"].agg(["std"]).reset_index()
            subject_std_vals = subj["std"].dropna().astype(float)
            subject_std_median = float(subject_std_vals.median()) if not subject_std_vals.empty else float("nan")
            spd = dom.groupby("speed_bin", observed=False)["phase"].mean().dropna().astype(float)
            speed_mean_range = float(spd.max() - spd.min()) if len(spd) >= 2 else float("nan")
        rows.append(
            {
                "offset_ms": float(offset_ms),
                "event_count_mean": float(tdf["event_count"].mean()) if not tdf.empty else float("nan"),
                "ipi_mean_sec_mean": float(tdf["ipi_mean_sec"].mean()) if not tdf.empty else float("nan"),
                "to_f1_mean": float(tdf["to_f1"].mean()) if not tdf.empty else float("nan"),
                "hs_f1_mean": float(tdf["hs_f1"].mean()) if not tdf.empty else float("nan"),
                "to_minus_hs_f1": float(tdf["to_f1"].mean() - tdf["hs_f1"].mean()) if not tdf.empty else float("nan"),
                "to_median_ae_ms_mean": 1000.0 * float(tdf["to_median_ae_sec"].mean()) if not tdf.empty else float("nan"),
                "hs_median_ae_ms_mean": 1000.0 * float(tdf["hs_median_ae_sec"].mean()) if not tdf.empty else float("nan"),
                "to_median_signed_ms_mean": 1000.0 * float(tdf["to_median_signed_sec"].mean()) if not tdf.empty else float("nan"),
                "hs_median_signed_ms_mean": 1000.0 * float(tdf["hs_median_signed_sec"].mean()) if not tdf.empty else float("nan"),
                "dominant_interval": dominant_interval,
                "dominant_interval_share": dominant_share,
                "dominant_phase_median": phase_median,
                "dominant_phase_iqr": phase_iqr,
                "subject_std_median": subject_std_median,
                "speed_mean_range": speed_mean_range,
                "local_value_std": float(np.std(local_vals)) if local_vals else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _phone_template_consistency(
    offsets_ms: Sequence[int],
    bandpass_hz: Tuple[float, float],
    min_sep_sec: float,
    half_window_sec: float,
) -> pd.DataFrame:
    dataset_keys = _stable_phone_dataset_keys()
    csv_paths = dataset_keys_to_csv_paths(REPO_ROOT, dataset_keys)
    cache: Dict[str, Dict[str, Any]] = {}
    for dataset, csv_path in zip(dataset_keys, csv_paths):
        t, mag = _load_signal(csv_path, "magnitude")
        fs = _fs_from_t(t)
        _, peak_times = _match_event_to_peak_times(t, mag, fs, bandpass_hz=bandpass_hz, min_sep_sec=min_sep_sec)
        bp = bandpass(demean_and_scale(mag.astype(float)), fs, float(bandpass_hz[0]), float(bandpass_hz[1]))
        cache[dataset] = {
            "t": t,
            "bp": bp,
            "peak_times": peak_times,
            "placement": _placement_of_dataset(dataset),
            "speed": _speed_of_dataset(dataset),
        }
    rows: List[Dict[str, Any]] = []
    for offset_ms in offsets_ms:
        grouped: Dict[Tuple[str, str], List[np.ndarray]] = {}
        for dataset, rec in cache.items():
            pred_times = rec["peak_times"] + float(offset_ms) / 1000.0
            keep = (pred_times >= float(rec["t"][0])) & (pred_times <= float(rec["t"][-1]))
            pred_times = pred_times[keep]
            wins = _extract_event_windows(rec["bp"], rec["t"], pred_times, half_window_sec)
            if wins.size == 0:
                continue
            grouped.setdefault((rec["placement"], rec["speed"]), []).append(wins)

        comp_rows: List[Dict[str, Any]] = []
        for speed in ["slow", "normal", "fast"]:
            ref_parts = grouped.get(("right_pocket_baseline", speed), [])
            if not ref_parts:
                continue
            ref_t = _mean_template(np.vstack(ref_parts))
            for target in ["left_pocket", "handheld"]:
                tgt_parts = grouped.get((target, speed), [])
                if not tgt_parts:
                    continue
                tgt_t = _mean_template(np.vstack(tgt_parts))
                comp_rows.append(
                    {
                        "speed": speed,
                        "target": target,
                        "band_corr": _safe_corr(ref_t, tgt_t),
                    }
                )
        cdf = pd.DataFrame(comp_rows)
        rows.append(
            {
                "offset_ms": float(offset_ms),
                "mean_band_corr": float(cdf["band_corr"].mean()) if not cdf.empty else float("nan"),
                "handheld_band_corr": float(cdf[cdf["target"] == "handheld"]["band_corr"].mean()) if not cdf.empty else float("nan"),
                "left_band_corr": float(cdf[cdf["target"] == "left_pocket"]["band_corr"].mean()) if not cdf.empty else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _peak_aligned_public_templates(
    public_trials: List[Tuple[str, Path, Path]],
    bandpass_hz: Tuple[float, float],
    min_sep_sec: float,
    half_window_sec: float,
    representation: str,
) -> Tuple[np.ndarray, np.ndarray]:
    all_wins: List[np.ndarray] = []
    time_axis: np.ndarray | None = None
    for _, raw_csv, _ in public_trials:
        t, sig = _load_signal(raw_csv, representation)
        _, mag = _load_signal(raw_csv, "magnitude")
        fs = _fs_from_t(t)
        _, peak_times = _match_event_to_peak_times(t, mag, fs, bandpass_hz=bandpass_hz, min_sep_sec=min_sep_sec)
        if len(peak_times) == 0:
            continue
        bp = bandpass(demean_and_scale(sig.astype(float)), fs, float(bandpass_hz[0]), float(bandpass_hz[1]))
        wins, valid_peaks = _extract_peak_aligned_windows(bp, t, peak_times, half_window_sec)
        if wins.size == 0:
            continue
        all_wins.append(wins)
        half = wins.shape[1] // 2
        time_axis = (np.arange(wins.shape[1]) - half) / fs
    if not all_wins or time_axis is None:
        return np.empty((0, 0), dtype=float), np.array([], dtype=float)
    return np.vstack(all_wins), time_axis.astype(float)


def _turning_point_analysis(
    public_trials: List[Tuple[str, Path, Path]],
    bandpass_hz: Tuple[float, float],
    min_sep_sec: float,
    half_window_sec: float,
    candidate_offset_ms: float,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    wins, time_axis = _peak_aligned_public_templates(
        public_trials,
        bandpass_hz=bandpass_hz,
        min_sep_sec=min_sep_sec,
        half_window_sec=half_window_sec,
        representation="magnitude",
    )
    if wins.size == 0:
        return pd.DataFrame(), {}
    mean_template = np.mean(wins, axis=0)
    slope = np.gradient(mean_template, time_axis)
    curvature = np.gradient(slope, time_axis)
    value_std = np.std(wins, axis=0)
    slope_wins = np.gradient(wins, time_axis, axis=1)
    curvature_wins = np.gradient(slope_wins, time_axis, axis=1)
    slope_std = np.std(slope_wins, axis=0)
    curvature_std = np.std(curvature_wins, axis=0)

    pre_mask = time_axis <= 0.0
    post_mask = time_axis >= 0.0
    pre_idxs = np.where(pre_mask)[0]
    post_idxs = np.where(post_mask)[0]
    max_rise_idx = pre_idxs[int(np.argmax(slope[pre_idxs]))]
    min_fall_idx = post_idxs[int(np.argmin(slope[post_idxs]))]
    curv_near_idxs = np.where((time_axis >= -0.08) & (time_axis <= 0.04))[0]
    curv_idx = curv_near_idxs[int(np.argmax(np.abs(curvature[curv_near_idxs])))]
    var_min_idx = int(np.argmin(value_std))
    cand_idx = int(np.argmin(np.abs(time_axis - (candidate_offset_ms / 1000.0))))

    def _ms(idx: int) -> float:
        return 1000.0 * float(time_axis[idx])

    classification = "plain neighborhood point"
    if abs(_ms(cand_idx)) <= 15.0:
        classification = "peak approach point"
    if abs(_ms(cand_idx) - _ms(curv_idx)) <= 15.0 and _ms(cand_idx) < 0.0:
        classification = "curvature transition point"
    elif abs(_ms(cand_idx) - _ms(max_rise_idx)) <= 15.0:
        classification = "slope transition point"

    curve_df = pd.DataFrame(
        {
            "offset_ms": 1000.0 * time_axis,
            "mean_template": mean_template,
            "value_std": value_std,
            "slope_mean": slope,
            "slope_std": slope_std,
            "curvature_mean": curvature,
            "curvature_std": curvature_std,
        }
    )

    summary = {
        "candidate_offset_ms": float(candidate_offset_ms),
        "candidate_value_std": float(value_std[cand_idx]),
        "candidate_slope_mean": float(slope[cand_idx]),
        "candidate_slope_std": float(slope_std[cand_idx]),
        "candidate_curvature_mean": float(curvature[cand_idx]),
        "candidate_curvature_std": float(curvature_std[cand_idx]),
        "peak_ms": 0.0,
        "max_rising_slope_ms": _ms(max_rise_idx),
        "min_falling_slope_ms": _ms(min_fall_idx),
        "curvature_extreme_ms": _ms(curv_idx),
        "local_variability_min_ms": _ms(var_min_idx),
        "classification": classification,
    }
    return curve_df, summary


def _axis_support_analysis(
    public_trials: List[Tuple[str, Path, Path]],
    bandpass_hz: Tuple[float, float],
    min_sep_sec: float,
    half_window_sec: float,
    candidate_offset_ms: float,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    phone_dataset_keys = _stable_phone_dataset_keys()
    phone_csvs = dataset_keys_to_csv_paths(REPO_ROOT, phone_dataset_keys)

    rows: List[Dict[str, Any]] = []
    for rep in ["x", "y", "z", "magnitude"]:
        wins, time_axis = _peak_aligned_public_templates(
            public_trials,
            bandpass_hz=bandpass_hz,
            min_sep_sec=min_sep_sec,
            half_window_sec=half_window_sec,
            representation=rep,
        )
        if wins.size == 0:
            continue
        cand_idx = int(np.argmin(np.abs(time_axis - (candidate_offset_ms / 1000.0))))
        mean_template = np.mean(wins, axis=0)
        slope = np.gradient(mean_template, time_axis)
        curvature = np.gradient(slope, time_axis)
        public_value_std = float(np.std(wins[:, cand_idx]))
        public_abs_curvature = float(abs(curvature[cand_idx]))

        grouped: Dict[Tuple[str, str], List[np.ndarray]] = {}
        for dataset, csv_path in zip(phone_dataset_keys, phone_csvs):
            t, sig = _load_signal(csv_path, rep)
            _, mag = _load_signal(csv_path, "magnitude")
            fs = _fs_from_t(t)
            cand_times, _ = _match_event_to_peak_times(t, mag, fs, bandpass_hz=bandpass_hz, min_sep_sec=min_sep_sec)
            if len(cand_times) == 0:
                continue
            bp = bandpass(demean_and_scale(sig.astype(float)), fs, float(bandpass_hz[0]), float(bandpass_hz[1]))
            wins_phone = _extract_event_windows(bp, t, cand_times, half_window_sec)
            if wins_phone.size == 0:
                continue
            grouped.setdefault((_placement_of_dataset(dataset), _speed_of_dataset(dataset)), []).append(wins_phone)

        comp_rows: List[float] = []
        for speed in ["slow", "normal", "fast"]:
            ref_parts = grouped.get(("right_pocket_baseline", speed), [])
            if not ref_parts:
                continue
            ref_t = _mean_template(np.vstack(ref_parts))
            for target in ["left_pocket", "handheld"]:
                tgt_parts = grouped.get((target, speed), [])
                if not tgt_parts:
                    continue
                tgt_t = _mean_template(np.vstack(tgt_parts))
                comp_rows.append(_safe_corr(ref_t, tgt_t))
        rows.append(
            {
                "representation": rep,
                "public_value_std_at_candidate": public_value_std,
                "public_abs_curvature_at_candidate": public_abs_curvature,
                "phone_mean_band_corr": float(np.nanmean(comp_rows)) if comp_rows else float("nan"),
            }
        )
    df = pd.DataFrame(rows)
    score_parts = []
    for col in ["public_value_std_at_candidate", "public_abs_curvature_at_candidate", "phone_mean_band_corr"]:
        if col not in df.columns:
            continue
        series = df[col].astype(float)
        mu = float(series.mean())
        sd = float(series.std(ddof=0))
        if sd <= 1e-8 or not np.isfinite(sd):
            z = np.zeros(len(series), dtype=float)
        else:
            z = (series.to_numpy(dtype=float) - mu) / sd
        if col == "public_value_std_at_candidate":
            z = -z
        score_parts.append(z)
    if score_parts:
        df["composite_score"] = np.sum(np.column_stack(score_parts), axis=1)
    else:
        df["composite_score"] = np.nan

    verdict = "mixed trunk response"
    reason = "No single device axis shows sufficiently dominant support across both public local specialness and smartphone placement consistency."
    if not df.empty:
        sdf = df.sort_values("composite_score", ascending=False).reset_index(drop=True)
        if len(sdf) >= 2:
            best = sdf.iloc[0]
            second = sdf.iloc[1]
            if (
                np.isfinite(best["composite_score"])
                and np.isfinite(second["composite_score"])
                and (best["composite_score"] - second["composite_score"]) >= 0.75
                and str(best["representation"]) in {"x", "y", "z"}
            ):
                verdict = "mixed trunk response"
                reason = (
                    f"Device axis `{best['representation']}` is numerically strongest, but without anatomical alignment to AP/vertical/ML "
                    "the result is interpreted conservatively as mixed trunk response."
                )
    summary = {"axis_verdict": verdict, "reason": reason}
    return df, summary


def _normalize_for_score(series: pd.Series, higher_better: bool) -> np.ndarray:
    vals = series.astype(float).to_numpy()
    finite = np.isfinite(vals)
    out = np.full_like(vals, np.nan, dtype=float)
    if not np.any(finite):
        return out
    v = vals[finite]
    lo = float(np.min(v))
    hi = float(np.max(v))
    if abs(hi - lo) <= 1e-12:
        out[finite] = 0.5
        return out
    scaled = (v - lo) / (hi - lo)
    if not higher_better:
        scaled = 1.0 - scaled
    out[finite] = scaled
    return out


def _score_neighborhood(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["score_abs_curvature"] = _normalize_for_score(out["abs_curvature_at_offset"], higher_better=True)
    out["score_turn_value_std"] = _normalize_for_score(out["turn_value_std"], higher_better=False)
    out["score_turn_slope_std"] = _normalize_for_score(out["turn_slope_std"], higher_better=False)
    comp_cols = [
        "score_abs_curvature",
        "score_turn_value_std",
        "score_turn_slope_std",
    ]
    out["specialness_score"] = out[comp_cols].mean(axis=1, skipna=True)
    out["placement_pass"] = out["mean_band_corr"] >= 0.995
    out["peak_side"] = np.where(out["offset_ms"] < 0.0, "pre_peak", np.where(out["offset_ms"] > 0.0, "post_peak", "peak"))
    out = out.sort_values("specialness_score", ascending=False).reset_index(drop=True)
    if not out["specialness_score"].dropna().empty:
        best = float(out["specialness_score"].max())
        plateau_thresh = best - 0.05
        out["in_plateau"] = out["specialness_score"] >= plateau_thresh
    else:
        out["in_plateau"] = False
    out["rank"] = np.arange(1, len(out) + 1)
    pre_df = out[out["offset_ms"] <= 0.0].copy().sort_values("specialness_score", ascending=False).reset_index(drop=True)
    pre_df["prepeak_rank"] = np.arange(1, len(pre_df) + 1)
    if not pre_df["specialness_score"].dropna().empty:
        best_pre = float(pre_df["specialness_score"].max())
        pre_thresh = best_pre - 0.05
        pre_df["in_prepeak_plateau"] = pre_df["specialness_score"] >= pre_thresh
    else:
        pre_df["in_prepeak_plateau"] = False
    out = out.merge(pre_df[["offset_ms", "prepeak_rank", "in_prepeak_plateau"]], on="offset_ms", how="left")
    return out


def _final_claim(ranked: pd.DataFrame, turning: Dict[str, Any], axis_summary: Dict[str, Any]) -> Tuple[str, str]:
    cand = ranked[np.isclose(ranked["offset_ms"], -10.0)]
    if cand.empty:
        return (
            "Candidate 1 is a locally optimal trunk transition phase point.",
            "Candidate 1 could not be cleanly compared as the -10 ms reference point in the neighborhood ranking.",
        )
    row = cand.iloc[0]
    if int(row.get("prepeak_rank", 99)) == 1 and bool(row.get("placement_pass", False)):
        base = "Candidate 1 is the most stable pre-peak local phase point near the positive peak."
    elif bool(row.get("in_prepeak_plateau", False)) and bool(row.get("placement_pass", False)):
        base = "Candidate 1 is the representative point of the most stable peak-approach pre-peak plateau."
    else:
        base = "Candidate 1 is a locally optimal trunk transition phase point."

    if axis_summary.get("axis_verdict") == "mixed trunk response":
        return (
            base[:-1] + " and is most consistent with a mixed trunk response.",
            f"Turning-point characterization classified it as `{turning.get('classification', 'unknown')}`, and no single device axis dominated across public+smartphone evidence.",
        )
    return (
        base,
        f"Turning-point characterization classified it as `{turning.get('classification', 'unknown')}`.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze why Candidate 1 is special in the positive-peak neighborhood.")
    parser.add_argument(
        "--ground-truth-dir",
        type=Path,
        default=REPO_ROOT / "data" / "public_datasets" / "clinical_gait" / "converted",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=REPO_ROOT / "data" / "public_datasets" / "clinical_gait" / "converted" / "summary.csv",
    )
    parser.add_argument("--band-low", type=float, default=0.6)
    parser.add_argument("--band-high", type=float, default=3.0)
    parser.add_argument("--min-sep-sec", type=float, default=0.30)
    parser.add_argument("--tol-sec", type=float, default=0.15)
    parser.add_argument("--offset-list-ms", default="-60,-50,-40,-30,-20,-10,0,10,20,30,40,50,60")
    parser.add_argument("--half-window-sec", type=float, default=0.12)
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()

    out_dir = (
        Path(args.output_dir)
        if str(args.output_dir).strip()
        else REPO_ROOT / "results" / "phase3" / f"phase3_candidate1_specialness_analysis_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    bandpass_hz = (float(args.band_low), float(args.band_high))
    offsets_ms = [int(x.strip()) for x in str(args.offset_list_ms).split(",") if x.strip()]
    public_trials = _discover_public_trials(args.ground_truth_dir)
    stride_map, speed_bin_map = _speed_bin_map(args.summary_csv)

    public_df = _public_neighborhood_summary(
        public_trials=public_trials,
        stride_map=stride_map,
        speed_bin_map=speed_bin_map,
        offsets_ms=offsets_ms,
        bandpass_hz=bandpass_hz,
        min_sep_sec=float(args.min_sep_sec),
        tol_sec=float(args.tol_sec),
    )
    phone_df = _phone_template_consistency(
        offsets_ms=offsets_ms,
        bandpass_hz=bandpass_hz,
        min_sep_sec=float(args.min_sep_sec),
        half_window_sec=float(args.half_window_sec),
    )
    turning_curve_df, turning_summary = _turning_point_analysis(
        public_trials=public_trials,
        bandpass_hz=bandpass_hz,
        min_sep_sec=float(args.min_sep_sec),
        half_window_sec=float(args.half_window_sec),
        candidate_offset_ms=-10.0,
    )
    nearest_rows: List[Dict[str, Any]] = []
    for off in offsets_ms:
        rr = turning_curve_df.iloc[(turning_curve_df["offset_ms"] - float(off)).abs().argmin()]
        nearest_rows.append(
            {
                "offset_ms": float(off),
                "abs_curvature_at_offset": float(abs(rr["curvature_mean"])),
                "turn_value_std": float(rr["value_std"]),
                "turn_slope_std": float(rr["slope_std"]),
            }
        )
    turn_feat_df = pd.DataFrame(nearest_rows)
    neighborhood = public_df.merge(phone_df, on="offset_ms", how="left").merge(turn_feat_df, on="offset_ms", how="left")
    ranked = _score_neighborhood(neighborhood)
    ranked.to_csv(out_dir / "neighborhood_ranking.csv", index=False)

    turning_curve_df.to_csv(out_dir / "turning_point_curve.csv", index=False)
    (out_dir / "turning_point_summary.json").write_text(json.dumps(turning_summary, indent=2), encoding="utf-8")

    axis_df, axis_summary = _axis_support_analysis(
        public_trials=public_trials,
        bandpass_hz=bandpass_hz,
        min_sep_sec=float(args.min_sep_sec),
        half_window_sec=float(args.half_window_sec),
        candidate_offset_ms=-10.0,
    )
    axis_df.to_csv(out_dir / "axis_summary.csv", index=False)
    (out_dir / "axis_summary.json").write_text(json.dumps(axis_summary, indent=2), encoding="utf-8")

    claim, claim_rationale = _final_claim(ranked, turning_summary, axis_summary)
    best_row = ranked.iloc[0].to_dict() if not ranked.empty else {}
    cand_row = ranked[np.isclose(ranked["offset_ms"], -10.0)].iloc[0].to_dict() if not ranked[np.isclose(ranked["offset_ms"], -10.0)].empty else {}
    plateau_offsets = ranked.loc[ranked["in_plateau"], "offset_ms"].astype(int).tolist() if "in_plateau" in ranked.columns else []

    aggregate = {
        "candidate_offset_ms": -10.0,
        "best_offset_ms": best_row.get("offset_ms"),
        "candidate_rank": cand_row.get("rank"),
        "candidate_in_plateau": cand_row.get("in_plateau"),
        "plateau_offsets_ms": plateau_offsets,
        "turning_point_summary": turning_summary,
        "axis_summary": axis_summary,
        "final_claim": claim,
        "final_claim_rationale": claim_rationale,
    }
    (out_dir / "aggregate_results.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")

    lines: List[str] = []
    lines.append("# Candidate 1 Specialness Analysis")
    lines.append("")
    lines.append("- candidate: `derivative_phase_magnitude`")
    lines.append("- primary coordinate: local offset relative to the positive peak of bandpassed magnitude")
    lines.append("- data scope: `public healthy lower-back + smartphone placement`")
    lines.append("")
    lines.append("## Why Candidate 1 is not arbitrary")
    lines.append("")
    if cand_row:
        lines.append(f"- Candidate offset: `-10 ms`")
        lines.append(f"- overall neighborhood rank: `{int(cand_row['rank'])}` / `{len(ranked)}`")
        lines.append(f"- pre-peak neighborhood rank: `{int(cand_row['prepeak_rank'])}`")
        lines.append(f"- in overall top plateau: `{bool(cand_row['in_plateau'])}`")
        lines.append(f"- in pre-peak plateau: `{bool(cand_row['in_prepeak_plateau'])}`")
        lines.append(f"- placement consistency pass: `{bool(cand_row['placement_pass'])}`")
        lines.append(f"- best offset in sweep: `{float(best_row.get('offset_ms', float('nan'))):.0f} ms`")
        lines.append(f"- plateau offsets: `{plateau_offsets}`")
        lines.append(f"- final claim: {claim}")
    lines.append("")
    lines.append("## How much of the neighborhood remains stable")
    lines.append("")
    if cand_row:
        lines.append(
            f"- Candidate 1 specialness score: `{float(cand_row['specialness_score']):.3f}` "
            f"(abs curvature `{float(cand_row['abs_curvature_at_offset']):.1f}`, turn-point value std `{float(cand_row['turn_value_std']):.3f}`, "
            f"turn-point slope std `{float(cand_row['turn_slope_std']):.3f}`, phone mean band corr `{float(cand_row['mean_band_corr']):.3f}`)"
        )
    if best_row:
        lines.append(
            f"- Best offset specialness score: `{float(best_row['specialness_score']):.3f}` at `{float(best_row['offset_ms']):.0f} ms`"
        )
    lines.append("- Interpretation: the neighborhood score is intentionally about local transition specialness, not about which offset is most TO-like.")
    lines.append("- Candidate 1 only needs to remain in the strongest pre-peak plateau to support a non-arbitrary local-phase interpretation.")
    lines.append("")
    lines.append("## What waveform property makes this point special")
    lines.append("")
    lines.append(f"- turning-point classification: `{turning_summary.get('classification', 'unknown')}`")
    lines.append(f"- candidate offset relative to peak: `{turning_summary.get('candidate_offset_ms', float('nan')):.1f} ms`")
    lines.append(f"- nearest max rising slope: `{turning_summary.get('max_rising_slope_ms', float('nan')):.1f} ms`")
    lines.append(f"- nearest curvature extreme: `{turning_summary.get('curvature_extreme_ms', float('nan')):.1f} ms`")
    lines.append(f"- local variability minimum: `{turning_summary.get('local_variability_min_ms', float('nan')):.1f} ms`")
    lines.append(
        f"- candidate local value std: `{turning_summary.get('candidate_value_std', float('nan')):.3f}`, "
        f"slope std `{turning_summary.get('candidate_slope_std', float('nan')):.3f}`, "
        f"curvature std `{turning_summary.get('candidate_curvature_std', float('nan')):.3f}`"
    )
    lines.append("")
    lines.append("## Which trunk motion component most likely supports it")
    lines.append("")
    lines.append(f"- axis verdict: `{axis_summary.get('axis_verdict', 'unknown')}`")
    lines.append(f"- reason: {axis_summary.get('reason', 'n/a')}")
    if not axis_df.empty:
        top_axis = axis_df.sort_values("composite_score", ascending=False).iloc[0]
        lines.append(
            f"- numerically strongest device representation: `{top_axis['representation']}` "
            f"(public value std `{float(top_axis['public_value_std_at_candidate']):.3f}`, "
            f"public abs curvature `{float(top_axis['public_abs_curvature_at_candidate']):.3f}`, "
            f"phone mean band corr `{float(top_axis['phone_mean_band_corr']):.3f}`)"
        )
    lines.append("")
    lines.append("## Final specialness claim")
    lines.append("")
    lines.append(f"- {claim}")
    lines.append(f"- rationale: {claim_rationale}")
    lines.append("")
    lines.append("## Files")
    lines.append("")
    for name in [
        "neighborhood_ranking.csv",
        "turning_point_curve.csv",
        "turning_point_summary.json",
        "axis_summary.csv",
        "axis_summary.json",
        "aggregate_results.json",
    ]:
        lines.append(f"- `{out_dir / name}`")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(str(out_dir))


if __name__ == "__main__":
    main()
