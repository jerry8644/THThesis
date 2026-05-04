from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class QAResult:
    status: str
    reason: str
    n_samples: int
    missing_ratio: float
    duration_sec: float
    sampling_rate_hz: float
    sampling_cv: float
    max_gap_sec: float
    abnormal_ratio: float
    resampled: bool


def finite_mask(*arrs: Sequence[float]) -> np.ndarray:
    if not arrs:
        return np.array([], dtype=bool)
    mask = np.ones(len(arrs[0]), dtype=bool)
    for arr in arrs:
        mask &= np.isfinite(np.asarray(arr, dtype=float))
    return mask


def safe_corr(x: Sequence[float], y: Sequence[float]) -> float:
    xx = np.asarray(x, dtype=float)
    yy = np.asarray(y, dtype=float)
    mask = finite_mask(xx, yy)
    xx = xx[mask]
    yy = yy[mask]
    if xx.size < 2:
        return float("nan")
    if np.allclose(xx, xx[0]) or np.allclose(yy, yy[0]):
        return float("nan")
    return float(np.corrcoef(xx, yy)[0, 1])


def iqr(vals: Sequence[float]) -> float:
    x = np.asarray(vals, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(np.quantile(x, 0.75) - np.quantile(x, 0.25))


def bland_altman_stats(pred: Sequence[float], ref: Sequence[float]) -> Dict[str, float]:
    pp = np.asarray(pred, dtype=float)
    rr = np.asarray(ref, dtype=float)
    mask = finite_mask(pp, rr)
    pp = pp[mask]
    rr = rr[mask]
    if pp.size < 2:
        return {
            "n": int(pp.size),
            "bias": float("nan"),
            "sd_diff": float("nan"),
            "loa_lower": float("nan"),
            "loa_upper": float("nan"),
        }
    diff = pp - rr
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if diff.size > 1 else float("nan")
    return {
        "n": int(diff.size),
        "bias": bias,
        "sd_diff": sd,
        "loa_lower": float(bias - 1.96 * sd) if np.isfinite(sd) else float("nan"),
        "loa_upper": float(bias + 1.96 * sd) if np.isfinite(sd) else float("nan"),
    }


def icc_2_1(pred: Sequence[float], ref: Sequence[float]) -> float:
    pp = np.asarray(pred, dtype=float)
    rr = np.asarray(ref, dtype=float)
    mask = finite_mask(pp, rr)
    data = np.column_stack([pp[mask], rr[mask]])
    n, k = data.shape if data.size else (0, 2)
    if n < 2:
        return float("nan")
    row_means = np.mean(data, axis=1, keepdims=True)
    col_means = np.mean(data, axis=0, keepdims=True)
    grand = float(np.mean(data))

    ss_rows = float(k * np.sum((row_means - grand) ** 2))
    ss_cols = float(n * np.sum((col_means - grand) ** 2))
    ss_err = float(np.sum((data - row_means - col_means + grand) ** 2))

    ms_rows = ss_rows / float(n - 1)
    ms_cols = ss_cols / float(k - 1)
    ms_err = ss_err / float((n - 1) * (k - 1))
    denom = ms_rows + (k - 1) * ms_err + (k * (ms_cols - ms_err) / n)
    if denom == 0:
        return float("nan")
    return float((ms_rows - ms_err) / denom)


def plot_bland_altman(pred: Sequence[float], ref: Sequence[float], out_path: Path, title: str, ylabel: str) -> None:
    pp = np.asarray(pred, dtype=float)
    rr = np.asarray(ref, dtype=float)
    mask = finite_mask(pp, rr)
    pp = pp[mask]
    rr = rr[mask]
    stats = bland_altman_stats(pp, rr)
    avg = 0.5 * (pp + rr)
    diff = pp - rr

    plt.figure(figsize=(6, 4))
    plt.scatter(avg, diff, s=18, alpha=0.8)
    if np.isfinite(stats["bias"]):
        plt.axhline(stats["bias"], color="tab:orange", linestyle="--", linewidth=1.5, label="Bias")
    if np.isfinite(stats["loa_lower"]):
        plt.axhline(stats["loa_lower"], color="tab:blue", linestyle=":", linewidth=1.2, label="LoA")
    if np.isfinite(stats["loa_upper"]):
        plt.axhline(stats["loa_upper"], color="tab:blue", linestyle=":", linewidth=1.2)
    plt.title(title)
    plt.xlabel("Mean of prediction and reference")
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def resample_uniform_time_series(t: Sequence[float], sig: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    tt = np.asarray(t, dtype=float)
    ss = np.asarray(sig, dtype=float)
    mask = finite_mask(tt, ss)
    tt = tt[mask]
    ss = ss[mask]
    if tt.size < 2:
        return tt, ss
    dt = np.diff(tt)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if dt.size == 0:
        return tt, ss
    step = float(np.median(dt))
    new_t = np.arange(float(tt[0]), float(tt[-1]) + 0.5 * step, step, dtype=float)
    new_s = np.interp(new_t, tt, ss).astype(float)
    return new_t, new_s


def assess_time_series_quality(
    t: Sequence[float],
    sig: Sequence[float] | None = None,
    *,
    min_duration_sec: float = 20.0,
    max_missing_ratio: float = 0.02,
    max_gap_sec: float = 0.50,
    resample_sampling_cv: float = 0.05,
    max_sampling_cv: float = 0.10,
    abnormal_z_thresh: float = 12.0,
    max_abnormal_ratio: float = 0.02,
) -> QAResult:
    tt = np.asarray(t, dtype=float)
    ss = np.asarray(sig, dtype=float) if sig is not None else None
    n = int(len(tt))
    if n == 0:
        return QAResult("fail", "empty", 0, 1.0, 0.0, float("nan"), float("nan"), float("nan"), float("nan"), False)

    if ss is None:
        missing_mask = ~np.isfinite(tt)
    else:
        missing_mask = ~(np.isfinite(tt) & np.isfinite(ss))
    missing_ratio = float(np.mean(missing_mask))
    if missing_ratio > float(max_missing_ratio):
        return QAResult("fail", "missing_values", n, missing_ratio, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), False)

    mask = ~missing_mask
    tt = tt[mask]
    if ss is not None:
        ss = ss[mask]
    if tt.size < 2:
        return QAResult("fail", "too_few_samples", n, missing_ratio, 0.0, float("nan"), float("nan"), float("nan"), float("nan"), False)

    dt = np.diff(tt)
    if np.any(~np.isfinite(dt)) or np.any(dt <= 0):
        return QAResult("fail", "non_monotonic_time", n, missing_ratio, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), False)

    duration_sec = float(tt[-1] - tt[0])
    if duration_sec < float(min_duration_sec):
        return QAResult("fail", "short_duration", n, missing_ratio, duration_sec, float(1.0 / np.median(dt)), float(np.std(dt) / np.mean(dt)), float(np.max(dt)), float("nan"), False)

    max_gap = float(np.max(dt))
    if max_gap > float(max_gap_sec):
        return QAResult("fail", "large_time_gap", n, missing_ratio, duration_sec, float(1.0 / np.median(dt)), float(np.std(dt) / np.mean(dt)), max_gap, float("nan"), False)

    mean_dt = float(np.mean(dt))
    sampling_cv = float(np.std(dt) / mean_dt) if mean_dt > 0 else float("inf")
    sampling_rate_hz = float(1.0 / np.median(dt)) if np.median(dt) > 0 else float("nan")
    if sampling_cv > float(max_sampling_cv):
        return QAResult("fail", "sampling_instability", n, missing_ratio, duration_sec, sampling_rate_hz, sampling_cv, max_gap, float("nan"), False)

    abnormal_ratio = 0.0
    if ss is not None and ss.size >= 5:
        med = float(np.median(ss))
        mad = float(np.median(np.abs(ss - med)))
        if mad > 0:
            robust_z = np.abs((ss - med) / (1.4826 * mad))
            abnormal_ratio = float(np.mean(robust_z > float(abnormal_z_thresh)))
            if abnormal_ratio > float(max_abnormal_ratio):
                return QAResult("fail", "abnormal_segment", n, missing_ratio, duration_sec, sampling_rate_hz, sampling_cv, max_gap, abnormal_ratio, False)

    return QAResult(
        status="pass",
        reason="resample_sampling" if sampling_cv > float(resample_sampling_cv) else "ok",
        n_samples=n,
        missing_ratio=missing_ratio,
        duration_sec=duration_sec,
        sampling_rate_hz=sampling_rate_hz,
        sampling_cv=sampling_cv,
        max_gap_sec=max_gap,
        abnormal_ratio=abnormal_ratio,
        resampled=bool(sampling_cv > float(resample_sampling_cv)),
    )


def _finite_diffs(times: Sequence[float], lag: int) -> np.ndarray:
    x = np.sort(np.asarray(times, dtype=float))
    x = x[np.isfinite(x)]
    if x.size <= lag:
        return np.array([], dtype=float)
    return np.diff(x, n=1 if lag == 1 else 0) if lag == 1 else x[lag:] - x[:-lag]


def temporal_metrics_from_events(times: Sequence[float]) -> Dict[str, float]:
    x = np.sort(np.asarray(times, dtype=float))
    x = x[np.isfinite(x)]
    step = _finite_diffs(x, 1)
    stride = _finite_diffs(x, 2)
    median_step = float(np.median(step)) if step.size else float("nan")
    median_stride = float(np.median(stride)) if stride.size else float("nan")
    cadence = float(60.0 / median_step) if np.isfinite(median_step) and median_step > 0 else float("nan")
    return {
        "n_events": int(x.size),
        "median_step_duration_sec": median_step,
        "median_stride_duration_sec": median_stride,
        "cadence_spm": cadence,
    }


def error_metrics(pred_value: float, ref_value: float) -> Dict[str, float]:
    if not np.isfinite(pred_value) or not np.isfinite(ref_value):
        return {
            "signed_error": float("nan"),
            "abs_error": float("nan"),
            "rel_error_pct": float("nan"),
            "abs_rel_error_pct": float("nan"),
        }
    signed = float(pred_value - ref_value)
    abs_error = abs(signed)
    if ref_value == 0:
        rel = float("nan")
    else:
        rel = float((signed / ref_value) * 100.0)
    return {
        "signed_error": signed,
        "abs_error": abs_error,
        "rel_error_pct": rel,
        "abs_rel_error_pct": abs(rel) if np.isfinite(rel) else float("nan"),
    }


def aggregate_metric_pair(df: Any, pred_col: str, ref_col: str, err_prefix: str) -> Dict[str, float]:
    pred = np.asarray(df[pred_col], dtype=float)
    ref = np.asarray(df[ref_col], dtype=float)
    abs_rel = np.asarray(df[f"{err_prefix}_abs_rel_error_pct"], dtype=float)
    signed = np.asarray(df[f"{err_prefix}_signed_error"], dtype=float)
    abs_err = np.asarray(df[f"{err_prefix}_abs_error"], dtype=float)
    ba = bland_altman_stats(pred, ref)
    return {
        "n_trials": int(np.sum(np.isfinite(abs_rel))),
        "median_abs_rel_error_pct": float(np.nanmedian(abs_rel)),
        "iqr_abs_rel_error_pct": iqr(abs_rel),
        "median_abs_error": float(np.nanmedian(abs_err)),
        "mean_signed_error": float(np.nanmean(signed)),
        "pearson_corr": safe_corr(pred, ref),
        "icc_2_1": icc_2_1(pred, ref),
        "ba_bias": ba["bias"],
        "ba_loa_lower": ba["loa_lower"],
        "ba_loa_upper": ba["loa_upper"],
    }


def support_level(median_abs_rel_error_pct: float, icc_value: float) -> str:
    if np.isfinite(median_abs_rel_error_pct) and np.isfinite(icc_value):
        if median_abs_rel_error_pct <= 5.0 and icc_value >= 0.90:
            return "supported"
        if median_abs_rel_error_pct <= 10.0 and icc_value >= 0.80:
            return "partially supported"
    return "not supported"


def summarize_qa(rows: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    data = list(rows)
    out = {
        "n_total_tests": int(len(data)),
        "n_excluded_missing": 0,
        "n_excluded_sampling_instability": 0,
        "n_excluded_abnormal_segments": 0,
        "n_excluded_short_duration": 0,
        "n_retained_tests": 0,
        "n_resampled": 0,
    }
    for row in data:
        status = str(row.get("qa_status", ""))
        reason = str(row.get("qa_reason", ""))
        if status == "pass":
            out["n_retained_tests"] += 1
        if row.get("qa_resampled", False):
            out["n_resampled"] += 1
        if reason == "missing_values":
            out["n_excluded_missing"] += 1
        elif reason in {"sampling_instability", "large_time_gap", "non_monotonic_time"}:
            out["n_excluded_sampling_instability"] += 1
        elif reason == "abnormal_segment":
            out["n_excluded_abnormal_segments"] += 1
        elif reason == "short_duration":
            out["n_excluded_short_duration"] += 1
    return out
