#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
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
    safe_corr,
    support_level,
    summarize_qa,
)
from src.phase3_event_proxies import bandpass, demean_and_scale  # noqa: E402
from src.support_search_common import (  # noqa: E402
    apply_standardizer,
    candidate_stride_metrics,
    discover_pairs,
    finite_sorted_times,
    fit_ridge_closed_form,
    fit_standardizer,
    interval_overlap_duration,
    interval_union_duration,
    reconstruct_support_events,
    stable_split,
    stride_windows_from_events,
    support_flags_on_grid,
    support_stats_for_windows,
)


METRIC_SPECS = [
    ("double_support_time_sec", "double_support"),
    ("single_support_time_sec", "single_support"),
]
ALPHA_GRID = [0.1, 1.0, 10.0, 100.0, 1000.0]


@dataclass(frozen=True)
class ManifestRow:
    trial: str
    placement: str
    raw_csv: Path
    candidate_events_csv: Path
    gt_json: Path | None
    contact_csv: Path | None
    subject: str
    session: str


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _read_manifest(path: Path) -> List[ManifestRow]:
    df = pd.read_csv(path)
    required = {"trial", "placement", "raw_csv", "candidate_events_csv"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")
    rows: List[ManifestRow] = []
    base = path.parent
    for rec in df.to_dict(orient="records"):
        def resolve(v: Any) -> Path | None:
            if pd.isna(v) or str(v).strip() == "":
                return None
            p = Path(str(v)).expanduser()
            return p if p.is_absolute() else (base / p).resolve()

        rows.append(
            ManifestRow(
                trial=str(rec["trial"]),
                placement=str(rec["placement"]),
                raw_csv=resolve(rec["raw_csv"]) or Path(""),
                candidate_events_csv=resolve(rec["candidate_events_csv"]) or Path(""),
                gt_json=resolve(rec.get("gt_json", "")),
                contact_csv=resolve(rec.get("contact_csv", "")),
                subject=str(rec.get("subject", rec["trial"])),
                session=str(rec.get("session", "")),
            )
        )
    return rows


def _fallback_manifest(refined_run: Path, gt_dir: Path) -> List[ManifestRow]:
    rows: List[ManifestRow] = []
    for trial, events_csv, gt_json, raw_csv in discover_pairs(refined_run, gt_dir):
        rows.append(
            ManifestRow(
                trial=trial,
                placement="fixed_trunk_reference",
                raw_csv=raw_csv,
                candidate_events_csv=events_csv,
                gt_json=gt_json,
                contact_csv=None,
                subject=trial.split("_")[1] if "_" in trial else trial,
                session=trial,
            )
        )
    return rows


def _load_raw_signal(raw_csv: Path) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    df = pd.read_csv(raw_csv)
    t = df["Time (s)"].to_numpy(dtype=float)
    t = t - float(t[0])

    def col(name: str) -> np.ndarray:
        return df[name].to_numpy(dtype=float)

    x = col("Linear Acceleration x (m/s^2)")
    y = col("Linear Acceleration y (m/s^2)")
    z = col("Linear Acceleration z (m/s^2)")
    mag = (
        col("Absolute acceleration (m/s^2)")
        if "Absolute acceleration (m/s^2)" in df.columns
        else np.sqrt(x**2 + y**2 + z**2)
    )
    return t, {"x": x, "y": y, "z": z, "mag": mag}


def _load_candidate_times(events_csv: Path) -> np.ndarray:
    df = pd.read_csv(events_csv)
    if "event_time_sec" not in df.columns:
        raise ValueError(f"{events_csv} missing event_time_sec")
    return finite_sorted_times(df["event_time_sec"].to_numpy(dtype=float))


def _intervals_from_binary(t: np.ndarray, flag: np.ndarray) -> List[Tuple[float, float]]:
    tt = np.asarray(t, dtype=float)
    ff = np.asarray(flag, dtype=int)
    intervals: List[Tuple[float, float]] = []
    if tt.size < 2 or ff.size != tt.size:
        return intervals
    start: float | None = None
    for i in range(len(tt)):
        on = bool(ff[i])
        if on and start is None:
            start = float(tt[i])
        if start is not None and (not on or i == len(tt) - 1):
            end = float(tt[i] if not on else tt[min(i + 1, len(tt) - 1)])
            if end > start:
                intervals.append((start, end))
            start = None
    return intervals


def _support_from_contact_csv(contact_csv: Path) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]], str]:
    df = pd.read_csv(contact_csv)
    time_col = "time_sec" if "time_sec" in df.columns else "Time (s)"
    left_col = "left_contact" if "left_contact" in df.columns else "left_on"
    right_col = "right_contact" if "right_contact" in df.columns else "right_on"
    missing = [c for c in [time_col, left_col, right_col] if c not in df.columns]
    if missing:
        raise ValueError(f"{contact_csv} missing contact columns: {missing}")
    t = df[time_col].to_numpy(dtype=float)
    t = t - float(t[0])
    left = df[left_col].to_numpy(dtype=float) > 0
    right = df[right_col].to_numpy(dtype=float) > 0
    return _intervals_from_binary(t, left.astype(int)), _intervals_from_binary(t, right.astype(int)), "contact_csv"


def _support_from_gt_json(gt_json: Path, t: np.ndarray) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]], np.ndarray, str]:
    with open(gt_json, "r", encoding="utf-8") as f:
        gt = json.load(f)
    left_support = reconstruct_support_events(t, gt.get("left_hs_indices", []), gt.get("left_to_indices", []))
    right_support = reconstruct_support_events(t, gt.get("right_hs_indices", []), gt.get("right_to_indices", []))
    hs_times = finite_sorted_times(list(left_support["hs_times"]) + list(right_support["hs_times"]))
    return left_support["stance_intervals"], right_support["stance_intervals"], hs_times, "gt_json_reference_derived"


def _resample_feature(t: np.ndarray, sig: np.ndarray, grid_t: np.ndarray) -> np.ndarray:
    return np.interp(grid_t, t, sig).astype(float)


def _build_feature_signals(t: np.ndarray, raw: Dict[str, np.ndarray], fs: float, band_low: float, band_high: float) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for key, sig in raw.items():
        scaled = demean_and_scale(sig)
        try:
            out[f"{key}_bp"] = bandpass(scaled, fs, band_low, band_high)
        except Exception:
            out[f"{key}_bp"] = scaled
    # Magnitude-invariant axis summary useful across arbitrary placements.
    xyz_energy = np.sqrt(out["x_bp"] ** 2 + out["y_bp"] ** 2 + out["z_bp"] ** 2)
    out["xyz_bp_mag"] = demean_and_scale(xyz_energy)
    return out


def _support_durations_in_window(
    start: float,
    end: float,
    left_stance: List[Tuple[float, float]],
    right_stance: List[Tuple[float, float]],
) -> Tuple[float, float]:
    left = interval_union_duration(left_stance, start, end)
    right = interval_union_duration(right_stance, start, end)
    ds = interval_overlap_duration(left_stance, right_stance, start, end)
    ss = max(0.0, left + right - 2.0 * ds)
    return float(ds), float(ss)


def _build_dataset(
    rows: Sequence[ManifestRow],
    *,
    qa_min_duration_sec: float,
    qa_max_missing_ratio: float,
    qa_max_gap_sec: float,
    qa_resample_sampling_cv: float,
    qa_max_sampling_cv: float,
    qa_max_abnormal_ratio: float,
    band_low: float,
    band_high: float,
    sample_phase_bins: int,
    window_mode: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    trial_rows: List[Dict[str, Any]] = []
    sample_rows: List[Dict[str, Any]] = []

    for row in rows:
        t, raw = _load_raw_signal(row.raw_csv)
        qa = assess_time_series_quality(
            t,
            raw["mag"],
            min_duration_sec=qa_min_duration_sec,
            max_missing_ratio=qa_max_missing_ratio,
            max_gap_sec=qa_max_gap_sec,
            resample_sampling_cv=qa_resample_sampling_cv,
            max_sampling_cv=qa_max_sampling_cv,
            max_abnormal_ratio=qa_max_abnormal_ratio,
        )
        candidate_times = _load_candidate_times(row.candidate_events_csv)
        left_stance: List[Tuple[float, float]] = []
        right_stance: List[Tuple[float, float]] = []
        hs_times = np.array([], dtype=float)
        label_source = "missing"
        if row.contact_csv is not None:
            left_stance, right_stance, label_source = _support_from_contact_csv(row.contact_csv)
        elif row.gt_json is not None:
            left_stance, right_stance, hs_times, label_source = _support_from_gt_json(row.gt_json, t)

        candidate_windows = stride_windows_from_events(candidate_times, window_mode=window_mode)
        candidate_support = support_stats_for_windows(candidate_windows, left_stance, right_stance)
        canonical_support: Dict[str, float] | None = None
        if hs_times.size >= 3:
            canonical_support = support_stats_for_windows(stride_windows_from_events(hs_times, window_mode=window_mode), left_stance, right_stance)
        cand_metrics = candidate_stride_metrics(candidate_times)

        trial_rows.append(
            {
                "trial": row.trial,
                "placement": row.placement,
                "subject": row.subject,
                "session": row.session,
                "label_source": label_source,
                "qa_status": qa.status,
                "qa_reason": qa.reason,
                "qa_resampled": bool(qa.resampled),
                "qa_duration_sec": qa.duration_sec,
                "qa_sampling_rate_hz": qa.sampling_rate_hz,
                "qa_sampling_cv": qa.sampling_cv,
                "qa_max_gap_sec": qa.max_gap_sec,
                "left_stance_intervals": int(len(left_stance)),
                "right_stance_intervals": int(len(right_stance)),
                "candidate_window_n": int(candidate_support["n_stride_windows"]),
                "canonical_window_n": int(canonical_support["n_stride_windows"]) if canonical_support else 0,
                **cand_metrics,
                "candidate_window_ref_stride_time_sec": candidate_support["mean_stride_time_sec"],
                "candidate_window_ref_double_support_time_sec": candidate_support["double_support_time_sec"],
                "candidate_window_ref_single_support_time_sec": candidate_support["single_support_time_sec"],
                "canonical_ref_stride_time_sec": canonical_support["mean_stride_time_sec"] if canonical_support else float("nan"),
                "canonical_ref_double_support_time_sec": canonical_support["double_support_time_sec"] if canonical_support else float("nan"),
                "canonical_ref_single_support_time_sec": canonical_support["single_support_time_sec"] if canonical_support else float("nan"),
            }
        )

        if qa.status != "pass" or qa.sampling_rate_hz <= 0 or len(candidate_windows) == 0:
            continue
        if not left_stance or not right_stance:
            continue
        signals = _build_feature_signals(t, raw, float(qa.sampling_rate_hz), band_low, band_high)
        phase = np.linspace(0.0, 1.0, int(sample_phase_bins), dtype=float)
        for cycle_index, (_idx, start, end) in enumerate(candidate_windows):
            dur = float(end - start)
            if not np.isfinite(dur) or dur <= 0:
                continue
            grid_t = float(start) + phase * dur
            left_on, right_on, ds, ss = support_flags_on_grid(grid_t, left_stance, right_stance)
            ds_time, ss_time = _support_durations_in_window(start, end, left_stance, right_stance)
            if not np.isfinite(ds_time) or not np.isfinite(ss_time):
                continue
            feats = {k: _resample_feature(t, v, grid_t) for k, v in signals.items()}
            mag = feats["mag_bp"]
            deriv = np.gradient(mag, phase)
            deriv2 = np.gradient(deriv, phase)
            cycle_rms = float(np.sqrt(np.mean(np.square(mag)))) if len(mag) else float("nan")
            for i, ph in enumerate(phase):
                sample_rows.append(
                    {
                        "trial": row.trial,
                        "placement": row.placement,
                        "subject": row.subject,
                        "session": row.session,
                        "cycle_index": int(cycle_index),
                        "phase_index": int(i),
                        "phase": float(ph),
                        "sin1": float(np.sin(2.0 * np.pi * ph)),
                        "cos1": float(np.cos(2.0 * np.pi * ph)),
                        "sin2": float(np.sin(4.0 * np.pi * ph)),
                        "cos2": float(np.cos(4.0 * np.pi * ph)),
                        "candidate_cycle_duration_sec": dur,
                        "candidate_cycle_rms": cycle_rms,
                        "mag_bp": float(feats["mag_bp"][i]),
                        "x_bp": float(feats["x_bp"][i]),
                        "y_bp": float(feats["y_bp"][i]),
                        "z_bp": float(feats["z_bp"][i]),
                        "xyz_bp_mag": float(feats["xyz_bp_mag"][i]),
                        "mag_deriv": float(deriv[i]),
                        "mag_deriv2": float(deriv2[i]),
                        "gold_left_on": int(left_on[i]),
                        "gold_right_on": int(right_on[i]),
                        "gold_ds_label": int(ds[i]),
                        "gold_ss_label": int(ss[i]),
                        "gold_cycle_double_support_time_sec": ds_time,
                        "gold_cycle_single_support_time_sec": ss_time,
                    }
                )

    trial_df = pd.DataFrame(trial_rows).sort_values(["placement", "trial"]).reset_index(drop=True)
    sample_df = (
        pd.DataFrame(sample_rows).sort_values(["placement", "trial", "cycle_index", "phase_index"]).reset_index(drop=True)
        if sample_rows
        else pd.DataFrame()
    )
    return trial_df, sample_df


def _feature_columns(df: pd.DataFrame, mode: str) -> List[str]:
    c1 = ["phase", "sin1", "cos1", "sin2", "cos2", "candidate_cycle_duration_sec", "candidate_cycle_rms"]
    raw = ["mag_bp", "x_bp", "y_bp", "z_bp", "xyz_bp_mag", "mag_deriv", "mag_deriv2"]
    if mode == "c1_only":
        return c1
    if mode == "raw_only":
        return ["phase", "sin1", "cos1", "sin2", "cos2"] + raw
    if mode == "c1_assisted":
        return c1 + raw
    raise ValueError(f"Unknown feature mode: {mode}")


def _weighted_fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float, weights: np.ndarray | None) -> Tuple[np.ndarray, float]:
    mean, std = fit_standardizer(x)
    xs = apply_standardizer(x, mean, std)
    yy = y.astype(float)
    if weights is None:
        coef, intercept = fit_ridge_closed_form(xs, yy, alpha)
        return np.r_[intercept, coef], 0.0  # type: ignore[return-value]
    w = np.asarray(weights, dtype=float)
    w = np.where(np.isfinite(w) & (w > 0), w, 1.0)
    sw = np.sqrt(w / float(np.mean(w)))
    y_mean = float(np.average(yy, weights=w))
    xw = xs * sw[:, None]
    yw = (yy - y_mean) * sw
    reg = float(alpha) * np.eye(xs.shape[1], dtype=float)
    coef = np.linalg.solve(xw.T @ xw + reg, xw.T @ yw)
    packed = np.r_[y_mean, coef]
    return packed.astype(float), 0.0


def _predict_packed_ridge(x: np.ndarray, packed: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    xs = apply_standardizer(x, mean, std)
    return np.clip(xs @ packed[1:] + float(packed[0]), 0.0, 1.0)


def _fit_model(train_df: pd.DataFrame, feature_cols: List[str], alpha: float, *, placement_balanced: bool) -> Dict[str, Any]:
    x = train_df[feature_cols].to_numpy(dtype=float)
    y = train_df["gold_ds_label"].to_numpy(dtype=float)
    mean, std = fit_standardizer(x)
    xs = apply_standardizer(x, mean, std)
    weights = None
    if placement_balanced:
        counts = train_df["placement"].value_counts().to_dict()
        weights = np.asarray([1.0 / max(1, counts.get(p, 1)) for p in train_df["placement"]], dtype=float)
    if weights is None:
        coef, intercept = fit_ridge_closed_form(xs, y, alpha)
        packed = np.r_[intercept, coef]
    else:
        w = weights
        sw = np.sqrt(w / float(np.mean(w)))
        y_mean = float(np.average(y, weights=w))
        coef = np.linalg.solve((xs * sw[:, None]).T @ (xs * sw[:, None]) + float(alpha) * np.eye(xs.shape[1]), (xs * sw[:, None]).T @ ((y - y_mean) * sw))
        packed = np.r_[y_mean, coef]
    return {"feature_cols": feature_cols, "mean": mean, "std": std, "packed": packed.astype(float), "alpha": float(alpha)}


def _select_alpha(train_df: pd.DataFrame, feature_cols: List[str], *, group_col: str, placement_balanced: bool) -> Dict[str, Any]:
    groups = sorted(train_df[group_col].dropna().astype(str).unique().tolist())
    rows: List[Dict[str, Any]] = []
    best_alpha = None
    best_score = None
    for alpha in ALPHA_GRID:
        scores: List[float] = []
        for heldout in groups:
            tr = train_df[train_df[group_col].astype(str) != heldout].copy()
            va = train_df[train_df[group_col].astype(str) == heldout].copy()
            if tr.empty or va.empty:
                continue
            model = _fit_model(tr, feature_cols, float(alpha), placement_balanced=placement_balanced)
            pred = _predict_packed_ridge(
                va[feature_cols].to_numpy(dtype=float),
                model["packed"],
                model["mean"],
                model["std"],
            )
            scores.append(float(np.median(np.abs(pred - va["gold_ds_label"].to_numpy(dtype=float)))))
        score = float(np.median(scores)) if scores else float("nan")
        rows.append({"alpha": float(alpha), "median_abs_error_cv": score})
        if np.isfinite(score) and (best_score is None or score < best_score):
            best_score = score
            best_alpha = float(alpha)
    if best_alpha is None:
        best_alpha = 10.0
        best_score = float("nan")
    return {"selected_alpha": float(best_alpha), "selected_score": float(best_score), "rows": rows}


def _trial_predictions(sample_df: pd.DataFrame, trial_df: pd.DataFrame, variant: str, probs: np.ndarray) -> pd.DataFrame:
    work = sample_df.copy()
    work[f"{variant}_prob_ds"] = np.clip(probs.astype(float), 0.0, 1.0)
    rows: List[Dict[str, Any]] = []
    for (trial, cycle), sdf in work.groupby(["trial", "cycle_index"], observed=False):
        sdf = sdf.sort_values("phase_index")
        dur = float(sdf["candidate_cycle_duration_sec"].iloc[0])
        ds_frac = float(sdf[f"{variant}_prob_ds"].mean())
        rows.append(
            {
                "trial": trial,
                "cycle_index": int(cycle),
                f"{variant}_cycle_double_support_time_sec": ds_frac * dur,
                f"{variant}_cycle_single_support_time_sec": (1.0 - ds_frac) * dur,
                "candidate_cycle_duration_sec": dur,
            }
        )
    cycle_df = pd.DataFrame(rows)
    agg = (
        cycle_df.groupby("trial", observed=False)
        .agg(
            **{
                f"{variant}_double_support_time_sec": (f"{variant}_cycle_double_support_time_sec", "mean"),
                f"{variant}_single_support_time_sec": (f"{variant}_cycle_single_support_time_sec", "mean"),
                f"{variant}_mean_candidate_stride_time_sec": ("candidate_cycle_duration_sec", "mean"),
            }
        )
        .reset_index()
    )
    out = trial_df.merge(agg, on="trial", how="left")
    return out


def _add_error_columns(df: pd.DataFrame, variant: str, reference_prefix: str) -> pd.DataFrame:
    out = df.copy()
    for metric_col, _name in METRIC_SPECS:
        pred_col = f"{variant}_{metric_col}"
        ref_col = f"{reference_prefix}_{metric_col}"
        rows = [error_metrics(p, r) for p, r in zip(out[pred_col], out[ref_col], strict=False)]
        for key in ["signed_error", "abs_error", "rel_error_pct", "abs_rel_error_pct"]:
            out[f"{variant}_{reference_prefix}_{metric_col}_{key}"] = [row[key] for row in rows]
    return out


def _aggregate(df: pd.DataFrame, variant: str, reference_prefix: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for metric_col, name in METRIC_SPECS:
        bundle = aggregate_metric_pair(
            df,
            pred_col=f"{variant}_{metric_col}",
            ref_col=f"{reference_prefix}_{metric_col}",
            err_prefix=f"{variant}_{reference_prefix}_{metric_col}",
        )
        bundle["support_level"] = support_level(bundle["median_abs_rel_error_pct"], bundle["icc_2_1"])
        out[name] = bundle
    return out


def _sample_detection_metrics(df: pd.DataFrame, prob_col: str) -> Dict[str, float]:
    y = df["gold_ds_label"].to_numpy(dtype=int)
    p = df[prob_col].to_numpy(dtype=float)
    mask = np.isfinite(p)
    y = y[mask]
    p = p[mask]
    if len(y) == 0:
        return {"n_samples": 0, "f1_at_0p5": float("nan"), "auroc": float("nan"), "brier": float("nan")}
    pred = (p >= 0.5).astype(int)
    tp = float(np.sum((pred == 1) & (y == 1)))
    fp = float(np.sum((pred == 1) & (y == 0)))
    fn = float(np.sum((pred == 0) & (y == 1)))
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    # Rank-based AUROC without sklearn.
    pos = p[y == 1]
    neg = p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        auroc = float("nan")
    else:
        vals = np.concatenate([pos, neg])
        order = np.argsort(vals)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, len(vals) + 1, dtype=float)
        auroc = float((np.sum(ranks[: len(pos)]) - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))
    return {
        "n_samples": int(len(y)),
        "f1_at_0p5": float(f1),
        "auroc": auroc,
        "brier": float(np.mean((p - y) ** 2)),
        "ds_rate": float(np.mean(y)),
    }


def _write_bland_altman(out_dir: Path, df: pd.DataFrame, variant: str, reference_prefix: str) -> None:
    ba = out_dir / "bland_altman_figures"
    ba.mkdir(parents=True, exist_ok=True)
    for metric_col, name in METRIC_SPECS:
        plot_bland_altman(
            df[f"{variant}_{metric_col}"],
            df[f"{reference_prefix}_{metric_col}"],
            ba / f"{variant}_{reference_prefix}_{name}.png",
            title=f"{variant} vs {reference_prefix}: {name}",
            ylabel="Prediction - reference",
        )


def _make_splits(trial_df: pd.DataFrame, eval_mode: str, calibration_fraction: float) -> List[Dict[str, Any]]:
    placements = sorted(trial_df.loc[trial_df["qa_status"] == "pass", "placement"].dropna().astype(str).unique().tolist())
    if eval_mode == "auto":
        eval_mode = "leave_one_placement" if len(placements) >= 2 else "single_placement_holdout"
    folds: List[Dict[str, Any]] = []
    if eval_mode == "leave_one_placement":
        if len(placements) < 2:
            raise RuntimeError("leave_one_placement requires at least two placements.")
        for placement in placements:
            test_trials = trial_df[(trial_df["qa_status"] == "pass") & (trial_df["placement"].astype(str) == placement)]["trial"].astype(str).tolist()
            train_trials = trial_df[(trial_df["qa_status"] == "pass") & (trial_df["placement"].astype(str) != placement)]["trial"].astype(str).tolist()
            folds.append({"fold": f"heldout_{placement}", "heldout_placement": placement, "train_trials": train_trials, "test_trials": test_trials})
    elif eval_mode == "single_placement_holdout":
        retained = trial_df[trial_df["qa_status"] == "pass"].copy()
        retained["split"] = [stable_split(str(t), calibration_fraction) for t in retained["trial"]]
        train_trials = retained[retained["split"] == "calibration"]["trial"].astype(str).tolist()
        test_trials = retained[retained["split"] == "test"]["trial"].astype(str).tolist()
        folds.append({"fold": "stable_trial_holdout", "heldout_placement": "none", "train_trials": train_trials, "test_trials": test_trials})
    elif eval_mode == "within_placement":
        for placement in placements:
            retained = trial_df[(trial_df["qa_status"] == "pass") & (trial_df["placement"].astype(str) == placement)].copy()
            retained["split"] = [stable_split(str(t), calibration_fraction) for t in retained["trial"]]
            train_trials = retained[retained["split"] == "calibration"]["trial"].astype(str).tolist()
            test_trials = retained[retained["split"] == "test"]["trial"].astype(str).tolist()
            if train_trials and test_trials:
                folds.append(
                    {
                        "fold": f"within_{placement}",
                        "heldout_placement": f"within_{placement}",
                        "train_trials": train_trials,
                        "test_trials": test_trials,
                    }
                )
    else:
        raise ValueError(f"Unsupported eval_mode: {eval_mode}")
    if not folds:
        raise RuntimeError(f"No valid folds generated for eval_mode={eval_mode}.")
    return folds


def _run_variant(
    sample_df: pd.DataFrame,
    fold: Dict[str, Any],
    *,
    feature_mode: str,
    placement_balanced: bool,
    variant: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    train = sample_df[sample_df["trial"].astype(str).isin(fold["train_trials"])].copy()
    test = sample_df[sample_df["trial"].astype(str).isin(fold["test_trials"])].copy()
    if train.empty or test.empty:
        raise RuntimeError(f"Fold {fold['fold']} has empty train/test samples.")
    cols = _feature_columns(sample_df, feature_mode)
    group_col = "placement" if len(train["placement"].dropna().unique()) >= 2 else "trial"
    alpha_sel = _select_alpha(train, cols, group_col=group_col, placement_balanced=placement_balanced)
    model = _fit_model(train, cols, float(alpha_sel["selected_alpha"]), placement_balanced=placement_balanced)
    pred = _predict_packed_ridge(test[cols].to_numpy(dtype=float), model["packed"], model["mean"], model["std"])
    out = test[["trial", "cycle_index", "phase_index", "gold_ds_label", "gold_ss_label"]].copy()
    out[f"{variant}_prob_ds"] = pred
    return out, {"feature_mode": feature_mode, "placement_balanced": placement_balanced, "alpha_selection": alpha_sel}


def _write_summary(
    out_dir: Path,
    args: argparse.Namespace,
    trial_df: pd.DataFrame,
    qa_summary: Dict[str, Any],
    folds: List[Dict[str, Any]],
    aggregate: Dict[str, Any],
    placement_summary: pd.DataFrame,
) -> None:
    placements = sorted(trial_df["placement"].dropna().astype(str).unique().tolist())
    robust_ready = len(placements) >= 2 and any(str(f["heldout_placement"]) != "none" for f in folds)
    lines = [
        "# Candidate 1-Assisted Placement-Robust Support-State Evaluation",
        "",
        "## Design",
        "",
        "- Candidate 1 is used only as cycle/window and quality anchor.",
        "- The model predicts `P(double_support)` over normalized candidate cycles.",
        "- The pipeline does not infer HS/TO on the candidate side.",
        "",
        "## Data Readiness",
        "",
        f"- placements observed: `{placements}`",
        f"- placement-robust evaluation active: `{str(robust_ready).lower()}`",
        f"- retained trials: `{qa_summary['n_retained_tests']}` / `{qa_summary['n_total_tests']}`",
        f"- eval_mode: `{args.eval_mode}`",
        "",
    ]
    if not robust_ready:
        lines.extend(
            [
                "> This run is a fixed-placement smoke test. It validates the pipeline, but it cannot support an arbitrary-placement claim.",
                "",
            ]
        )
    lines.extend(
        [
            "## Headline Results",
            "",
            "| variant | reference | DS median abs rel err | DS ICC | SS median abs rel err | SS ICC |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for key, stats in aggregate["overall"].items():
        ds = stats["double_support"]
        ss = stats["single_support"]
        variant, ref = key.split("__", 1)
        lines.append(
            f"| {variant} | {ref} | {ds['median_abs_rel_error_pct']:.2f}% | {ds['icc_2_1']:.3f} | {ss['median_abs_rel_error_pct']:.2f}% | {ss['icc_2_1']:.3f} |"
        )
    lines.extend(["", "## Placement Breakdown", ""])
    if placement_summary.empty:
        lines.append("- No placement breakdown available.")
    else:
        lines.extend(
            [
                "| heldout_placement | variant | reference | metric | n | median abs rel err | ICC |",
                "| --- | --- | --- | --- | ---: | ---: | ---: |",
            ]
        )
        for row in placement_summary.to_dict(orient="records"):
            lines.append(
                f"| {row['heldout_placement']} | {row['variant']} | {row['reference']} | {row['metric']} | {int(row['n_trials'])} | {float(row['median_abs_rel_error_pct']):.2f}% | {float(row['icc_2_1']):.3f} |"
            )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- `candidate_window_ref` tests whether the model learned support occupancy inside Candidate-1 windows.",
            "- `canonical_ref` is reported only when HS-window references exist and tests compatibility with classical DS/SS.",
            "- A thesis-level placement-robust claim requires leave-one-placement-out success, not this smoke test alone.",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Candidate 1-assisted placement-robust DS/SS support-state model.")
    p.add_argument("--manifest", default="", help="CSV with trial, placement, raw_csv, candidate_events_csv, and gt_json or contact_csv.")
    p.add_argument("--refined-run", default=str(REPO_ROOT / "results/phase3/phase3_candidate1_refined_public_apply_20260408_global_mainline"))
    p.add_argument("--ground-truth-dir", default=str(REPO_ROOT / "data/public_datasets/clinical_gait/converted"))
    p.add_argument("--eval-mode", default="auto", choices=["auto", "leave_one_placement", "within_placement", "single_placement_holdout"])
    p.add_argument("--calibration-fraction", type=float, default=0.20)
    p.add_argument("--window-mode", default="sliding", choices=["sliding", "even", "odd"])
    p.add_argument("--sample-phase-bins", type=int, default=101)
    p.add_argument("--band-low", type=float, default=0.6)
    p.add_argument("--band-high", type=float, default=3.0)
    p.add_argument("--qa-min-duration-sec", type=float, default=10.0)
    p.add_argument("--qa-max-missing-ratio", type=float, default=0.02)
    p.add_argument("--qa-max-gap-sec", type=float, default=0.50)
    p.add_argument("--qa-resample-sampling-cv", type=float, default=0.05)
    p.add_argument("--qa-max-sampling-cv", type=float, default=0.10)
    p.add_argument("--qa-max-abnormal-ratio", type=float, default=0.02)
    p.add_argument("--output-dir", default="")
    return p.parse_args()


def _manifest_schema() -> Dict[str, Any]:
    return {
        "required_columns": {
            "trial": "Stable trial identifier.",
            "placement": "Phone placement label, e.g. right_pocket, left_pocket, handheld, bag.",
            "raw_csv": "Path to smartphone IMU CSV with Time (s), Linear Acceleration x/y/z, and optional Absolute acceleration.",
            "candidate_events_csv": "Path to Candidate 1 refined events.csv with event_time_sec.",
        },
        "label_columns": {
            "gt_json": "Optional reference-derived HS/TO JSON in the converted clinical_gait schema.",
            "contact_csv": "Optional continuous contact occupancy CSV with time_sec, left_contact, right_contact.",
        },
        "optional_columns": {
            "subject": "Subject identifier for subject/session-heldout analysis.",
            "session": "Recording/session identifier.",
        },
        "notes": [
            "Use either gt_json or contact_csv per row.",
            "contact_csv is preferred for the thesis claim because it represents contact occupancy rather than an inference-time HS/TO pipeline.",
            "Relative paths are resolved from the manifest CSV directory.",
        ],
    }


def _feature_schema() -> Dict[str, Any]:
    return {
        "candidate1_only": _feature_columns(pd.DataFrame(), "c1_only"),
        "raw_only": _feature_columns(pd.DataFrame(), "raw_only"),
        "candidate1_assisted": _feature_columns(pd.DataFrame(), "c1_assisted"),
        "target": "gold_ds_label per normalized Candidate-1 cycle phase sample",
        "prediction": "P(double_support); P(single_support) is derived as 1 - P(double_support)",
    }


def main() -> None:
    args = _parse_args()
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / "placement_robust_support_state" / f"candidate1_assisted_support_state_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = (
        _read_manifest(Path(args.manifest).expanduser().resolve())
        if args.manifest
        else _fallback_manifest(Path(args.refined_run).expanduser().resolve(), Path(args.ground_truth_dir).expanduser().resolve())
    )
    if not rows:
        raise RuntimeError("No paired trials found.")

    trial_df, sample_df = _build_dataset(
        rows,
        qa_min_duration_sec=float(args.qa_min_duration_sec),
        qa_max_missing_ratio=float(args.qa_max_missing_ratio),
        qa_max_gap_sec=float(args.qa_max_gap_sec),
        qa_resample_sampling_cv=float(args.qa_resample_sampling_cv),
        qa_max_sampling_cv=float(args.qa_max_sampling_cv),
        qa_max_abnormal_ratio=float(args.qa_max_abnormal_ratio),
        band_low=float(args.band_low),
        band_high=float(args.band_high),
        sample_phase_bins=int(args.sample_phase_bins),
        window_mode=str(args.window_mode),
    )
    if sample_df.empty:
        raise RuntimeError("No valid support-state samples were built.")

    folds = _make_splits(trial_df, str(args.eval_mode), float(args.calibration_fraction))
    variants = {
        "candidate1_only": {"feature_mode": "c1_only", "placement_balanced": False},
        "raw_shared": {"feature_mode": "raw_only", "placement_balanced": False},
        "candidate1_assisted_shared": {"feature_mode": "c1_assisted", "placement_balanced": False},
        "candidate1_assisted_balanced": {"feature_mode": "c1_assisted", "placement_balanced": True},
    }

    all_trial_preds: List[pd.DataFrame] = []
    all_sample_preds: List[pd.DataFrame] = []
    model_meta: Dict[str, Any] = {}
    for fold in folds:
        fold_trial = trial_df[trial_df["trial"].astype(str).isin(fold["test_trials"])].copy()
        fold_sample = sample_df[sample_df["trial"].astype(str).isin(fold["test_trials"])].copy()
        fold_trial["fold"] = fold["fold"]
        fold_trial["heldout_placement"] = fold["heldout_placement"]
        fold_sample["fold"] = fold["fold"]
        fold_sample["heldout_placement"] = fold["heldout_placement"]
        merged_trial = fold_trial.copy()
        merged_sample = fold_sample[["trial", "cycle_index", "phase_index", "fold", "heldout_placement", "gold_ds_label"]].copy()
        model_meta[fold["fold"]] = {}
        for variant, cfg in variants.items():
            sample_pred, meta = _run_variant(
                sample_df,
                fold,
                feature_mode=cfg["feature_mode"],
                placement_balanced=bool(cfg["placement_balanced"]),
                variant=variant,
            )
            sample_pred["fold"] = fold["fold"]
            sample_pred["heldout_placement"] = fold["heldout_placement"]
            trial_pred = _trial_predictions(fold_sample, fold_trial, variant, sample_pred[f"{variant}_prob_ds"].to_numpy(dtype=float))
            keep_cols = ["trial", f"{variant}_double_support_time_sec", f"{variant}_single_support_time_sec", f"{variant}_mean_candidate_stride_time_sec"]
            merged_trial = merged_trial.merge(trial_pred[keep_cols], on="trial", how="left")
            merged_sample = merged_sample.merge(
                sample_pred[["trial", "cycle_index", "phase_index", f"{variant}_prob_ds"]],
                on=["trial", "cycle_index", "phase_index"],
                how="left",
            )
            model_meta[fold["fold"]][variant] = meta
        all_trial_preds.append(merged_trial)
        all_sample_preds.append(merged_sample)

    per_trial = pd.concat(all_trial_preds, ignore_index=True)
    per_sample = pd.concat(all_sample_preds, ignore_index=True)
    references = ["candidate_window_ref", "canonical_ref"]
    for variant in variants:
        for ref in references:
            if f"{ref}_double_support_time_sec" not in per_trial.columns:
                continue
            per_trial = _add_error_columns(per_trial, variant, ref)

    overall: Dict[str, Any] = {}
    placement_rows: List[Dict[str, Any]] = []
    for variant in variants:
        for ref in references:
            ref_col = f"{ref}_double_support_time_sec"
            if ref_col not in per_trial.columns or not np.isfinite(per_trial[ref_col].to_numpy(dtype=float)).any():
                continue
            key = f"{variant}__{ref}"
            overall[key] = _aggregate(per_trial, variant, ref)
            _write_bland_altman(out_dir, per_trial, variant, ref)
            for placement, sdf in per_trial.groupby("heldout_placement", observed=False):
                stats = _aggregate(sdf, variant, ref)
                for metric, bundle in stats.items():
                    placement_rows.append(
                        {
                            "heldout_placement": str(placement),
                            "variant": variant,
                            "reference": ref,
                            "metric": metric,
                            "n_trials": bundle["n_trials"],
                            "median_abs_rel_error_pct": bundle["median_abs_rel_error_pct"],
                            "icc_2_1": bundle["icc_2_1"],
                            "pearson_corr": bundle["pearson_corr"],
                        }
                    )

    sample_metrics: List[Dict[str, Any]] = []
    for variant in variants:
        prob_col = f"{variant}_prob_ds"
        if prob_col in per_sample.columns:
            row = _sample_detection_metrics(per_sample, prob_col)
            row["variant"] = variant
            sample_metrics.append(row)

    placement_summary = pd.DataFrame(placement_rows)
    qa_summary = summarize_qa(trial_df.to_dict(orient="records"))
    aggregate = {
        "args": vars(args),
        "qa_summary": qa_summary,
        "folds": folds,
        "overall": overall,
        "sample_detection": sample_metrics,
        "model_meta": model_meta,
        "readiness": {
            "n_placements": int(trial_df["placement"].nunique()),
            "placements": sorted(trial_df["placement"].dropna().astype(str).unique().tolist()),
            "placement_robust_evaluation": bool(trial_df["placement"].nunique() >= 2 and len(folds) >= 2),
        },
    }

    trial_df.to_csv(out_dir / "dataset_trials.csv", index=False)
    per_trial.to_csv(out_dir / "per_trial_results.csv", index=False)
    per_sample.to_csv(out_dir / "per_sample_results.csv", index=False)
    placement_summary.to_csv(out_dir / "placement_breakdown.csv", index=False)
    pd.DataFrame(sample_metrics).to_csv(out_dir / "sample_detection_summary.csv", index=False)
    (out_dir / "model_meta.json").write_text(json.dumps(model_meta, indent=2), encoding="utf-8")
    (out_dir / "manifest_schema.json").write_text(json.dumps(_manifest_schema(), indent=2), encoding="utf-8")
    (out_dir / "feature_schema.json").write_text(json.dumps(_feature_schema(), indent=2), encoding="utf-8")
    (out_dir / "aggregate_results.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    (out_dir / "qa_summary.json").write_text(json.dumps(qa_summary, indent=2), encoding="utf-8")
    _write_summary(out_dir, args, trial_df, qa_summary, folds, aggregate, placement_summary)
    print(out_dir)


if __name__ == "__main__":
    main()
