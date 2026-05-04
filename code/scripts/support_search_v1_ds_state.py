#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

from src.support_search_common import (  # noqa: E402
    METRIC_SPECS_WITH_PHASE,
    SearchBuildResult,
    add_variant_error_columns,
    aggregate_variant_metrics,
    apply_standardizer,
    build_speed_bins,
    build_support_dataset,
    bundle_verdict,
    fit_ridge_closed_form,
    fit_standardizer,
    speed_bin_summary,
    stable_split,
    summarize_qa,
    write_bland_altman_figures,
)


ALPHA_GRID = [0.1, 1.0, 10.0, 100.0]
METHODS = ["v1_baseline", "linear_basic", "phase_amp_hist", "linear_rich_smoothed"]


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _add_neighbor_features(sample_df: pd.DataFrame) -> pd.DataFrame:
    out = sample_df.copy()
    grp = out.groupby(["trial", "cycle_index"], observed=False)
    out["wave_prev"] = grp["wave"].shift(1).fillna(out["wave"])
    out["wave_next"] = grp["wave"].shift(-1).fillna(out["wave"])
    out["deriv_prev"] = grp["deriv"].shift(1).fillna(out["deriv"])
    out["deriv_next"] = grp["deriv"].shift(-1).fillna(out["deriv"])
    out["phase2"] = np.square(out["phase"].astype(float))
    out["sin1"] = np.sin(2.0 * np.pi * out["phase"].astype(float))
    out["cos1"] = np.cos(2.0 * np.pi * out["phase"].astype(float))
    out["sin2"] = np.sin(4.0 * np.pi * out["phase"].astype(float))
    out["cos2"] = np.cos(4.0 * np.pi * out["phase"].astype(float))
    out["wave_abs"] = np.abs(out["wave"].astype(float))
    return out


def _feature_columns(sample_df: pd.DataFrame, feature_set: str) -> List[str]:
    basic = ["phase", "wave", "deriv", "deriv2", "candidate_cycle_duration_sec", "candidate_cycle_rms"]
    if feature_set == "basic":
        return basic
    if feature_set == "rich":
        return basic + [
            "phase2",
            "sin1",
            "cos1",
            "sin2",
            "cos2",
            "wave_prev",
            "wave_next",
            "deriv_prev",
            "deriv_next",
            "wave_abs",
        ]
    raise ValueError(f"Unsupported feature_set: {feature_set}")


def _select_alpha_samplewise(df_calib: pd.DataFrame, feature_cols: List[str]) -> Dict[str, Any]:
    trials = sorted(df_calib["trial"].dropna().astype(str).unique().tolist())
    rows: List[Dict[str, Any]] = []
    best_alpha = None
    best_score = None
    for alpha in ALPHA_GRID:
        fold_scores: List[float] = []
        for heldout in trials:
            train_df = df_calib[df_calib["trial"] != heldout].copy()
            val_df = df_calib[df_calib["trial"] == heldout].copy()
            if train_df.empty or val_df.empty:
                continue
            x_train = train_df[feature_cols].to_numpy(dtype=float)
            y_train = train_df["gold_ds_label"].to_numpy(dtype=float)
            x_val = val_df[feature_cols].to_numpy(dtype=float)
            y_val = val_df["gold_ds_label"].to_numpy(dtype=float)
            mean, std = fit_standardizer(x_train)
            coef, intercept = fit_ridge_closed_form(apply_standardizer(x_train, mean, std), y_train, float(alpha))
            pred = np.clip(apply_standardizer(x_val, mean, std) @ coef + float(intercept), 0.0, 1.0)
            fold_scores.append(float(np.median(np.abs(pred - y_val))))
        score = float(np.median(fold_scores)) if fold_scores else float("nan")
        rows.append({"alpha": float(alpha), "median_abs_error_cv": score})
        if np.isfinite(score) and (best_score is None or score < best_score or (score == best_score and float(alpha) < float(best_alpha))):
            best_score = score
            best_alpha = float(alpha)
    if best_alpha is None:
        raise RuntimeError("Could not select alpha.")
    return {"rows": rows, "selected_alpha": float(best_alpha), "selected_score": float(best_score)}


def _moving_average(x: np.ndarray, win: int) -> np.ndarray:
    if int(win) <= 1:
        return x.astype(float)
    kernel = np.ones(int(win), dtype=float) / float(win)
    return np.convolve(x.astype(float), kernel, mode="same")


def _cleanup_short_runs(binary: np.ndarray, min_len: int) -> np.ndarray:
    out = binary.astype(int).copy()
    n = len(out)
    if n == 0 or int(min_len) <= 1:
        return out
    start = 0
    while start < n:
        end = start + 1
        while end < n and out[end] == out[start]:
            end += 1
        if end - start < int(min_len):
            left = out[start - 1] if start > 0 else None
            right = out[end] if end < n else None
            fill = 0
            if left is None and right is not None:
                fill = int(right)
            elif right is None and left is not None:
                fill = int(left)
            elif left is not None and right is not None:
                fill = int(right if right == left else 0)
            out[start:end] = fill
        start = end
    return out


def _train_ridge_sample_model(df_train: pd.DataFrame, feature_cols: List[str], alpha: float) -> Dict[str, Any]:
    x_train = df_train[feature_cols].to_numpy(dtype=float)
    y_train = df_train["gold_ds_label"].to_numpy(dtype=float)
    mean, std = fit_standardizer(x_train)
    coef, intercept = fit_ridge_closed_form(apply_standardizer(x_train, mean, std), y_train, float(alpha))
    return {
        "feature_cols": feature_cols,
        "mean": mean,
        "std": std,
        "coef": coef,
        "intercept": float(intercept),
        "alpha": float(alpha),
    }


def _predict_ridge_sample_model(df: pd.DataFrame, model: Dict[str, Any]) -> np.ndarray:
    x = df[model["feature_cols"]].to_numpy(dtype=float)
    x_std = apply_standardizer(x, model["mean"], model["std"])
    return np.clip(x_std @ model["coef"] + float(model["intercept"]), 0.0, 1.0)


def _fit_hist_model(df_train: pd.DataFrame, phase_bins: int = 25, amp_quantiles: int = 3) -> Dict[str, Any]:
    phase_edges = np.linspace(0.0, 1.0, int(phase_bins) + 1)
    amp_edges = np.quantile(df_train["wave"].to_numpy(dtype=float), np.linspace(0.0, 1.0, int(amp_quantiles) + 1))
    amp_edges[0] -= 1e-9
    amp_edges[-1] += 1e-9
    tmp = df_train.copy()
    tmp["phase_bin"] = np.clip(np.digitize(tmp["phase"].to_numpy(dtype=float), phase_edges) - 1, 0, int(phase_bins) - 1)
    tmp["amp_bin"] = np.clip(np.digitize(tmp["wave"].to_numpy(dtype=float), amp_edges) - 1, 0, int(amp_quantiles) - 1)
    phase_only = tmp.groupby(["speed_bin", "phase_bin"], observed=False)["gold_ds_label"].mean().to_dict()
    phase_amp = tmp.groupby(["speed_bin", "phase_bin", "amp_bin"], observed=False)["gold_ds_label"].mean().to_dict()
    global_mean = float(tmp["gold_ds_label"].mean())
    return {
        "phase_edges": phase_edges.tolist(),
        "amp_edges": amp_edges.tolist(),
        "phase_only": {str(k): float(v) for k, v in phase_only.items()},
        "phase_amp": {str(k): float(v) for k, v in phase_amp.items()},
        "global_mean": global_mean,
        "phase_bins": int(phase_bins),
        "amp_quantiles": int(amp_quantiles),
    }


def _predict_hist_model(df: pd.DataFrame, model: Dict[str, Any]) -> np.ndarray:
    phase_edges = np.asarray(model["phase_edges"], dtype=float)
    amp_edges = np.asarray(model["amp_edges"], dtype=float)
    phase_bins = int(model["phase_bins"])
    amp_quantiles = int(model["amp_quantiles"])
    out = np.full(len(df), float(model["global_mean"]), dtype=float)
    phase_idx = np.clip(np.digitize(df["phase"].to_numpy(dtype=float), phase_edges) - 1, 0, phase_bins - 1)
    amp_idx = np.clip(np.digitize(df["wave"].to_numpy(dtype=float), amp_edges) - 1, 0, amp_quantiles - 1)
    for i, (spd, pb, ab) in enumerate(zip(df["speed_bin"].astype(str), phase_idx, amp_idx, strict=False)):
        key_full = str((spd, int(pb), int(ab)))
        key_phase = str((spd, int(pb)))
        if key_full in model["phase_amp"]:
            out[i] = float(model["phase_amp"][key_full])
        elif key_phase in model["phase_only"]:
            out[i] = float(model["phase_only"][key_phase])
    return np.clip(out, 0.0, 1.0)


def _tune_smoothing(df_calib_samples: pd.DataFrame, raw_probs: np.ndarray) -> Dict[str, Any]:
    work = df_calib_samples.copy()
    work["raw_prob"] = raw_probs
    best = None
    for smooth_win in [1, 5, 9]:
        for threshold in [0.35, 0.45, 0.55]:
            for min_run in [1, 3, 5]:
                cycle_rows: List[Dict[str, Any]] = []
                for (trial, cycle_index), sdf in work.groupby(["trial", "cycle_index"], observed=False):
                    probs = sdf.sort_values("phase_index")["raw_prob"].to_numpy(dtype=float)
                    probs = _moving_average(probs, smooth_win)
                    pred = (probs >= float(threshold)).astype(int)
                    pred = _cleanup_short_runs(pred, min_run)
                    dur = float(sdf["candidate_cycle_duration_sec"].iloc[0])
                    gold_ds = float(sdf["gold_ds_label"].mean() * dur)
                    gold_ss = float((1.0 - sdf["gold_ds_label"].mean()) * dur)
                    cycle_rows.append(
                        {
                            "trial": trial,
                            "pred_double_support_time_sec": float(pred.mean() * dur),
                            "pred_single_support_time_sec": float((1.0 - pred.mean()) * dur),
                            "gold_double_support_time_sec": gold_ds,
                            "gold_single_support_time_sec": gold_ss,
                        }
                    )
                cdf = pd.DataFrame(cycle_rows).groupby("trial", observed=False).mean(numeric_only=True).reset_index()
                rel = np.abs(
                    (cdf["pred_double_support_time_sec"] - cdf["gold_double_support_time_sec"])
                    / cdf["gold_double_support_time_sec"].replace(0, np.nan)
                )
                score = float(np.nanmedian(rel.to_numpy(dtype=float)) * 100.0)
                candidate = {
                    "smooth_win": int(smooth_win),
                    "threshold": float(threshold),
                    "min_run": int(min_run),
                    "score": score,
                }
                if best is None or score < best["score"]:
                    best = candidate
    if best is None:
        raise RuntimeError("Failed to tune smoothing.")
    return best


def _predict_cycle_fractions(
    df_samples: pd.DataFrame,
    method_name: str,
    sample_probs: np.ndarray,
    smoothing_cfg: Dict[str, Any] | None = None,
) -> pd.DataFrame:
    work = df_samples.copy()
    work["sample_prob"] = sample_probs
    rows: List[Dict[str, Any]] = []
    for (trial, cycle_index), sdf in work.groupby(["trial", "cycle_index"], observed=False):
        sdf = sdf.sort_values("phase_index")
        probs = sdf["sample_prob"].to_numpy(dtype=float)
        dur = float(sdf["candidate_cycle_duration_sec"].iloc[0])
        if smoothing_cfg is None:
            ds_frac = float(np.clip(np.mean(probs), 0.0, 1.0))
        else:
            probs = _moving_average(probs, int(smoothing_cfg["smooth_win"]))
            pred = (probs >= float(smoothing_cfg["threshold"])).astype(int)
            pred = _cleanup_short_runs(pred, int(smoothing_cfg["min_run"]))
            ds_frac = float(np.mean(pred))
        rows.append(
            {
                "trial": trial,
                "cycle_index": int(cycle_index),
                f"{method_name}_cycle_ds_fraction": ds_frac,
                f"{method_name}_cycle_ss_fraction": float(1.0 - ds_frac),
                f"{method_name}_cycle_ds_time_sec": float(ds_frac * dur),
                f"{method_name}_cycle_ss_time_sec": float((1.0 - ds_frac) * dur),
            }
        )
    return pd.DataFrame(rows)


def _baseline_trial_predictions(retained_trials: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    calibration = retained_trials[retained_trials["split"] == "calibration"].copy()
    template_df = (
        calibration.groupby("speed_bin", observed=False)["candidate_projected_double_support_fraction"]
        .agg(["count", "mean"])
        .reset_index()
        .rename(columns={"count": "n_trials", "mean": "mean_ds_fraction"})
    )
    template_df["mean_ss_fraction"] = 1.0 - template_df["mean_ds_fraction"].astype(float)
    template_map = {
        str(row["speed_bin"]): {
            "mean_ds_fraction": float(row["mean_ds_fraction"]),
            "mean_ss_fraction": float(row["mean_ss_fraction"]),
        }
        for row in template_df.to_dict(orient="records")
    }
    out = retained_trials.copy()
    out["v1_baseline_double_support_time_sec"] = out["speed_bin"].map({k: v["mean_ds_fraction"] for k, v in template_map.items()}).astype(float) * out["candidate_stride_time_sec"].astype(float)
    out["v1_baseline_single_support_time_sec"] = out["speed_bin"].map({k: v["mean_ss_fraction"] for k, v in template_map.items()}).astype(float) * out["candidate_stride_time_sec"].astype(float)
    out["v1_baseline_mean_swing_time_sec"] = 0.5 * out["v1_baseline_single_support_time_sec"].astype(float)
    out["v1_baseline_mean_stance_time_sec"] = out["v1_baseline_double_support_time_sec"].astype(float) + out["v1_baseline_mean_swing_time_sec"].astype(float)
    return out, template_df


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Support search v1: sample-level DS-state models.")
    p.add_argument("--refined-run", default=str(REPO_ROOT / "results/phase3/phase3_candidate1_refined_public_apply_20260408_global_mainline"))
    p.add_argument("--ground-truth-dir", default=str(REPO_ROOT / "data/public_datasets/clinical_gait/converted"))
    p.add_argument("--calibration-fraction", type=float, default=0.20)
    p.add_argument("--window-mode", default="sliding", choices=["sliding", "even", "odd"])
    p.add_argument("--band-low", type=float, default=0.6)
    p.add_argument("--band-high", type=float, default=3.0)
    p.add_argument("--sample-phase-bins", type=int, default=101)
    p.add_argument("--cycle-phase-bins", type=int, default=24)
    p.add_argument("--qa-min-duration-sec", type=float, default=10.0)
    p.add_argument("--qa-max-missing-ratio", type=float, default=0.02)
    p.add_argument("--qa-max-gap-sec", type=float, default=0.50)
    p.add_argument("--qa-resample-sampling-cv", type=float, default=0.05)
    p.add_argument("--qa-max-sampling-cv", type=float, default=0.10)
    p.add_argument("--qa-max-abnormal-ratio", type=float, default=0.02)
    p.add_argument("--output-dir", default="")
    return p.parse_args()


def _write_summary(
    out_dir: Path,
    args: argparse.Namespace,
    qa_summary: Dict[str, Any],
    speed_bins: List[float],
    template_df: pd.DataFrame,
    method_meta: Dict[str, Any],
    bundles: Dict[str, Dict[str, Dict[str, Any]]],
    acceptance: Dict[str, Any],
) -> None:
    lines: List[str] = [
        "# Support Search V1 DS-State",
        "",
        "## Setup",
        "",
        f"- window_mode: `{args.window_mode}`",
        f"- retained trials: `{qa_summary['n_retained_tests']}` / `{qa_summary['n_total_tests']}`",
        f"- sample phase bins: `{int(args.sample_phase_bins)}`",
        f"- speed bin edges: `{[round(x, 4) for x in speed_bins]}`",
        "",
        "## Baseline Template",
        "",
        "| speed_bin | n_trials | mean_ds_fraction | mean_ss_fraction |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in template_df.to_dict(orient="records"):
        lines.append(
            f"| {row['speed_bin']} | {int(row['n_trials'])} | {float(row['mean_ds_fraction']):.4f} | {float(row['mean_ss_fraction']):.4f} |"
        )
    lines.extend(["", "## Method Results", ""])
    for method in METHODS:
        bundle = bundles[method]
        lines.append(f"### {method}")
        lines.append(f"- verdict: `{bundle_verdict(bundle, ['double_support', 'single_support'])}`")
        if method in method_meta:
            meta = method_meta[method]
            if "selected_alpha" in meta:
                lines.append(f"- selected alpha: `{float(meta['selected_alpha']):.1f}`")
            if "selected_score" in meta:
                lines.append(f"- calibration score: `{float(meta['selected_score']):.4f}`")
            if "smoothing" in meta:
                lines.append(f"- smoothing: `{meta['smoothing']}`")
        lines.append(
            f"- DS median abs relative error / ICC: `{bundle['double_support']['median_abs_rel_error_pct']:.2f}% / {bundle['double_support']['icc_2_1']:.3f}`"
        )
        lines.append(
            f"- SS median abs relative error / ICC: `{bundle['single_support']['median_abs_rel_error_pct']:.2f}% / {bundle['single_support']['icc_2_1']:.3f}`"
        )
        lines.append(
            f"- mean stance median abs relative error / ICC: `{bundle['mean_stance']['median_abs_rel_error_pct']:.2f}% / {bundle['mean_stance']['icc_2_1']:.3f}`"
        )
        lines.append(
            f"- mean swing median abs relative error / ICC: `{bundle['mean_swing']['median_abs_rel_error_pct']:.2f}% / {bundle['mean_swing']['icc_2_1']:.3f}`"
        )
        lines.append("")
    lines.extend(
        [
            "## Acceptance",
            "",
            f"- best method: `{acceptance['best_method']}`",
            f"- DS beats original v1 on both headline metrics: `{str(bool(acceptance['ds_beats_v1'])).lower()}`",
            f"- DS meets stage target (`<=20%` and `ICC>=0.60`): `{str(bool(acceptance['ds_target_met'])).lower()}`",
            f"- SS materially regressed vs v1: `{str(bool(acceptance['ss_regressed'])).lower()}`",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = _parse_args()
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / "support_search" / f"support_search_v1_ds_state_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    data = build_support_dataset(
        Path(args.refined_run).expanduser().resolve(),
        Path(args.ground_truth_dir).expanduser().resolve(),
        qa_min_duration_sec=float(args.qa_min_duration_sec),
        qa_max_missing_ratio=float(args.qa_max_missing_ratio),
        qa_max_gap_sec=float(args.qa_max_gap_sec),
        qa_resample_sampling_cv=float(args.qa_resample_sampling_cv),
        qa_max_sampling_cv=float(args.qa_max_sampling_cv),
        qa_max_abnormal_ratio=float(args.qa_max_abnormal_ratio),
        band_low=float(args.band_low),
        band_high=float(args.band_high),
        cycle_phase_bins=int(args.cycle_phase_bins),
        sample_phase_bins=int(args.sample_phase_bins),
        window_mode=str(args.window_mode),
    )
    qa_summary = summarize_qa(data.trial_df.to_dict(orient="records"))

    trial_df = data.trial_df.copy()
    trial_df["split"] = [stable_split(str(trial), float(args.calibration_fraction)) for trial in trial_df["trial"]]
    retained = trial_df[trial_df["qa_status"] == "pass"].copy()
    retained, speed_bins = build_speed_bins(retained)
    speed_bin_map = dict(zip(retained["trial"], retained["speed_bin"], strict=False))

    sample_df = _add_neighbor_features(data.sample_df.copy())
    sample_df["split"] = sample_df["trial"].map(dict(zip(trial_df["trial"], trial_df["split"], strict=False)))
    sample_df["speed_bin"] = sample_df["trial"].map(speed_bin_map)
    sample_df = sample_df[sample_df["trial"].isin(retained["trial"])].copy()
    calib_samples = sample_df[sample_df["split"] == "calibration"].copy()
    test_samples = sample_df[sample_df["split"] == "test"].copy()
    if calib_samples.empty or test_samples.empty:
        raise RuntimeError("Need non-empty calibration and test samples.")

    retained, template_df = _baseline_trial_predictions(retained)

    method_meta: Dict[str, Any] = {}
    cycle_preds: List[pd.DataFrame] = []

    basic_cols = _feature_columns(sample_df, "basic")
    basic_sel = _select_alpha_samplewise(calib_samples, basic_cols)
    basic_model = _train_ridge_sample_model(calib_samples, basic_cols, float(basic_sel["selected_alpha"]))
    sample_df["linear_basic_prob"] = _predict_ridge_sample_model(sample_df, basic_model)
    cycle_preds.append(_predict_cycle_fractions(sample_df, "linear_basic", sample_df["linear_basic_prob"].to_numpy(dtype=float)))
    method_meta["linear_basic"] = basic_sel

    hist_model = _fit_hist_model(calib_samples, phase_bins=25, amp_quantiles=3)
    sample_df["phase_amp_hist_prob"] = _predict_hist_model(sample_df, hist_model)
    cycle_preds.append(_predict_cycle_fractions(sample_df, "phase_amp_hist", sample_df["phase_amp_hist_prob"].to_numpy(dtype=float)))
    method_meta["phase_amp_hist"] = {"phase_bins": 25, "amp_quantiles": 3}

    rich_cols = _feature_columns(sample_df, "rich")
    rich_sel = _select_alpha_samplewise(calib_samples, rich_cols)
    rich_model = _train_ridge_sample_model(calib_samples, rich_cols, float(rich_sel["selected_alpha"]))
    sample_df["linear_rich_raw_prob"] = _predict_ridge_sample_model(sample_df, rich_model)
    smoothing_cfg = _tune_smoothing(calib_samples, sample_df.loc[calib_samples.index, "linear_rich_raw_prob"].to_numpy(dtype=float))
    cycle_preds.append(
        _predict_cycle_fractions(
            sample_df,
            "linear_rich_smoothed",
            sample_df["linear_rich_raw_prob"].to_numpy(dtype=float),
            smoothing_cfg=smoothing_cfg,
        )
    )
    method_meta["linear_rich_smoothed"] = {
        "selected_alpha": rich_sel["selected_alpha"],
        "selected_score": rich_sel["selected_score"],
        "smoothing": smoothing_cfg,
    }

    merged = retained.copy()
    for cdf in cycle_preds:
        merged = merged.merge(
            cdf.groupby("trial", observed=False)
            .mean(numeric_only=True)
            .reset_index()
            .rename(columns={
                c: c.replace("_cycle_", "_") if "_cycle_" in c else c
                for c in cdf.columns
            }),
            on="trial",
            how="left",
        )

    for method in METHODS:
        if method == "v1_baseline":
            prefix = "v1_baseline_"
        else:
            merged[f"{method}_double_support_time_sec"] = merged[f"{method}_ds_time_sec"].astype(float)
            merged[f"{method}_single_support_time_sec"] = merged[f"{method}_ss_time_sec"].astype(float)
            merged[f"{method}_mean_swing_time_sec"] = 0.5 * merged[f"{method}_single_support_time_sec"].astype(float)
            merged[f"{method}_mean_stance_time_sec"] = merged[f"{method}_double_support_time_sec"].astype(float) + merged[f"{method}_mean_swing_time_sec"].astype(float)
            prefix = f"{method}_"
        merged = add_variant_error_columns(merged, prefix, METRIC_SPECS_WITH_PHASE)

    df_test = merged[merged["split"] == "test"].copy()
    bundles = {method: aggregate_variant_metrics(df_test, f"{method}_", METRIC_SPECS_WITH_PHASE) for method in METHODS}

    best_method = min(
        [m for m in METHODS if m != "v1_baseline"],
        key=lambda m: (
            bundles[m]["double_support"]["median_abs_rel_error_pct"],
            -bundles[m]["double_support"]["icc_2_1"],
            bundles[m]["single_support"]["median_abs_rel_error_pct"],
            -bundles[m]["single_support"]["icc_2_1"],
        ),
    )
    acceptance = {
        "best_method": best_method,
        "ds_beats_v1": bool(
            bundles[best_method]["double_support"]["median_abs_rel_error_pct"] < bundles["v1_baseline"]["double_support"]["median_abs_rel_error_pct"]
            and bundles[best_method]["double_support"]["icc_2_1"] > bundles["v1_baseline"]["double_support"]["icc_2_1"]
        ),
        "ds_target_met": bool(
            bundles[best_method]["double_support"]["median_abs_rel_error_pct"] <= 20.0
            and bundles[best_method]["double_support"]["icc_2_1"] >= 0.60
        ),
        "ss_regressed": bool(
            bundles[best_method]["single_support"]["median_abs_rel_error_pct"] > bundles["v1_baseline"]["single_support"]["median_abs_rel_error_pct"]
            and bundles[best_method]["single_support"]["icc_2_1"] < bundles["v1_baseline"]["single_support"]["icc_2_1"]
        ),
    }

    merged.to_csv(out_dir / "per_trial_results.csv", index=False)
    sample_df.to_csv(out_dir / "per_sample_results.csv", index=False)
    pd.concat(cycle_preds, axis=0, ignore_index=True).to_csv(out_dir / "per_cycle_results.csv", index=False)
    template_df.to_csv(out_dir / "template_summary.csv", index=False)
    (out_dir / "qa_summary.json").write_text(json.dumps(qa_summary, indent=2), encoding="utf-8")
    (out_dir / "method_config.json").write_text(json.dumps(method_meta, indent=2), encoding="utf-8")

    agreement_rows: List[Dict[str, Any]] = []
    speed_rows: List[pd.DataFrame] = []
    for method in METHODS:
        for metric_name, stats in bundles[method].items():
            agreement_rows.append(
                {
                    "variant": method,
                    "metric": metric_name,
                    "median_abs_rel_error_pct": stats["median_abs_rel_error_pct"],
                    "iqr_abs_rel_error_pct": stats["iqr_abs_rel_error_pct"],
                    "pearson_corr": stats["pearson_corr"],
                    "icc_2_1": stats["icc_2_1"],
                    "support_level": stats["support_level"],
                }
            )
        speed_rows.append(speed_bin_summary(df_test, f"{method}_", METRIC_SPECS_WITH_PHASE).assign(variant=method))
        write_bland_altman_figures(out_dir, df_test, f"{method}_", METRIC_SPECS_WITH_PHASE)
    pd.DataFrame(agreement_rows).to_csv(out_dir / "agreement_summary.csv", index=False)
    pd.concat(speed_rows, ignore_index=True).to_csv(out_dir / "speed_bin_summary.csv", index=False)

    aggregate = {
        "qa_summary": qa_summary,
        "window_mode": args.window_mode,
        "speed_bin_edges_sec": speed_bins,
        "method_meta": method_meta,
        "test_eval": bundles,
        "acceptance": acceptance,
    }
    (out_dir / "aggregate_results.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    _write_summary(out_dir, args, qa_summary, speed_bins, template_df, method_meta, bundles, acceptance)


if __name__ == "__main__":
    main()
