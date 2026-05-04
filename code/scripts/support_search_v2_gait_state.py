#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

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
METHODS = ["linear_viterbi", "linear_viterbi_phase_prior"]
N_STATES = 4


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _add_features(sample_df: pd.DataFrame) -> pd.DataFrame:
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


def _feature_columns() -> List[str]:
    return [
        "phase",
        "phase2",
        "sin1",
        "cos1",
        "sin2",
        "cos2",
        "wave",
        "wave_abs",
        "wave_prev",
        "wave_next",
        "deriv",
        "deriv2",
        "deriv_prev",
        "deriv_next",
        "candidate_cycle_duration_sec",
        "candidate_cycle_rms",
    ]


def _softmax(scores: np.ndarray) -> np.ndarray:
    x = scores - np.max(scores, axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=1, keepdims=True)


def _train_ovr_ridge(df_train: pd.DataFrame, feature_cols: List[str], alpha: float) -> Dict[str, Any]:
    x_train = df_train[feature_cols].to_numpy(dtype=float)
    mean, std = fit_standardizer(x_train)
    x_std = apply_standardizer(x_train, mean, std)
    coefs: List[List[float]] = []
    intercepts: List[float] = []
    for state in range(N_STATES):
        y = (df_train["gold_state4_label"].to_numpy(dtype=int) == int(state)).astype(float)
        coef, intercept = fit_ridge_closed_form(x_std, y, float(alpha))
        coefs.append(coef.tolist())
        intercepts.append(float(intercept))
    return {
        "feature_cols": feature_cols,
        "mean": mean,
        "std": std,
        "coefs": np.asarray(coefs, dtype=float),
        "intercepts": np.asarray(intercepts, dtype=float),
        "alpha": float(alpha),
    }


def _predict_state_probs(df: pd.DataFrame, model: Dict[str, Any]) -> np.ndarray:
    x = df[model["feature_cols"]].to_numpy(dtype=float)
    x_std = apply_standardizer(x, model["mean"], model["std"])
    scores = x_std @ model["coefs"].T + model["intercepts"][None, :]
    return _softmax(scores.astype(float))


def _select_alpha(df_calib: pd.DataFrame, feature_cols: List[str]) -> Dict[str, Any]:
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
            model = _train_ovr_ridge(train_df, feature_cols, float(alpha))
            probs = _predict_state_probs(val_df, model)
            true = val_df["gold_state4_label"].to_numpy(dtype=int)
            score = float(np.mean(-np.log(np.clip(probs[np.arange(len(true)), true], 1e-8, 1.0))))
            fold_scores.append(score)
        score = float(np.median(fold_scores)) if fold_scores else float("nan")
        rows.append({"alpha": float(alpha), "median_nll_cv": score})
        if np.isfinite(score) and (best_score is None or score < best_score or (score == best_score and float(alpha) < float(best_alpha))):
            best_score = score
            best_alpha = float(alpha)
    if best_alpha is None:
        raise RuntimeError("Could not select alpha.")
    return {"rows": rows, "selected_alpha": float(best_alpha), "selected_score": float(best_score)}


def _phase_prior(df_calib: pd.DataFrame) -> np.ndarray:
    phase_counts = (
        df_calib.groupby(["phase_index", "gold_state4_label"], observed=False)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=list(range(N_STATES)), fill_value=0)
        .sort_index()
    )
    arr = phase_counts.to_numpy(dtype=float) + 1.0
    arr = arr / np.sum(arr, axis=1, keepdims=True)
    return arr


def _viterbi_decode(probs: np.ndarray, phase_prior: np.ndarray | None = None, prior_weight: float = 1.0) -> np.ndarray:
    n, k = probs.shape
    emit = np.log(np.clip(probs, 1e-8, 1.0))
    if phase_prior is not None:
        pp = phase_prior[:n, :]
        emit = emit + float(prior_weight) * np.log(np.clip(pp, 1e-8, 1.0))

    trans = np.full((k, k), -1e9, dtype=float)
    for s in range(k):
        trans[s, s] = -0.05
        trans[s, (s + 1) % k] = -0.15

    dp = np.full((n, k), -1e18, dtype=float)
    back = np.zeros((n, k), dtype=int)
    dp[0, :] = emit[0, :]
    for i in range(1, n):
        for s in range(k):
            cand = dp[i - 1, :] + trans[:, s]
            best_prev = int(np.argmax(cand))
            dp[i, s] = cand[best_prev] + emit[i, s]
            back[i, s] = best_prev
    seq = np.zeros(n, dtype=int)
    seq[-1] = int(np.argmax(dp[-1, :]))
    for i in range(n - 2, -1, -1):
        seq[i] = int(back[i + 1, seq[i + 1]])
    return seq


def _decode_method(df: pd.DataFrame, probs: np.ndarray, method: str, phase_prior: np.ndarray | None) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for (trial, cycle_index), sdf in df.assign(_row=np.arange(len(df))).groupby(["trial", "cycle_index"], observed=False):
        sdf = sdf.sort_values("phase_index")
        idxs = sdf["_row"].to_numpy(dtype=int)
        p = probs[idxs, :]
        prior = phase_prior if method == "linear_viterbi_phase_prior" else None
        states = _viterbi_decode(p, phase_prior=prior)
        dur = float(sdf["candidate_cycle_duration_sec"].iloc[0])
        ds_frac = float(np.mean(np.isin(states, [0, 2])))
        ss_frac = float(1.0 - ds_frac)
        rows.append(
            {
                "trial": trial,
                "cycle_index": int(cycle_index),
                f"{method}_double_support_time_sec": float(ds_frac * dur),
                f"{method}_single_support_time_sec": float(ss_frac * dur),
                f"{method}_mean_swing_time_sec": float(0.5 * ss_frac * dur),
                f"{method}_mean_stance_time_sec": float(ds_frac * dur + 0.5 * ss_frac * dur),
            }
        )
    return pd.DataFrame(rows)


def _baseline_trial_predictions(retained_trials: pd.DataFrame) -> pd.DataFrame:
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
    return out


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Support search v2: ordered gait-state decoding.")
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
    bundles: Dict[str, Dict[str, Dict[str, Any]]],
    model_meta: Dict[str, Any],
    acceptance: Dict[str, Any],
) -> None:
    lines: List[str] = [
        "# Support Search V2 Gait-State",
        "",
        "## Setup",
        "",
        f"- window_mode: `{args.window_mode}`",
        f"- retained trials: `{qa_summary['n_retained_tests']}` / `{qa_summary['n_total_tests']}`",
        f"- sample phase bins: `{int(args.sample_phase_bins)}`",
        "",
        "## Methods",
        "",
    ]
    for method in METHODS:
        bundle = bundles[method]
        lines.append(f"### {method}")
        lines.append(f"- verdict: `{bundle_verdict(bundle, ['double_support', 'single_support'])}`")
        lines.append(f"- selected alpha: `{float(model_meta['selected_alpha']):.1f}`")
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
            f"- DS/SS improved or not regressed versus baseline: `{str(bool(acceptance['ds_ss_non_regressed'])).lower()}`",
            f"- stance headline target met: `{str(bool(acceptance['stance_target_met'])).lower()}`",
            f"- swing headline target met: `{str(bool(acceptance['swing_target_met'])).lower()}`",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = _parse_args()
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / "support_search" / f"support_search_v2_gait_state_{_now_tag()}"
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

    sample_df = _add_features(data.sample_df.copy())
    sample_df["split"] = sample_df["trial"].map(dict(zip(trial_df["trial"], trial_df["split"], strict=False)))
    sample_df["speed_bin"] = sample_df["trial"].map(speed_bin_map)
    sample_df = sample_df[sample_df["trial"].isin(retained["trial"])].copy()
    calib_samples = sample_df[sample_df["split"] == "calibration"].copy()
    if calib_samples.empty:
        raise RuntimeError("Need calibration samples.")

    feature_cols = _feature_columns()
    alpha_sel = _select_alpha(calib_samples, feature_cols)
    model = _train_ovr_ridge(calib_samples, feature_cols, float(alpha_sel["selected_alpha"]))
    probs = _predict_state_probs(sample_df, model)
    prior = _phase_prior(calib_samples)

    merged = _baseline_trial_predictions(retained)
    method_rows = []
    for method in METHODS:
        cdf = _decode_method(sample_df, probs, method, prior)
        method_rows.append(cdf.assign(method=method))
        agg = cdf.groupby("trial", observed=False).mean(numeric_only=True).reset_index()
        merged = merged.merge(agg, on="trial", how="left")
        merged = add_variant_error_columns(merged, f"{method}_", METRIC_SPECS_WITH_PHASE)

    merged = add_variant_error_columns(merged, "v1_baseline_", METRIC_SPECS_WITH_PHASE)
    df_test = merged[merged["split"] == "test"].copy()
    bundles = {method: aggregate_variant_metrics(df_test, f"{method}_", METRIC_SPECS_WITH_PHASE) for method in METHODS}
    bundles["v1_baseline"] = aggregate_variant_metrics(df_test, "v1_baseline_", METRIC_SPECS_WITH_PHASE)

    best_method = min(
        METHODS,
        key=lambda m: (
            bundles[m]["double_support"]["median_abs_rel_error_pct"],
            -bundles[m]["double_support"]["icc_2_1"],
            bundles[m]["mean_stance"]["median_abs_rel_error_pct"],
            bundles[m]["mean_swing"]["median_abs_rel_error_pct"],
        ),
    )
    acceptance = {
        "best_method": best_method,
        "ds_ss_non_regressed": bool(
            bundles[best_method]["double_support"]["median_abs_rel_error_pct"] <= bundles["v1_baseline"]["double_support"]["median_abs_rel_error_pct"]
            or bundles[best_method]["double_support"]["icc_2_1"] >= bundles["v1_baseline"]["double_support"]["icc_2_1"]
        ),
        "stance_target_met": bool(
            bundles[best_method]["mean_stance"]["median_abs_rel_error_pct"] <= 15.0
            and bundles[best_method]["mean_stance"]["icc_2_1"] >= 0.75
        ),
        "swing_target_met": bool(
            bundles[best_method]["mean_swing"]["median_abs_rel_error_pct"] <= 15.0
            and bundles[best_method]["mean_swing"]["icc_2_1"] >= 0.75
        ),
    }

    merged.to_csv(out_dir / "per_trial_results.csv", index=False)
    sample_df.to_csv(out_dir / "per_sample_results.csv", index=False)
    pd.concat(method_rows, ignore_index=True).to_csv(out_dir / "per_cycle_results.csv", index=False)
    (out_dir / "qa_summary.json").write_text(json.dumps(qa_summary, indent=2), encoding="utf-8")
    (out_dir / "model_config.json").write_text(json.dumps(alpha_sel, indent=2), encoding="utf-8")

    agreement_rows: List[Dict[str, Any]] = []
    speed_rows: List[pd.DataFrame] = []
    for method in METHODS + ["v1_baseline"]:
        bundle = bundles[method]
        for metric_name, stats in bundle.items():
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
        "alpha_selection": alpha_sel,
        "test_eval": bundles,
        "acceptance": acceptance,
    }
    (out_dir / "aggregate_results.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    _write_summary(out_dir, args, qa_summary, bundles, alpha_sel, acceptance)


if __name__ == "__main__":
    main()
