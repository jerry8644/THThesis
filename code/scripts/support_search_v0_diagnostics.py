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
    SearchBuildResult,
    add_variant_error_columns,
    aggregate_variant_metrics,
    apply_standardizer,
    build_speed_bins,
    build_support_dataset,
    bundle_verdict,
    fit_ridge_closed_form,
    fit_standardizer,
    predict_ridge,
    speed_bin_summary,
    stable_split,
    summarize_qa,
    write_bland_altman_figures,
)


ALPHA_GRID = [0.1, 1.0, 10.0, 100.0, 1000.0]


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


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
        for heldout in trials:
            train_df = df_calib[df_calib["trial"] != heldout].copy()
            val_df = df_calib[df_calib["trial"] == heldout].copy()
            if train_df.empty or val_df.empty:
                continue
            x_train = train_df[feature_cols].to_numpy(dtype=float)
            y_train = train_df["gold_cycle_ds_fraction"].to_numpy(dtype=float)
            x_val = val_df[feature_cols].to_numpy(dtype=float)
            y_val = val_df["gold_cycle_ds_fraction"].to_numpy(dtype=float)
            mean, std = fit_standardizer(x_train)
            coef, intercept = fit_ridge_closed_form(apply_standardizer(x_train, mean, std), y_train, float(alpha))
            pred = np.clip(predict_ridge(apply_standardizer(x_val, mean, std), coef, intercept), 0.0, 1.0)
            fold_errors.append(float(np.median(np.abs(pred - y_val))))
        score = float(np.median(fold_errors)) if fold_errors else float("nan")
        rows.append({"alpha": float(alpha), "median_abs_error_cv": score})
        if np.isfinite(score) and (best_score is None or score < best_score or (score == best_score and float(alpha) < float(best_alpha))):
            best_score = score
            best_alpha = float(alpha)
    if best_alpha is None:
        raise RuntimeError("Failed to select ridge alpha.")
    return {
        "rows": rows,
        "selected_alpha": float(best_alpha),
        "selected_score": float(best_score),
    }


def _build_trial_predictions(data: SearchBuildResult, calibration_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any], List[float]]:
    trial_df = data.trial_df.copy()
    trial_df["split"] = [stable_split(str(trial), float(calibration_fraction)) for trial in trial_df["trial"]]
    retained = trial_df[trial_df["qa_status"] == "pass"].copy()
    retained, speed_bins = build_speed_bins(retained)
    speed_bin_map = dict(zip(retained["trial"], retained["speed_bin"], strict=False))

    cycle_df = data.cycle_df.copy()
    cycle_df["split"] = cycle_df["trial"].map(dict(zip(trial_df["trial"], trial_df["split"], strict=False)))
    cycle_df["speed_bin"] = cycle_df["trial"].map(speed_bin_map)
    cycle_df = cycle_df[cycle_df["trial"].isin(retained["trial"])].copy()

    calibration_trials = retained[retained["split"] == "calibration"].copy()
    test_trials = retained[retained["split"] == "test"].copy()
    if calibration_trials.empty or test_trials.empty:
        raise RuntimeError("Need non-empty calibration and test sets.")

    template_df = (
        calibration_trials.groupby("speed_bin", observed=False)["candidate_projected_double_support_fraction"]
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

    cycle_feature_cols = _feature_columns(cycle_df)
    calib_cycles = cycle_df[cycle_df["split"] == "calibration"].copy()
    model_sel = _select_alpha(calib_cycles, cycle_feature_cols)
    x_calib = calib_cycles[cycle_feature_cols].to_numpy(dtype=float)
    y_calib = calib_cycles["gold_cycle_ds_fraction"].to_numpy(dtype=float)
    mean, std = fit_standardizer(x_calib)
    coef, intercept = fit_ridge_closed_form(apply_standardizer(x_calib, mean, std), y_calib, float(model_sel["selected_alpha"]))

    x_all = cycle_df[cycle_feature_cols].to_numpy(dtype=float)
    cycle_df["corrected_v2_cycle_ds_fraction"] = np.clip(
        predict_ridge(apply_standardizer(x_all, mean, std), coef, intercept),
        0.0,
        1.0,
    )
    cycle_df["corrected_v2_cycle_ss_fraction"] = 1.0 - cycle_df["corrected_v2_cycle_ds_fraction"]
    cycle_df["corrected_v2_cycle_ds_time_sec"] = cycle_df["corrected_v2_cycle_ds_fraction"] * cycle_df["candidate_cycle_duration_sec"]
    cycle_df["corrected_v2_cycle_ss_time_sec"] = cycle_df["corrected_v2_cycle_ss_fraction"] * cycle_df["candidate_cycle_duration_sec"]

    cycle_agg = (
        cycle_df.groupby("trial", observed=False)
        .agg(
            corrected_v2_double_support_time_sec=("corrected_v2_cycle_ds_time_sec", "mean"),
            corrected_v2_single_support_time_sec=("corrected_v2_cycle_ss_time_sec", "mean"),
        )
        .reset_index()
    )

    retained = retained.merge(cycle_agg, on="trial", how="left").sort_values("trial").reset_index(drop=True)
    retained["v1_baseline_double_support_time_sec"] = retained["speed_bin"].map({k: v["mean_ds_fraction"] for k, v in template_map.items()}).astype(float) * retained["candidate_stride_time_sec"].astype(float)
    retained["v1_baseline_single_support_time_sec"] = retained["speed_bin"].map({k: v["mean_ss_fraction"] for k, v in template_map.items()}).astype(float) * retained["candidate_stride_time_sec"].astype(float)
    retained["candidate_window_oracle_double_support_time_sec"] = retained["candidate_projected_double_support_time_sec"]
    retained["candidate_window_oracle_single_support_time_sec"] = retained["candidate_projected_single_support_time_sec"]
    retained["gold_window_upper_double_support_time_sec"] = retained["gold_double_support_time_sec"]
    retained["gold_window_upper_single_support_time_sec"] = retained["gold_single_support_time_sec"]

    for prefix in ["v1_baseline_", "corrected_v2_", "candidate_window_oracle_", "gold_window_upper_"]:
        retained = retained.rename(columns={
            f"{prefix}double_support_time_sec": f"{prefix}double_support_time_sec",
            f"{prefix}single_support_time_sec": f"{prefix}single_support_time_sec",
        })
        retained = retained.assign(**{
            f"{prefix}mean_swing_time_sec": 0.5 * retained[f"{prefix}single_support_time_sec"].astype(float),
            f"{prefix}mean_stance_time_sec": retained[f"{prefix}double_support_time_sec"].astype(float) + 0.5 * retained[f"{prefix}single_support_time_sec"].astype(float),
        })
        retained = add_variant_error_columns(retained, prefix, METRIC_SPECS_WITH_PHASE)

    return retained, cycle_df, template_df, model_sel, speed_bins


def _write_summary(
    out_dir: Path,
    qa_summary: Dict[str, Any],
    speed_bins: List[float],
    template_df: pd.DataFrame,
    bundles: Dict[str, Dict[str, Dict[str, Any]]],
    model_sel: Dict[str, Any],
    comparison_df: pd.DataFrame,
) -> None:
    lines: List[str] = [
        "# Support Search V0 Diagnostics",
        "",
        "## Trial Retention",
        "",
        f"- retained trials: `{qa_summary['n_retained_tests']}` / `{qa_summary['n_total_tests']}`",
        f"- excluded sampling instability: `{qa_summary['n_excluded_sampling_instability']}`",
        f"- excluded abnormal segments: `{qa_summary['n_excluded_abnormal_segments']}`",
        f"- speed bin edges: `{[round(x, 4) for x in speed_bins]}`",
        "",
        "## V1 Template Reproduction",
        "",
        "| speed_bin | n_trials | mean_ds_fraction | mean_ss_fraction |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in template_df.to_dict(orient="records"):
        lines.append(
            f"| {row['speed_bin']} | {int(row['n_trials'])} | {float(row['mean_ds_fraction']):.4f} | {float(row['mean_ss_fraction']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Corrected V2 Ridge",
            "",
            f"- selected alpha: `{float(model_sel['selected_alpha']):.1f}`",
            f"- calibration CV median abs error: `{float(model_sel['selected_score']):.4f}`",
            "",
            "## Comparison",
            "",
        ]
    )
    for variant, bundle in bundles.items():
        lines.append(f"### {variant}")
        lines.append(f"- verdict: `{bundle_verdict(bundle, ['double_support', 'single_support'])}`")
        lines.append(
            f"- DS median abs relative error / ICC: `{bundle['double_support']['median_abs_rel_error_pct']:.2f}% / {bundle['double_support']['icc_2_1']:.3f}`"
        )
        lines.append(
            f"- SS median abs relative error / ICC: `{bundle['single_support']['median_abs_rel_error_pct']:.2f}% / {bundle['single_support']['icc_2_1']:.3f}`"
        )
        lines.append("")
    lines.extend(
        [
            "## Limitation Separation",
            "",
            "| comparison | DS_median_abs_rel_error_pct | DS_icc | interpretation |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for row in comparison_df.to_dict(orient="records"):
        lines.append(
            f"| {row['comparison']} | {float(row['ds_median_abs_rel_error_pct']):.2f} | {float(row['ds_icc']):.3f} | {row['interpretation']} |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Support search v0 diagnostics for Candidate 1.")
    p.add_argument("--refined-run", default=str(REPO_ROOT / "results/phase3/phase3_candidate1_refined_public_apply_20260408_global_mainline"))
    p.add_argument("--ground-truth-dir", default=str(REPO_ROOT / "data/public_datasets/clinical_gait/converted"))
    p.add_argument("--calibration-fraction", type=float, default=0.20)
    p.add_argument("--band-low", type=float, default=0.6)
    p.add_argument("--band-high", type=float, default=3.0)
    p.add_argument("--cycle-phase-bins", type=int, default=24)
    p.add_argument("--qa-min-duration-sec", type=float, default=10.0)
    p.add_argument("--qa-max-missing-ratio", type=float, default=0.02)
    p.add_argument("--qa-max-gap-sec", type=float, default=0.50)
    p.add_argument("--qa-resample-sampling-cv", type=float, default=0.05)
    p.add_argument("--qa-max-sampling-cv", type=float, default=0.10)
    p.add_argument("--qa-max-abnormal-ratio", type=float, default=0.02)
    p.add_argument("--output-dir", default="")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / "support_search" / f"support_search_v0_diagnostics_{_now_tag()}"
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
        sample_phase_bins=0,
        window_mode="sliding",
    )
    retained, cycle_df, template_df, model_sel, speed_bins = _build_trial_predictions(data, float(args.calibration_fraction))
    qa_summary = summarize_qa(data.trial_df.to_dict(orient="records"))
    (out_dir / "qa_summary.json").write_text(json.dumps(qa_summary, indent=2), encoding="utf-8")

    df_test = retained[retained["split"] == "test"].copy()
    bundles = {
        "v1_baseline": aggregate_variant_metrics(df_test, "v1_baseline_", METRIC_SPECS_WITH_PHASE),
        "corrected_v2": aggregate_variant_metrics(df_test, "corrected_v2_", METRIC_SPECS_WITH_PHASE),
        "candidate_window_oracle": aggregate_variant_metrics(df_test, "candidate_window_oracle_", METRIC_SPECS_WITH_PHASE),
        "gold_window_upper": aggregate_variant_metrics(df_test, "gold_window_upper_", METRIC_SPECS_WITH_PHASE),
    }

    comparison_df = pd.DataFrame(
        [
            {
                "comparison": "v1_baseline",
                "ds_median_abs_rel_error_pct": bundles["v1_baseline"]["double_support"]["median_abs_rel_error_pct"],
                "ds_icc": bundles["v1_baseline"]["double_support"]["icc_2_1"],
                "interpretation": "current mapping baseline",
            },
            {
                "comparison": "corrected_v2",
                "ds_median_abs_rel_error_pct": bundles["corrected_v2"]["double_support"]["median_abs_rel_error_pct"],
                "ds_icc": bundles["corrected_v2"]["double_support"]["icc_2_1"],
                "interpretation": "same candidate windows, richer cycle-feature mapping",
            },
            {
                "comparison": "candidate_window_oracle",
                "ds_median_abs_rel_error_pct": bundles["candidate_window_oracle"]["double_support"]["median_abs_rel_error_pct"],
                "ds_icc": bundles["candidate_window_oracle"]["double_support"]["icc_2_1"],
                "interpretation": "window-definition ceiling using candidate windows",
            },
            {
                "comparison": "gold_window_upper",
                "ds_median_abs_rel_error_pct": bundles["gold_window_upper"]["double_support"]["median_abs_rel_error_pct"],
                "ds_icc": bundles["gold_window_upper"]["double_support"]["icc_2_1"],
                "interpretation": "perfect upper reference",
            },
        ]
    )

    retained.to_csv(out_dir / "per_trial_results.csv", index=False)
    cycle_df.to_csv(out_dir / "per_cycle_results.csv", index=False)
    template_df.to_csv(out_dir / "template_summary.csv", index=False)
    comparison_df.to_csv(out_dir / "comparison_table.csv", index=False)

    agreement_rows: List[Dict[str, Any]] = []
    for variant, bundle in bundles.items():
        for metric_name, stats in bundle.items():
            agreement_rows.append(
                {
                    "variant": variant,
                    "metric": metric_name,
                    "median_abs_rel_error_pct": stats["median_abs_rel_error_pct"],
                    "iqr_abs_rel_error_pct": stats["iqr_abs_rel_error_pct"],
                    "pearson_corr": stats["pearson_corr"],
                    "icc_2_1": stats["icc_2_1"],
                    "support_level": stats["support_level"],
                }
            )
    pd.DataFrame(agreement_rows).to_csv(out_dir / "agreement_summary.csv", index=False)

    speed_rows: List[pd.DataFrame] = []
    for variant in ["v1_baseline_", "corrected_v2_", "candidate_window_oracle_", "gold_window_upper_"]:
        sdf = speed_bin_summary(df_test, variant, METRIC_SPECS_WITH_PHASE)
        sdf["variant"] = variant.rstrip("_")
        speed_rows.append(sdf)
        write_bland_altman_figures(out_dir, df_test, variant, METRIC_SPECS_WITH_PHASE)
    pd.concat(speed_rows, ignore_index=True).to_csv(out_dir / "speed_bin_summary.csv", index=False)

    aggregate = {
        "qa_summary": qa_summary,
        "selected_alpha": model_sel["selected_alpha"],
        "selected_score": model_sel["selected_score"],
        "speed_bin_edges_sec": speed_bins,
        "test_eval": bundles,
    }
    (out_dir / "aggregate_results.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    _write_summary(out_dir, qa_summary, speed_bins, template_df, bundles, model_sel, comparison_df)


if __name__ == "__main__":
    main()
