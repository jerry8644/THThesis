#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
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

from src.phase3_eval_utils import (  # noqa: E402
    aggregate_metric_pair,
    assess_time_series_quality,
    bland_altman_stats,
    error_metrics,
    icc_2_1,
    plot_bland_altman,
    safe_corr,
    support_level,
    summarize_qa,
    temporal_metrics_from_events,
)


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


def _load_metadata(gt_dir: Path) -> Dict[str, Dict[str, Any]]:
    summary_csv = gt_dir / "summary.csv"
    if not summary_csv.is_file():
        return {}
    df = pd.read_csv(summary_csv)
    out: Dict[str, Dict[str, Any]] = {}
    for row in df.to_dict(orient="records"):
        subject = str(row.get("subject", "")).strip()
        trial = str(row.get("trial", "")).strip()
        if trial:
            out[trial] = row
        if subject and trial:
            out[f"{subject}_{trial}"] = row
    return out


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


def _metric_specs() -> List[Tuple[str, str]]:
    return [
        ("median_step_duration_sec", "step_duration"),
        ("median_stride_duration_sec", "stride_duration"),
        ("cadence_spm", "cadence"),
    ]


def _apply_metric_bias(df: pd.DataFrame, metric_col: str, split_col: str) -> Tuple[pd.DataFrame, float]:
    out = df.copy()
    calib = out[(out[split_col] == "calibration") & np.isfinite(out[f"hs_{metric_col}_signed_error"])]
    bias = float(np.nanmedian(calib[f"hs_{metric_col}_signed_error"])) if len(calib) else 0.0
    out[f"corrected_{metric_col}"] = out[f"refined_{metric_col}"] - bias
    for ref_prefix in ["hs", "to"]:
        metrics = [
            error_metrics(float(pred), float(ref))
            for pred, ref in zip(out[f"corrected_{metric_col}"], out[f"{ref_prefix}_{metric_col}"], strict=False)
        ]
        for key in ["signed_error", "abs_error", "rel_error_pct", "abs_rel_error_pct"]:
            out[f"{ref_prefix}_{metric_col}_{key}_corrected"] = [m[key] for m in metrics]
    return out, bias


def _evaluate_trial(
    trial_name: str,
    events_csv: Path,
    gt_json: Path,
    raw_csv: Path,
    metadata: Dict[str, Dict[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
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

    ev_df = pd.read_csv(events_csv)
    pred_times = ev_df["event_time_sec"].to_numpy(dtype=float) if "event_time_sec" in ev_df.columns else np.array([], dtype=float)
    with open(gt_json, "r", encoding="utf-8") as f:
        gt = json.load(f)
    hs_times = np.array(gt.get("all_hs_times_sec", []), dtype=float)
    to_times = np.array(gt.get("all_to_times_sec", []), dtype=float)

    refined_vals = temporal_metrics_from_events(pred_times)
    hs_vals = temporal_metrics_from_events(hs_times)
    to_vals = temporal_metrics_from_events(to_times)
    meta = metadata.get(trial_name, {})

    row: Dict[str, Any] = {
        "trial": trial_name,
        "subject": meta.get("subject"),
        "dataset_trial": meta.get("trial"),
        "summary_duration_sec": meta.get("duration_sec"),
        "summary_mean_stride_time_sec": meta.get("mean_stride_time_sec"),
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
        "refined_n_events": refined_vals["n_events"],
        "hs_n_events": hs_vals["n_events"],
        "to_n_events": to_vals["n_events"],
    }
    for metric_col, _metric_name in _metric_specs():
        row[f"refined_{metric_col}"] = refined_vals[metric_col]
        row[f"hs_{metric_col}"] = hs_vals[metric_col]
        row[f"to_{metric_col}"] = to_vals[metric_col]
        for ref_prefix, ref_vals in [("hs", hs_vals), ("to", to_vals)]:
            metrics = error_metrics(refined_vals[metric_col], ref_vals[metric_col])
            for mk, mv in metrics.items():
                row[f"{ref_prefix}_{metric_col}_{mk}"] = mv
    return row


def _aggregate_bundle(df: pd.DataFrame, prefix: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for metric_col, metric_name in _metric_specs():
        err_prefix = f"{prefix}_{metric_col}"
        pred_col = f"refined_{metric_col}" if prefix == "hs" or prefix == "to" else f"corrected_{metric_col}"
        ref_col = f"hs_{metric_col}" if prefix.startswith("hs") else f"to_{metric_col}"
        bundle = aggregate_metric_pair(df, pred_col, ref_col, err_prefix)
        bundle["support_level"] = support_level(bundle["median_abs_rel_error_pct"], bundle["icc_2_1"])
        out[metric_name] = bundle
    return out


def _aggregate_corrected_bundle(df: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for metric_col, metric_name in _metric_specs():
        pred = np.asarray(df[f"corrected_{metric_col}"], dtype=float)
        ref = np.asarray(df[f"hs_{metric_col}"], dtype=float)
        abs_rel = np.asarray(df[f"hs_{metric_col}_abs_rel_error_pct_corrected"], dtype=float)
        signed = np.asarray(df[f"hs_{metric_col}_signed_error_corrected"], dtype=float)
        abs_err = np.asarray(df[f"hs_{metric_col}_abs_error_corrected"], dtype=float)
        bundle = {
            "n_trials": int(np.sum(np.isfinite(abs_rel))),
            "median_abs_rel_error_pct": float(np.nanmedian(abs_rel)),
            "iqr_abs_rel_error_pct": float(np.nanquantile(abs_rel, 0.75) - np.nanquantile(abs_rel, 0.25))
            if np.any(np.isfinite(abs_rel))
            else float("nan"),
            "median_abs_error": float(np.nanmedian(abs_err)),
            "mean_signed_error": float(np.nanmean(signed)),
            "pearson_corr": safe_corr(pred, ref),
            "icc_2_1": float("nan"),
            "ba_bias": float("nan"),
            "ba_loa_lower": float("nan"),
            "ba_loa_upper": float("nan"),
        }
        ba = bland_altman_stats(pred, ref)
        bundle["icc_2_1"] = icc_2_1(pred, ref)
        bundle["ba_bias"] = ba["bias"]
        bundle["ba_loa_lower"] = ba["loa_lower"]
        bundle["ba_loa_upper"] = ba["loa_upper"]
        bundle["support_level"] = support_level(bundle["median_abs_rel_error_pct"], bundle["icc_2_1"])
        out[metric_name] = bundle
    return out


def _overall_verdict(bundle: Dict[str, Any]) -> str:
    levels = [bundle[name]["support_level"] for _metric_col, name in _metric_specs()]
    if all(level == "supported" for level in levels):
        return "supported by current evidence"
    if all(level in {"supported", "partially supported"} for level in levels) and any(
        level == "supported" for level in levels
    ):
        return "partially supported"
    return "not supported"


def _write_icc_summary(out_dir: Path, sections: Dict[str, Dict[str, Any]]) -> None:
    rows: List[Dict[str, Any]] = []
    for section_name, bundle in sections.items():
        for metric_name, stats in bundle.items():
            rows.append(
                {
                    "section": section_name,
                    "metric": metric_name,
                    "icc_2_1": stats["icc_2_1"],
                    "pearson_corr": stats["pearson_corr"],
                    "support_level": stats["support_level"],
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "icc_summary.csv", index=False)


def _write_agreement_summary(out_dir: Path, sections: Dict[str, Dict[str, Any]]) -> None:
    rows: List[Dict[str, Any]] = []
    for section_name, bundle in sections.items():
        for metric_name, stats in bundle.items():
            rows.append(
                {
                    "section": section_name,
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


def _write_bland_altman_figures(out_dir: Path, df_all: pd.DataFrame, df_test: pd.DataFrame) -> None:
    ba_root = out_dir / "bland_altman_figures"
    ba_root.mkdir(parents=True, exist_ok=True)
    for metric_col, metric_name in _metric_specs():
        plot_bland_altman(
            df_all[f"refined_{metric_col}"],
            df_all[f"hs_{metric_col}"],
            ba_root / f"uncorrected_{metric_name}.png",
            title=f"Uncorrected HS Agreement: {metric_name}",
            ylabel="Prediction - reference",
        )
        if len(df_test) >= 2:
            plot_bland_altman(
                df_test[f"corrected_{metric_col}"],
                df_test[f"hs_{metric_col}"],
                ba_root / f"corrected_test_{metric_name}.png",
                title=f"Calibration-corrected HS Agreement: {metric_name}",
                ylabel="Prediction - reference",
            )


def _write_summary(
    out_dir: Path,
    args: argparse.Namespace,
    qa_summary: Dict[str, int],
    bias_estimates: Dict[str, float],
    hs_uncorrected_all: Dict[str, Any],
    hs_corrected_test: Dict[str, Any],
    to_uncorrected_all: Dict[str, Any],
    verdict_uncorrected: str,
    verdict_corrected: str,
) -> None:
    lines: List[str] = []
    lines.extend(
        [
            "# Candidate 1 Refined Value Agreement Evaluation",
            "",
            "- candidate: `derivative_phase_magnitude` (refined student)",
            f"- refined_run: `{args.refined_run}`",
            f"- ground_truth_dir: `{args.ground_truth_dir}`",
            "- primary reference: `all_hs_times_sec`",
            "- sensitivity reference: `all_to_times_sec`",
            "- primary verdict uses derived temporal gait metrics, not event identity.",
            "",
            "## QA",
            "",
            f"- retained tests: `{qa_summary['n_retained_tests']}` / `{qa_summary['n_total_tests']}`",
            f"- excluded missing: `{qa_summary['n_excluded_missing']}`",
            f"- excluded sampling instability: `{qa_summary['n_excluded_sampling_instability']}`",
            f"- excluded abnormal segments: `{qa_summary['n_excluded_abnormal_segments']}`",
            f"- excluded short duration: `{qa_summary['n_excluded_short_duration']}`",
            "",
            "## HS primary agreement (uncorrected, all retained tests)",
            "",
        ]
    )
    for metric_name in ["step_duration", "stride_duration", "cadence"]:
        stats = hs_uncorrected_all[metric_name]
        lines.extend(
            [
                f"### {metric_name}",
                f"- median abs relative error: `{stats['median_abs_rel_error_pct']:.2f}%`",
                f"- mean signed error: `{stats['mean_signed_error']:.4f}`",
                f"- ICC(2,1): `{stats['icc_2_1']:.3f}`",
                f"- Bland-Altman bias: `{stats['ba_bias']:.4f}`",
                f"- support level: `{stats['support_level']}`",
                "",
            ]
        )
    lines.extend(
        [
            f"- overall verdict: `{verdict_uncorrected}`",
            "",
            "## Calibration-only bias correction (HS, locked test only)",
            "",
            f"- calibration_fraction: `{float(args.calibration_fraction):.2f}`",
            f"- bias estimates: `{bias_estimates}`",
            "",
        ]
    )
    for metric_name in ["step_duration", "stride_duration", "cadence"]:
        stats = hs_corrected_test[metric_name]
        lines.extend(
            [
                f"### corrected {metric_name}",
                f"- median abs relative error: `{stats['median_abs_rel_error_pct']:.2f}%`",
                f"- mean signed error: `{stats['mean_signed_error']:.4f}`",
                f"- ICC(2,1): `{stats['icc_2_1']:.3f}`",
                f"- Bland-Altman bias: `{stats['ba_bias']:.4f}`",
                f"- support level: `{stats['support_level']}`",
                "",
            ]
        )
    lines.extend(
        [
            f"- corrected locked-test verdict: `{verdict_corrected}`",
            "",
            "## TO sensitivity (uncorrected, all retained tests)",
            "",
        ]
    )
    for metric_name in ["step_duration", "stride_duration", "cadence"]:
        stats = to_uncorrected_all[metric_name]
        lines.extend(
            [
                f"### {metric_name}",
                f"- median abs relative error: `{stats['median_abs_rel_error_pct']:.2f}%`",
                f"- ICC(2,1): `{stats['icc_2_1']:.3f}`",
                f"- support level: `{stats['support_level']}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Files",
            "",
            f"- `{out_dir / 'per_trial_results.csv'}`",
            f"- `{out_dir / 'qa_summary.json'}`",
            f"- `{out_dir / 'agreement_summary.csv'}`",
            f"- `{out_dir / 'icc_summary.csv'}`",
            f"- `{out_dir / 'bland_altman_figures'}`",
            f"- `{out_dir / 'aggregate_results.json'}`",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate refined Candidate 1 value agreement against public HS/TO ground truth.")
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
    p.add_argument(
        "--output-dir",
        default="",
        help="Default: results/phase3/phase3_candidate1_refined_value_agreement_eval_<tag>",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    refined_run = Path(args.refined_run).expanduser().resolve()
    gt_dir = Path(args.ground_truth_dir).expanduser().resolve()
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / f"phase3_candidate1_refined_value_agreement_eval_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = _load_metadata(gt_dir)
    pairs = _discover_pairs(refined_run, gt_dir)
    rows = [_evaluate_trial(trial_name, events_csv, gt_json, raw_csv, metadata, args) for trial_name, events_csv, gt_json, raw_csv in pairs]
    df = pd.DataFrame(rows).sort_values("trial").reset_index(drop=True)
    if df.empty:
        raise FileNotFoundError(f"No matched refined/ground-truth pairs found for {refined_run}")

    df["split"] = [_stable_split(str(trial), float(args.calibration_fraction)) for trial in df["trial"]]
    retained = df[df["qa_status"] == "pass"].copy()
    if retained.empty:
        raise RuntimeError("All trials failed QA; nothing to evaluate.")

    bias_estimates: Dict[str, float] = {}
    corrected = retained.copy()
    for metric_col, metric_name in _metric_specs():
        corrected, bias = _apply_metric_bias(corrected, metric_col, "split")
        bias_estimates[metric_name] = bias

    merged = df.merge(
        corrected[
            ["trial", "split"]
            + [f"corrected_{metric_col}" for metric_col, _name in _metric_specs()]
            + [
                f"{ref_prefix}_{metric_col}_{metric_key}_corrected"
                for ref_prefix in ["hs", "to"]
                for metric_col, _name in _metric_specs()
                for metric_key in ["signed_error", "abs_error", "rel_error_pct", "abs_rel_error_pct"]
            ]
        ],
        on=["trial", "split"],
        how="left",
    )
    merged.to_csv(out_dir / "per_trial_results.csv", index=False)

    qa_summary = summarize_qa(merged.to_dict(orient="records"))
    (out_dir / "qa_summary.json").write_text(json.dumps(qa_summary, indent=2), encoding="utf-8")

    corrected_test = corrected[corrected["split"] == "test"].copy()
    if corrected_test.empty:
        corrected_test = corrected.copy()

    hs_uncorrected_all = _aggregate_bundle(retained, "hs")
    to_uncorrected_all = _aggregate_bundle(retained, "to")
    hs_corrected_test = _aggregate_corrected_bundle(corrected_test)

    verdict_uncorrected = _overall_verdict(hs_uncorrected_all)
    verdict_corrected = _overall_verdict(hs_corrected_test)

    _write_bland_altman_figures(out_dir, retained, corrected_test)
    sections = {
        "hs_uncorrected_all": hs_uncorrected_all,
        "hs_corrected_test": hs_corrected_test,
        "to_uncorrected_all": to_uncorrected_all,
    }
    _write_agreement_summary(out_dir, sections)
    _write_icc_summary(out_dir, sections)

    aggregate = {
        "candidate": "derivative_phase_magnitude_refined",
        "refined_run": str(refined_run),
        "ground_truth_dir": str(gt_dir),
        "qa_summary": qa_summary,
        "calibration_fraction": float(args.calibration_fraction),
        "bias_estimates": bias_estimates,
        "n_trials_all": int(len(df)),
        "n_trials_retained": int(len(retained)),
        "n_trials_test": int(len(corrected_test)),
        "primary_reference": "all_hs_times_sec",
        "sensitivity_reference": "all_to_times_sec",
        "hs_uncorrected_all": hs_uncorrected_all,
        "hs_corrected_test": hs_corrected_test,
        "to_uncorrected_all": to_uncorrected_all,
        "overall_verdict_uncorrected": verdict_uncorrected,
        "overall_verdict_corrected_test": verdict_corrected,
    }
    (out_dir / "aggregate_results.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    _write_summary(
        out_dir,
        args,
        qa_summary,
        bias_estimates,
        hs_uncorrected_all,
        hs_corrected_test,
        to_uncorrected_all,
        verdict_uncorrected,
        verdict_corrected,
    )


if __name__ == "__main__":
    main()
