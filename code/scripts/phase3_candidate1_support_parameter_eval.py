#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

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
    support_level,
    summarize_qa,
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
        ("double_support_time_sec", "double_support"),
        ("single_support_time_sec", "single_support"),
    ]


def _finite_sorted_times(times: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(times), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.array([], dtype=float)
    return np.sort(arr.astype(float))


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
    # In the source metadata plots, the stored per-foot event pairs behave like
    # [TO, HS], not [HS, TO]. Reconstruct stance as HS[i] -> TO[i+1].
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


def _support_stats_for_windows(
    stride_windows: List[Tuple[float, float]],
    left_stance: List[Tuple[float, float]],
    right_stance: List[Tuple[float, float]],
) -> Dict[str, float]:
    ds_times: List[float] = []
    ss_times: List[float] = []
    durations: List[float] = []
    for start, end in stride_windows:
        dur = float(end - start)
        if dur <= 0:
            continue
        left_dur = _interval_union_duration(left_stance, start, end)
        right_dur = _interval_union_duration(right_stance, start, end)
        ds_dur = _interval_overlap_duration(left_stance, right_stance, start, end)
        ss_dur = max(0.0, left_dur + right_dur - 2.0 * ds_dur)
        ds_times.append(ds_dur)
        ss_times.append(ss_dur)
        durations.append(dur)
    if not durations:
        return {
            "n_stride_windows": 0,
            "mean_stride_time_sec": float("nan"),
            "double_support_time_sec": float("nan"),
            "single_support_time_sec": float("nan"),
            "double_support_fraction": float("nan"),
            "single_support_fraction": float("nan"),
        }
    total_dur = float(np.sum(durations))
    total_ds = float(np.sum(ds_times))
    return {
        "n_stride_windows": int(len(durations)),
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


def _evaluate_trial(
    trial_name: str,
    events_csv: Path,
    gt_json: Path,
    raw_csv: Path,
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
    return row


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


def _metric_bundle(df: pd.DataFrame, pred_col: str, ref_col: str, err_prefix: str) -> Dict[str, Any]:
    bundle = aggregate_metric_pair(df, pred_col, ref_col, err_prefix)
    bundle["support_level"] = support_level(bundle["median_abs_rel_error_pct"], bundle["icc_2_1"])
    return bundle


def _overall_verdict(bundle: Dict[str, Any]) -> str:
    levels = [bundle[name]["support_level"] for _metric_col, name in _metric_specs()]
    if all(level == "supported" for level in levels):
        return "supported by current evidence"
    if all(level in {"supported", "partially supported"} for level in levels) and any(
        level == "supported" for level in levels
    ):
        return "partially supported"
    return "not supported"


def _write_agreement_summary(out_dir: Path, bundle: Dict[str, Dict[str, Any]]) -> None:
    rows: List[Dict[str, Any]] = []
    for metric_name, stats in bundle.items():
        rows.append(
            {
                "section": "test_eval",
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


def _write_icc_summary(out_dir: Path, bundle: Dict[str, Dict[str, Any]]) -> None:
    rows: List[Dict[str, Any]] = []
    for metric_name, stats in bundle.items():
        rows.append(
            {
                "section": "test_eval",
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
    for metric_col, metric_name in _metric_specs():
        plot_bland_altman(
            df_test[f"pred_{metric_col}"],
            df_test[f"gold_{metric_col}"],
            ba_root / f"{metric_name}.png",
            title=f"Candidate 1 support agreement: {metric_name}",
            ylabel="Prediction - reference",
        )


def _write_summary(
    out_dir: Path,
    args: argparse.Namespace,
    qa_summary: Dict[str, int],
    speed_bins: List[float],
    template_df: pd.DataFrame,
    bundle: Dict[str, Dict[str, Any]],
    verdict: str,
    df_test: pd.DataFrame,
) -> None:
    lines: List[str] = []
    lines.extend(
        [
            "# Candidate 1 Support Parameter Evaluation",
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
            "## Candidate 1 Support Template",
            "",
            f"- calibration_fraction: `{float(args.calibration_fraction):.2f}`",
            f"- retained tests after QA: `{qa_summary['n_retained_tests']}` / `{qa_summary['n_total_tests']}`",
            f"- excluded sampling instability: `{qa_summary['n_excluded_sampling_instability']}`",
            f"- excluded abnormal segments: `{qa_summary['n_excluded_abnormal_segments']}`",
            f"- speed bin edges (candidate stride sec): `{[round(x, 4) for x in speed_bins]}`",
            "",
            "| speed_bin | n_trials | mean_ds_fraction | mean_ss_fraction |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in template_df.to_dict(orient="records"):
        lines.append(
            f"| {row['speed_bin']} | {int(row['n_trials'])} | {float(row['mean_ds_fraction']):.4f} | {float(row['mean_ss_fraction']):.4f} |"
        )

    lines.extend(
        [
            "",
            "## Primary Comparison (DS/SS)",
            "",
        ]
    )
    for metric_name in ["double_support", "single_support"]:
        stats = bundle[metric_name]
        lines.extend(
            [
                f"### {metric_name}",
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
    lines.extend(
        [
            "## Error Summary",
            "",
            f"- evaluated test trials: `{len(df_test)}`",
            f"- overall verdict: `{verdict}`",
            "- candidate predictions are formed as `template_fraction * candidate_stride_time_sec`.",
            "- v1 evaluates trial-level mean support times only; no stride-wise matching is attempted.",
            "",
            "## Interpretation",
            "",
            "- This experiment asks whether an unlabeled trunk-native timing basis can recover support-time parameters without explicit HS/TO identity.",
            "- A positive result supports support-parameter sufficiency, not canonical event equivalence.",
            "- Single support here is the total exactly-one-foot stance duration per stride, not side-specific single support.",
            "",
            "## Not Yet Evaluated",
            "",
            "- `stance time`",
            "- `swing time`",
            "",
            "These are deferred to a later experiment because v1 only validates support-time recovery.",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Candidate 1 support-parameter sufficiency against bilateral HS/TO ground truth.")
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
        help="Default: results/phase3/phase3_candidate1_support_parameter_eval_<tag>",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    refined_run = Path(args.refined_run).expanduser().resolve()
    gt_dir = Path(args.ground_truth_dir).expanduser().resolve()
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / f"phase3_candidate1_support_parameter_eval_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = _discover_pairs(refined_run, gt_dir)
    rows = [_evaluate_trial(trial_name, events_csv, gt_json, raw_csv, args) for trial_name, events_csv, gt_json, raw_csv in pairs]
    df = pd.DataFrame(rows).sort_values("trial").reset_index(drop=True)
    if df.empty:
        raise FileNotFoundError(f"No matched refined/ground-truth pairs found for {refined_run}")

    df["split"] = [_stable_split(str(trial), float(args.calibration_fraction)) for trial in df["trial"]]
    retained = df[df["qa_status"] == "pass"].copy()
    if retained.empty:
        raise RuntimeError("All trials failed QA; nothing to evaluate.")

    retained, speed_bins = _build_speed_bins(retained)
    calibration = retained[retained["split"] == "calibration"].copy()
    test_df = retained[retained["split"] == "test"].copy()
    if calibration.empty:
        raise RuntimeError("No calibration trials available to build support templates.")
    missing_bins = sorted(set(["fast_like", "mid_like", "slow_like"]) - set(calibration["speed_bin"].dropna().astype(str)))
    if missing_bins:
        raise RuntimeError(f"Calibration trials do not cover all speed bins: {missing_bins}")
    if test_df.empty:
        raise RuntimeError("No test trials available for support-parameter evaluation.")

    template_df = (
        calibration.groupby("speed_bin", observed=False)["candidate_projected_double_support_fraction"]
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

    pred_rows: List[Dict[str, Any]] = []
    for row in retained.to_dict(orient="records"):
        speed_bin = str(row.get("speed_bin"))
        templ = template_map.get(speed_bin)
        pred_ds = float("nan")
        pred_ss = float("nan")
        if templ and np.isfinite(float(row.get("candidate_stride_time_sec", np.nan))):
            pred_ds = float(templ["mean_ds_fraction"] * float(row["candidate_stride_time_sec"]))
            pred_ss = float(templ["mean_ss_fraction"] * float(row["candidate_stride_time_sec"]))
        out_row = dict(row)
        out_row["template_ds_fraction"] = float(templ["mean_ds_fraction"]) if templ else float("nan")
        out_row["template_ss_fraction"] = float(templ["mean_ss_fraction"]) if templ else float("nan")
        out_row["pred_double_support_time_sec"] = pred_ds
        out_row["pred_single_support_time_sec"] = pred_ss
        out_row["pred_ds_plus_ss_sec"] = pred_ds + pred_ss if np.isfinite(pred_ds) and np.isfinite(pred_ss) else float("nan")
        for metric_col, _metric_name in _metric_specs():
            pred_col = f"pred_{metric_col}"
            gold_col = f"gold_{metric_col}"
            metrics = error_metrics(out_row[pred_col], out_row[gold_col])
            for mk, mv in metrics.items():
                out_row[f"{metric_col}_{mk}"] = mv
        pred_rows.append(out_row)
    pred_df = pd.DataFrame(pred_rows).sort_values("trial").reset_index(drop=True)
    extra_cols = [
        c
        for c in pred_df.columns
        if c not in df.columns or c in {"speed_bin"}
    ]
    merged = df.merge(pred_df[["trial"] + extra_cols], on="trial", how="left").sort_values("trial").reset_index(drop=True)
    merged.to_csv(out_dir / "per_trial_results.csv", index=False)

    qa_summary = summarize_qa(merged.to_dict(orient="records"))
    (out_dir / "qa_summary.json").write_text(json.dumps(qa_summary, indent=2), encoding="utf-8")

    df_test = merged[(merged["split"] == "test") & (merged["qa_status"] == "pass")].copy()
    bundle: Dict[str, Dict[str, Any]] = {}
    for metric_col, metric_name in _metric_specs():
        bundle[metric_name] = _metric_bundle(
            df_test,
            pred_col=f"pred_{metric_col}",
            ref_col=f"gold_{metric_col}",
            err_prefix=metric_col,
        )
    verdict = _overall_verdict(bundle)

    _write_agreement_summary(out_dir, bundle)
    _write_icc_summary(out_dir, bundle)
    _write_bland_altman_figures(out_dir, df_test)
    _write_summary(out_dir, args, qa_summary, speed_bins, template_df, bundle, verdict, df_test)

    aggregate = {
        "candidate": "derivative_phase_magnitude_refined",
        "refined_run": str(refined_run),
        "ground_truth_dir": str(gt_dir),
        "qa_summary": qa_summary,
        "calibration_fraction": float(args.calibration_fraction),
        "n_trials_all": int(len(df)),
        "n_trials_retained": int(len(retained)),
        "n_trials_calibration": int(len(calibration)),
        "n_trials_test": int(len(df_test)),
        "speed_bin_edges_sec": [float(x) for x in speed_bins],
        "template_summary": template_df.to_dict(orient="records"),
        "test_eval": bundle,
        "overall_verdict": verdict,
    }
    (out_dir / "aggregate_results.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
