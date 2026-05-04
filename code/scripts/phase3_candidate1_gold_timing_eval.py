#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

from src.phase3_event_proxies import proxy_derivative_phase_events  # noqa: E402
from src.phase3_eval_utils import assess_time_series_quality, summarize_qa  # noqa: E402


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _precision_recall_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else float("nan")
    recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else float("nan")
    if precision + recall > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = float("nan")
    return precision, recall, f1


def _greedy_match(cost: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    p, g = cost.shape
    used_p = np.zeros(p, dtype=bool)
    used_g = np.zeros(g, dtype=bool)
    rows: List[int] = []
    cols: List[int] = []
    flat = np.argsort(cost.ravel())
    for idx in flat:
        ri, ci = divmod(int(idx), g)
        if used_p[ri] or used_g[ci]:
            continue
        rows.append(ri)
        cols.append(ci)
        used_p[ri] = True
        used_g[ci] = True
        if len(rows) >= min(p, g):
            break
    return np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)


def _match_events_signed(
    pred_times: np.ndarray,
    gt_times: np.ndarray,
    max_match_sec: float,
) -> Tuple[np.ndarray, int, int]:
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
        row_idx, col_idx = _greedy_match(cost)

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
            "mae_sec": float("nan"),
            "median_ae_sec": float("nan"),
            "p95_abs_sec": float("nan"),
            "mean_signed_sec": float("nan"),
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
        "mae_sec": float(np.mean(abs_err)),
        "median_ae_sec": float(np.median(abs_err)),
        "p95_abs_sec": float(np.quantile(abs_err, 0.95)),
        "mean_signed_sec": float(np.mean(signed_errors)),
        "median_signed_sec": float(np.median(signed_errors)),
    }


def _load_trial_signal(raw_csv: Path) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(raw_csv)
    t = df["Time (s)"].to_numpy(dtype=float)
    t = t - float(t[0])
    if "Absolute acceleration (m/s^2)" in df.columns:
        mag = df["Absolute acceleration (m/s^2)"].to_numpy(dtype=float)
    else:
        ax = df["Linear Acceleration x (m/s^2)"].to_numpy(dtype=float)
        ay = df["Linear Acceleration y (m/s^2)"].to_numpy(dtype=float)
        az = df["Linear Acceleration z (m/s^2)"].to_numpy(dtype=float)
        mag = np.sqrt(ax**2 + ay**2 + az**2)
    return t, mag


def _fs_from_t(t: np.ndarray) -> float:
    if len(t) < 2:
        return float("nan")
    dt = float(np.median(np.diff(t)))
    return float(1.0 / dt) if dt > 0 else float("nan")


def _discover_trials(gt_dir: Path) -> List[Tuple[str, Path, Path, Optional[Path]]]:
    trials: List[Tuple[str, Path, Path, Optional[Path]]] = []
    for trial_dir in sorted(gt_dir.iterdir()):
        if not trial_dir.is_dir():
            continue
        raw_csv = trial_dir / "Data 1" / "Raw Data.csv"
        gt_json = trial_dir / "ground_truth.json"
        if raw_csv.is_file() and gt_json.is_file():
            trials.append((trial_dir.name, raw_csv, gt_json, None))
    return trials


def _trial_name_from_per_dataset_dir(per_ds_name: str) -> str:
    parts = per_ds_name.split("__")
    while parts and parts[-1].startswith("Data "):
        parts = parts[:-1]
    return "__".join(parts) if parts else per_ds_name


def _discover_refined_trials(refined_run: Path, gt_dir: Path) -> List[Tuple[str, Path, Path, Optional[Path]]]:
    per_ds = refined_run / "per_dataset"
    if not per_ds.is_dir():
        raise FileNotFoundError(f"No per_dataset/ directory found in {refined_run}")
    trials: List[Tuple[str, Path, Path, Optional[Path]]] = []
    for ds_dir in sorted(per_ds.iterdir()):
        if not ds_dir.is_dir():
            continue
        events_csv = ds_dir / "events.csv"
        if not events_csv.is_file():
            continue
        trial_name = _trial_name_from_per_dataset_dir(ds_dir.name)
        raw_csv = gt_dir / trial_name / "Data 1" / "Raw Data.csv"
        gt_json = gt_dir / trial_name / "ground_truth.json"
        if raw_csv.is_file() and gt_json.is_file():
            trials.append((trial_name, raw_csv, gt_json, events_csv))
    return trials


def _nearest_assignment(
    pred_times: np.ndarray,
    hs_times: np.ndarray,
    to_times: np.ndarray,
    max_match_sec: float,
) -> Dict[str, float]:
    if len(pred_times) == 0:
        return {
            "within_rate": float("nan"),
            "hs_share_within": float("nan"),
            "to_share_within": float("nan"),
            "hs_median_signed_sec": float("nan"),
            "to_median_signed_sec": float("nan"),
        }
    hs = np.sort(np.asarray(hs_times, dtype=float))
    to = np.sort(np.asarray(to_times, dtype=float))
    pred = np.sort(np.asarray(pred_times, dtype=float))
    assign_labels: List[str] = []
    assign_deltas: List[float] = []
    for x in pred:
        hs_delta = float("nan")
        to_delta = float("nan")
        if len(hs):
            hi = int(np.argmin(np.abs(hs - x)))
            hs_delta = float(x - hs[hi])
        if len(to):
            ti = int(np.argmin(np.abs(to - x)))
            to_delta = float(x - to[ti])
        if np.isfinite(hs_delta) and np.isfinite(to_delta):
            if abs(hs_delta) <= abs(to_delta):
                assign_labels.append("HS")
                assign_deltas.append(hs_delta)
            else:
                assign_labels.append("TO")
                assign_deltas.append(to_delta)
        elif np.isfinite(hs_delta):
            assign_labels.append("HS")
            assign_deltas.append(hs_delta)
        elif np.isfinite(to_delta):
            assign_labels.append("TO")
            assign_deltas.append(to_delta)
        else:
            assign_labels.append("NA")
            assign_deltas.append(float("nan"))
    labels = np.asarray(assign_labels, dtype=object)
    deltas = np.asarray(assign_deltas, dtype=float)
    within = np.isfinite(deltas) & (np.abs(deltas) <= float(max_match_sec))
    hs_within = deltas[within & (labels == "HS")]
    to_within = deltas[within & (labels == "TO")]
    return {
        "within_rate": float(np.mean(within)) if within.size else float("nan"),
        "hs_share_within": float(np.mean(labels[within] == "HS")) if np.any(within) else float("nan"),
        "to_share_within": float(np.mean(labels[within] == "TO")) if np.any(within) else float("nan"),
        "hs_median_signed_sec": float(np.median(hs_within)) if hs_within.size else float("nan"),
        "to_median_signed_sec": float(np.median(to_within)) if to_within.size else float("nan"),
    }


def _evaluate_trial(
    trial_name: str,
    raw_csv: Path,
    gt_json: Path,
    events_csv: Optional[Path],
    max_match_sec: float,
    bandpass_hz: Tuple[float, float],
    min_sep_sec: float,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    t, mag = _load_trial_signal(raw_csv)
    qa = assess_time_series_quality(
        t,
        mag,
        min_duration_sec=float(args.qa_min_duration_sec),
        max_missing_ratio=float(args.qa_max_missing_ratio),
        max_gap_sec=float(args.qa_max_gap_sec),
        resample_sampling_cv=float(args.qa_resample_sampling_cv),
        max_sampling_cv=float(args.qa_max_sampling_cv),
        max_abnormal_ratio=float(args.qa_max_abnormal_ratio),
    )
    fs = _fs_from_t(t)
    if events_csv is not None:
        ev_df = pd.read_csv(events_csv)
        pred_times = ev_df["event_time_sec"].to_numpy(dtype=float) if "event_time_sec" in ev_df.columns else np.array([], dtype=float)
    else:
        idxs = proxy_derivative_phase_events(
            t,
            mag,
            fs,
            bandpass_hz=bandpass_hz,
            min_sep_sec=min_sep_sec,
        )
        pred_times = t[idxs.astype(int)] if len(idxs) else np.array([], dtype=float)
    with open(gt_json, "r", encoding="utf-8") as f:
        gt = json.load(f)
    hs_times = np.array(gt.get("all_hs_times_sec", []), dtype=float)
    to_times = np.array(gt.get("all_to_times_sec", []), dtype=float)
    combined = np.sort(np.concatenate([hs_times, to_times]).astype(float))

    hs_signed, hs_fp, hs_fn = _match_events_signed(pred_times, hs_times, max_match_sec)
    to_signed, to_fp, to_fn = _match_events_signed(pred_times, to_times, max_match_sec)
    best_signed, best_fp, best_fn = _match_events_signed(pred_times, combined, max_match_sec)

    row: Dict[str, Any] = {
        "trial": trial_name,
        "n_pred": int(len(pred_times)),
        "n_gt_hs": int(len(hs_times)),
        "n_gt_to": int(len(to_times)),
        "sampling_rate_hz": float(fs),
        "qa_status": qa.status,
        "qa_reason": qa.reason,
        "qa_resampled": False,
        "qa_resample_recommended": bool(qa.resampled),
        "qa_missing_ratio": qa.missing_ratio,
        "qa_duration_sec": qa.duration_sec,
        "qa_sampling_cv": qa.sampling_cv,
        "qa_max_gap_sec": qa.max_gap_sec,
        "qa_abnormal_ratio": qa.abnormal_ratio,
    }
    for prefix, metrics in [
        ("hs", _err_metrics(hs_signed, hs_fp, hs_fn)),
        ("to", _err_metrics(to_signed, to_fp, to_fn)),
        ("best", _err_metrics(best_signed, best_fp, best_fn)),
    ]:
        for k, v in metrics.items():
            row[f"{prefix}_{k}"] = v

    assign = _nearest_assignment(pred_times, hs_times, to_times, max_match_sec)
    row.update(assign)
    row["preferred_by_f1"] = (
        "HS"
        if row["hs_f1"] > row["to_f1"]
        else "TO"
        if row["to_f1"] > row["hs_f1"]
        else "tie"
    )
    row["preferred_by_mae"] = (
        "HS"
        if row["hs_median_ae_sec"] < row["to_median_ae_sec"]
        else "TO"
        if row["to_median_ae_sec"] < row["hs_median_ae_sec"]
        else "tie"
    )
    return row


def _aggregate(df: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_trials": int(len(df))}
    for prefix in ["hs", "to", "best"]:
        for key in ["f1", "precision", "recall", "mae_sec", "median_ae_sec", "p95_abs_sec", "mean_signed_sec", "median_signed_sec"]:
            col = f"{prefix}_{key}"
            vals = df[col].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            out[f"{col}_mean"] = float(np.mean(vals)) if vals.size else None
            out[f"{col}_std"] = float(np.std(vals)) if vals.size else None
    for col in ["within_rate", "hs_share_within", "to_share_within", "hs_median_signed_sec", "to_median_signed_sec"]:
        vals = df[col].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        out[f"{col}_mean"] = float(np.mean(vals)) if vals.size else None
        out[f"{col}_std"] = float(np.std(vals)) if vals.size else None
    out["preferred_by_f1_counts"] = df["preferred_by_f1"].value_counts(dropna=False).to_dict()
    out["preferred_by_mae_counts"] = df["preferred_by_mae"].value_counts(dropna=False).to_dict()
    return out


def _write_sensitivity(
    out_dir: Path,
    trials: List[Tuple[str, Path, Path, Optional[Path]]],
    tolerances: List[float],
    bandpass_hz: Tuple[float, float],
    min_sep_sec: float,
    args: argparse.Namespace,
) -> None:
    rows: List[Dict[str, Any]] = []
    for tol in tolerances:
        trial_rows = [
            _evaluate_trial(name, raw_csv, gt_json, events_csv, tol, bandpass_hz, min_sep_sec, args)
            for name, raw_csv, gt_json, events_csv in trials
        ]
        agg = _aggregate(pd.DataFrame(trial_rows))
        rows.append(
            {
                "max_match_sec": float(tol),
                "hs_f1_mean": agg["hs_f1_mean"],
                "to_f1_mean": agg["to_f1_mean"],
                "best_f1_mean": agg["best_f1_mean"],
                "hs_median_ae_sec_mean": agg["hs_median_ae_sec_mean"],
                "to_median_ae_sec_mean": agg["to_median_ae_sec_mean"],
                "hs_share_within_mean": agg["hs_share_within_mean"],
                "to_share_within_mean": agg["to_share_within_mean"],
            }
        )
    sens_df = pd.DataFrame(rows)
    sens_df.to_csv(out_dir / "sensitivity.csv", index=False)


def _write_readme(
    out_dir: Path,
    agg: Dict[str, Any],
    qa_summary: Dict[str, int],
    args: argparse.Namespace,
) -> None:
    lines: List[str] = []
    candidate_label = "derivative_phase_magnitude (refined student)" if args.refined_run else "derivative_phase_magnitude (raw)"
    lines.append("# Candidate 1 Gold Timing Evaluation")
    lines.append("")
    lines.append(f"- candidate: `{candidate_label}`")
    lines.append(f"- ground_truth_dir: `{args.ground_truth_dir}`")
    lines.append(f"- max_match_sec: `{float(args.max_match_sec):.3f}`")
    lines.append(f"- bandpass_hz: `{float(args.band_low):.1f}-{float(args.band_high):.1f}`")
    lines.append(f"- min_sep_sec: `{float(args.min_sep_sec):.2f}`")
    lines.append(f"- source: `{'refined_run' if args.refined_run else 'raw_proxy'}`")
    lines.append("")
    lines.append("## QA")
    lines.append("")
    lines.append(f"- retained tests: `{qa_summary['n_retained_tests']}` / `{qa_summary['n_total_tests']}`")
    lines.append(f"- excluded missing: `{qa_summary['n_excluded_missing']}`")
    lines.append(f"- excluded sampling instability: `{qa_summary['n_excluded_sampling_instability']}`")
    lines.append(f"- excluded abnormal segments: `{qa_summary['n_excluded_abnormal_segments']}`")
    lines.append(f"- excluded short duration: `{qa_summary['n_excluded_short_duration']}`")
    lines.append("")
    lines.append("## Aggregate")
    lines.append("")
    lines.append(f"- trials: `{agg['n_trials']}`")
    lines.append(f"- HS F1 mean: `{agg['hs_f1_mean']:.3f}`")
    lines.append(f"- TO F1 mean: `{agg['to_f1_mean']:.3f}`")
    lines.append(f"- HS median abs error mean: `{agg['hs_median_ae_sec_mean']*1000:.1f} ms`")
    lines.append(f"- TO median abs error mean: `{agg['to_median_ae_sec_mean']*1000:.1f} ms`")
    lines.append(f"- HS median signed offset mean: `{agg['hs_median_signed_sec_mean']*1000:.1f} ms`")
    lines.append(f"- TO median signed offset mean: `{agg['to_median_signed_sec_mean']*1000:.1f} ms`")
    lines.append(f"- within-tolerance HS share mean: `{agg['hs_share_within_mean']:.3f}`")
    lines.append(f"- within-tolerance TO share mean: `{agg['to_share_within_mean']:.3f}`")
    lines.append(f"- preferred by F1 counts: `{agg['preferred_by_f1_counts']}`")
    lines.append(f"- preferred by median-AE counts: `{agg['preferred_by_mae_counts']}`")
    lines.append("")
    lines.append("## Interpretation rule")
    lines.append("")
    lines.append("- Compare HS vs TO by F1 and median absolute error.")
    lines.append("- Use signed offsets to characterize whether Candidate 1 tends to occur before or after the matched event.")
    lines.append("- Do not interpret this report as proof that Candidate 1 equals a physiological event.")
    lines.append("")
    lines.append("## Files")
    lines.append("")
    lines.append(f"- `{out_dir / 'per_trial_results.csv'}`")
    lines.append(f"- `{out_dir / 'aggregate_results.json'}`")
    lines.append(f"- `{out_dir / 'qa_summary.json'}`")
    lines.append(f"- `{out_dir / 'summary.md'}`")
    lines.append(f"- `{out_dir / 'sensitivity.csv'}`")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate raw Candidate 1 timing against public clinical_gait HS/TO ground truth."
    )
    p.add_argument(
        "--ground-truth-dir",
        default=str(REPO_ROOT / "data" / "public_datasets" / "clinical_gait" / "converted"),
    )
    p.add_argument("--refined-run", default="", help="Optional refined run; if set, evaluate refined events instead of raw proxy events.")
    p.add_argument("--max-match-sec", type=float, default=0.15)
    p.add_argument("--sensitivity-max-match-sec", default="0.05,0.10,0.15")
    p.add_argument("--band-low", type=float, default=0.6)
    p.add_argument("--band-high", type=float, default=3.0)
    p.add_argument("--min-sep-sec", type=float, default=0.30)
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
    gt_dir = Path(args.ground_truth_dir).expanduser().resolve()
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / f"phase3_candidate1_gold_timing_eval_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    refined_run = Path(args.refined_run).expanduser().resolve() if args.refined_run else None
    trials = _discover_refined_trials(refined_run, gt_dir) if refined_run else _discover_trials(gt_dir)
    if not trials:
        raise FileNotFoundError(f"No trials found under {gt_dir}")

    bandpass_hz = (float(args.band_low), float(args.band_high))
    rows = [
        _evaluate_trial(name, raw_csv, gt_json, events_csv, float(args.max_match_sec), bandpass_hz, float(args.min_sep_sec), args)
        for name, raw_csv, gt_json, events_csv in trials
    ]
    df = pd.DataFrame(rows).sort_values("trial").reset_index(drop=True)
    df.to_csv(out_dir / "per_trial_results.csv", index=False)

    retained = df[df["qa_status"] == "pass"].copy()
    agg = _aggregate(retained if not retained.empty else df)
    with open(out_dir / "aggregate_results.json", "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)
    qa_summary = summarize_qa(df.to_dict(orient="records"))
    with open(out_dir / "qa_summary.json", "w", encoding="utf-8") as f:
        json.dump(qa_summary, f, indent=2)

    tolerances = [float(x.strip()) for x in str(args.sensitivity_max_match_sec).split(",") if x.strip()]
    _write_sensitivity(out_dir, trials, tolerances, bandpass_hz, float(args.min_sep_sec), args)
    _write_readme(out_dir, agg, qa_summary, args)
    print(str(out_dir))


if __name__ == "__main__":
    main()
