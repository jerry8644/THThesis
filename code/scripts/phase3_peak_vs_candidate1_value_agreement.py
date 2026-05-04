#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple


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

from src.phase3_eval_utils import aggregate_metric_pair, error_metrics  # noqa: E402
from src.phase3_event_proxies import bandpass, demean_and_scale, proxy_derivative_phase_events  # noqa: E402


METRICS = [
    ("median_step_duration_sec", "step_time_sec", "s"),
    ("median_stride_duration_sec", "stride_time_sec", "s"),
    ("cadence_spm", "cadence_spm", "steps/min"),
]

ANCHORS = [
    ("candidate1", "Candidate 1"),
    ("positive_peak", "Peak"),
]

REFERENCES = [
    ("hs", "HS", "all_hs_times_sec"),
    ("to", "TO", "all_to_times_sec"),
]


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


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


def _time_axis_failure_reason(t: np.ndarray) -> str:
    if len(t) < 2:
        return "too_few_samples"
    dt = np.diff(t)
    if np.any(~np.isfinite(dt)):
        return "nonfinite_time_step"
    if np.any(dt <= 0):
        return "non_monotonic_time"
    duration = float(t[-1] - t[0])
    if not np.isfinite(duration) or duration <= 0:
        return "nonpositive_duration"
    return ""


def _discover_trials(gt_dir: Path) -> List[Tuple[str, Path, Path]]:
    trials: List[Tuple[str, Path, Path]] = []
    for trial_dir in sorted(gt_dir.iterdir()):
        if not trial_dir.is_dir():
            continue
        raw_csv = trial_dir / "Data 1" / "Raw Data.csv"
        gt_json = trial_dir / "ground_truth.json"
        if raw_csv.is_file() and gt_json.is_file():
            trials.append((trial_dir.name, raw_csv, gt_json))
    return trials


def _positive_peak_events(
    t: np.ndarray,
    sig: np.ndarray,
    fs: float,
    *,
    bandpass_hz: Tuple[float, float],
    min_sep_sec: float,
) -> np.ndarray:
    low, high = bandpass_hz
    bp = bandpass(demean_and_scale(sig), fs, float(low), float(high))
    distance = max(1, int(round(float(min_sep_sec) * float(fs))))
    peaks, _ = find_peaks(bp, distance=distance)
    if len(peaks) == 0:
        return np.array([], dtype=int)
    return peaks.astype(int)


def _temporal_metrics_from_events(times: np.ndarray) -> Dict[str, float]:
    x = np.sort(np.asarray(times, dtype=float))
    x = x[np.isfinite(x)]
    step = np.diff(x) if x.size >= 2 else np.array([], dtype=float)
    stride = x[2:] - x[:-2] if x.size >= 3 else np.array([], dtype=float)
    median_step = float(np.median(step)) if step.size else float("nan")
    median_stride = float(np.median(stride)) if stride.size else float("nan")
    mean_step = float(np.mean(step)) if step.size else float("nan")
    cadence = float(60.0 / mean_step) if np.isfinite(mean_step) and mean_step > 0 else float("nan")
    return {
        "n_events": int(x.size),
        "median_step_duration_sec": median_step,
        "median_stride_duration_sec": median_stride,
        "cadence_spm": cadence,
    }


def _filter_to_signal_range(times: np.ndarray, t: np.ndarray) -> np.ndarray:
    x = np.asarray(times, dtype=float)
    x = x[np.isfinite(x)]
    if len(t) == 0:
        return x
    lo = float(np.nanmin(t))
    hi = float(np.nanmax(t))
    return x[(x >= lo) & (x <= hi)]


def _metrics_from_named_times(prefix: str, times: np.ndarray) -> Dict[str, Any]:
    vals = _temporal_metrics_from_events(times)
    out: Dict[str, Any] = {f"{prefix}_n_events": vals["n_events"]}
    for metric_key, _, _ in METRICS:
        out[f"{prefix}_{metric_key}"] = vals[metric_key]
    return out


def _append_errors(
    row: Dict[str, Any],
    *,
    anchor_prefix: str,
    ref_prefix: str,
    anchor_vals: Dict[str, float],
    ref_vals: Dict[str, float],
) -> None:
    for metric_key, _, _ in METRICS:
        err = error_metrics(anchor_vals[metric_key], ref_vals[metric_key])
        for err_key, err_value in err.items():
            row[f"{anchor_prefix}_vs_{ref_prefix}_{metric_key}_{err_key}"] = err_value


def _evaluate_trial(
    trial_name: str,
    raw_csv: Path,
    gt_json: Path,
    *,
    bandpass_hz: Tuple[float, float],
    min_sep_sec: float,
) -> Dict[str, Any]:
    t, mag = _load_trial_signal(raw_csv)
    time_failure = _time_axis_failure_reason(t)
    if time_failure:
        raise ValueError(time_failure)
    fs = _fs_from_t(t)
    candidate_idxs = proxy_derivative_phase_events(
        t,
        mag,
        fs,
        bandpass_hz=bandpass_hz,
        min_sep_sec=min_sep_sec,
    )
    peak_idxs = _positive_peak_events(
        t,
        mag,
        fs,
        bandpass_hz=bandpass_hz,
        min_sep_sec=min_sep_sec,
    )

    anchor_times = {
        "candidate1": t[candidate_idxs.astype(int)] if len(candidate_idxs) else np.array([], dtype=float),
        "positive_peak": t[peak_idxs.astype(int)] if len(peak_idxs) else np.array([], dtype=float),
    }

    with open(gt_json, "r", encoding="utf-8") as f:
        gt = json.load(f)
    ref_times = {
        ref_prefix: _filter_to_signal_range(np.array(gt.get(gt_key, []), dtype=float), t)
        for ref_prefix, _, gt_key in REFERENCES
    }

    row: Dict[str, Any] = {"trial": trial_name, "sampling_rate_hz": fs}
    anchor_vals_by_prefix: Dict[str, Dict[str, float]] = {}
    ref_vals_by_prefix: Dict[str, Dict[str, float]] = {}

    for anchor_prefix, _ in ANCHORS:
        vals = _temporal_metrics_from_events(anchor_times[anchor_prefix])
        anchor_vals_by_prefix[anchor_prefix] = vals
        row.update(_metrics_from_named_times(anchor_prefix, anchor_times[anchor_prefix]))

    for ref_prefix, _, _ in REFERENCES:
        vals = _temporal_metrics_from_events(ref_times[ref_prefix])
        ref_vals_by_prefix[ref_prefix] = vals
        row.update(_metrics_from_named_times(ref_prefix, ref_times[ref_prefix]))

    for anchor_prefix, _ in ANCHORS:
        for ref_prefix, _, _ in REFERENCES:
            _append_errors(
                row,
                anchor_prefix=anchor_prefix,
                ref_prefix=ref_prefix,
                anchor_vals=anchor_vals_by_prefix[anchor_prefix],
                ref_vals=ref_vals_by_prefix[ref_prefix],
            )

    return row


def _support_level(median_abs_rel_error_pct: float, pearson_corr: float) -> str:
    if np.isfinite(median_abs_rel_error_pct) and np.isfinite(pearson_corr):
        if median_abs_rel_error_pct <= 5.0 and pearson_corr >= 0.90:
            return "supported"
        if median_abs_rel_error_pct <= 10.0 and pearson_corr >= 0.80:
            return "partial"
    return "not_supported"


def _aggregate_rows(per_trial: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for anchor_prefix, anchor_name in ANCHORS:
        for ref_prefix, ref_name, _ in REFERENCES:
            for metric_key, metric_name, unit in METRICS:
                pred_col = f"{anchor_prefix}_{metric_key}"
                ref_col = f"{ref_prefix}_{metric_key}"
                err_prefix = f"{anchor_prefix}_vs_{ref_prefix}_{metric_key}"
                agg = aggregate_metric_pair(per_trial, pred_col, ref_col, err_prefix)
                rows.append(
                    {
                        "anchor": anchor_prefix,
                        "anchor_name": anchor_name,
                        "reference": ref_prefix,
                        "reference_name": ref_name,
                        "metric": metric_name,
                        "metric_key": metric_key,
                        "unit": unit,
                        **agg,
                        "support_level": _support_level(
                            agg["median_abs_rel_error_pct"],
                            agg["pearson_corr"],
                        ),
                    }
                )
    return pd.DataFrame(rows)


def _compare_candidates(summary: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    primary = summary[summary["reference"] == "hs"].copy()
    for metric_name in ["step_time_sec", "stride_time_sec", "cadence_spm"]:
        cand = primary[(primary["anchor"] == "candidate1") & (primary["metric"] == metric_name)].iloc[0]
        peak = primary[(primary["anchor"] == "positive_peak") & (primary["metric"] == metric_name)].iloc[0]
        cand_err = float(cand["median_abs_rel_error_pct"])
        peak_err = float(peak["median_abs_rel_error_pct"])
        cand_corr = float(cand["pearson_corr"])
        peak_corr = float(peak["pearson_corr"])
        delta_err = cand_err - peak_err
        delta_corr = cand_corr - peak_corr
        practical_tie = bool(abs(delta_err) < 0.5 and abs(delta_corr) < 0.02)
        if practical_tie:
            winner = "practical_tie"
        elif cand_err < peak_err:
            winner = "candidate1"
        else:
            winner = "positive_peak"
        rows.append(
            {
                "reference": "hs",
                "metric": metric_name,
                "candidate1_median_abs_rel_error_pct": cand_err,
                "positive_peak_median_abs_rel_error_pct": peak_err,
                "delta_candidate1_minus_peak_abs_rel_error_pct": delta_err,
                "candidate1_pearson_corr": cand_corr,
                "positive_peak_pearson_corr": peak_corr,
                "delta_candidate1_minus_peak_corr": delta_corr,
                "winner": winner,
                "practical_tie": practical_tie,
            }
        )
    comparison = pd.DataFrame(rows)
    counted = comparison[comparison["winner"] != "practical_tie"]
    n_cand = int(np.sum(counted["winner"] == "candidate1"))
    n_peak = int(np.sum(counted["winner"] == "positive_peak"))
    n_tie = int(np.sum(comparison["winner"] == "practical_tie"))
    if n_cand >= 2:
        overall = "candidate1_better"
    elif n_peak >= 2:
        overall = "positive_peak_better"
    else:
        overall = "practical_tie_or_mixed"
    verdict = {
        "primary_reference": "HS",
        "candidate1_metric_wins": n_cand,
        "positive_peak_metric_wins": n_peak,
        "practical_tie_metrics": n_tie,
        "overall_winner": overall,
    }
    return comparison, verdict


def _records_for_json(df: pd.DataFrame) -> List[Dict[str, Any]]:
    return json.loads(df.replace({np.nan: None}).to_json(orient="records"))


def _fmt_float(value: Any, digits: int = 2) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "nan"
    if not np.isfinite(v):
        return "nan"
    return f"{v:.{digits}f}"


def _metric_label(metric_name: str) -> str:
    return {
        "step_time_sec": "step time",
        "stride_time_sec": "stride time",
        "cadence_spm": "cadence",
    }.get(metric_name, metric_name)


def _winner_sentence(verdict: Dict[str, Any]) -> str:
    overall = verdict["overall_winner"]
    if overall == "candidate1_better":
        return "Candidate 1 beats Peak on the primary HS temporal metrics."
    if overall == "positive_peak_better":
        return "Peak beats Candidate 1 on the primary HS temporal metrics."
    return "Candidate 1 and Peak are practically tied or mixed on the primary HS temporal metrics."


def _write_summary(
    out_dir: Path,
    per_trial: pd.DataFrame,
    summary: pd.DataFrame,
    comparison: pd.DataFrame,
    verdict: Dict[str, Any],
    args: argparse.Namespace,
    *,
    n_total_trials: int,
    n_excluded_trials: int,
) -> None:
    lines: List[str] = []
    lines.append("# Peak vs Candidate 1 Temporal Metric Comparison")
    lines.append("")
    lines.append("## Direct answer")
    lines.append("")
    lines.append(f"- {_winner_sentence(verdict)}")
    lines.append(f"- primary reference: `HS`; sensitivity reference: `TO`")
    lines.append(f"- total trials discovered: `{n_total_trials}`")
    lines.append(f"- retained valid trials: `{len(per_trial)}`")
    lines.append(f"- excluded trials: `{n_excluded_trials}`")
    lines.append(f"- bandpass: `{float(args.band_low):.1f}-{float(args.band_high):.1f} Hz`")
    lines.append(f"- min separation: `{float(args.min_sep_sec):.2f} s`")
    lines.append("- HS/TO reference events are filtered to the raw signal time range before computing temporal metrics.")
    lines.append("")
    lines.append("## HS primary comparison")
    lines.append("")
    lines.append("| metric | Candidate 1 median abs rel err | Peak median abs rel err | delta C1-Peak | Candidate 1 corr | Peak corr | winner |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for _, row in comparison.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    _metric_label(str(row["metric"])),
                    f"{_fmt_float(row['candidate1_median_abs_rel_error_pct'])}%",
                    f"{_fmt_float(row['positive_peak_median_abs_rel_error_pct'])}%",
                    f"{_fmt_float(row['delta_candidate1_minus_peak_abs_rel_error_pct'])} pp",
                    _fmt_float(row["candidate1_pearson_corr"], 3),
                    _fmt_float(row["positive_peak_pearson_corr"], 3),
                    str(row["winner"]),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## TO sensitivity")
    lines.append("")
    lines.append("| anchor | metric | median abs rel err | Pearson corr | support |")
    lines.append("|---|---|---:|---:|---|")
    to_rows = summary[summary["reference"] == "to"].copy()
    for _, row in to_rows.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["anchor_name"]),
                    _metric_label(str(row["metric"])),
                    f"{_fmt_float(row['median_abs_rel_error_pct'])}%",
                    _fmt_float(row["pearson_corr"], 3),
                    str(row["support_level"]),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    if verdict["overall_winner"] == "candidate1_better":
        lines.append("- Candidate 1 is better than the simple positive peak for this raw temporal-value test.")
    elif verdict["overall_winner"] == "positive_peak_better":
        lines.append("- The simple positive peak is better than Candidate 1 for this raw temporal-value test.")
    else:
        lines.append("- The raw temporal-value test does not show a clean winner between Candidate 1 and the positive peak.")
    lines.append("- This comparison only tests step time, stride time, and cadence agreement; it does not test learnability, cross-placement utility, or physiological mechanism.")
    lines.append("")
    lines.append("## Files")
    lines.append("")
    lines.append(f"- `{out_dir / 'per_trial_results.csv'}`")
    lines.append(f"- `{out_dir / 'agreement_summary.csv'}`")
    lines.append(f"- `{out_dir / 'comparison_summary.csv'}`")
    lines.append(f"- `{out_dir / 'excluded_trials.csv'}`")
    lines.append(f"- `{out_dir / 'aggregate_results.json'}`")
    lines.append(f"- `{out_dir / 'summary.md'}`")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare raw Candidate 1 events against bandpassed positive peaks for temporal metric agreement."
    )
    p.add_argument(
        "--ground-truth-dir",
        default=str(REPO_ROOT / "data" / "public_datasets" / "clinical_gait" / "converted"),
    )
    p.add_argument("--band-low", type=float, default=0.6)
    p.add_argument("--band-high", type=float, default=3.0)
    p.add_argument("--min-sep-sec", type=float, default=0.30)
    p.add_argument("--output-dir", default="")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    gt_dir = Path(args.ground_truth_dir).expanduser().resolve()
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / f"phase3_peak_vs_candidate1_value_agreement_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    trials = _discover_trials(gt_dir)
    if not trials:
        raise FileNotFoundError(f"No trials found under {gt_dir}")

    bandpass_hz = (float(args.band_low), float(args.band_high))
    rows: List[Dict[str, Any]] = []
    excluded_rows: List[Dict[str, Any]] = []
    for name, raw_csv, gt_json in trials:
        try:
            rows.append(
                _evaluate_trial(
                    name,
                    raw_csv,
                    gt_json,
                    bandpass_hz=bandpass_hz,
                    min_sep_sec=float(args.min_sep_sec),
                )
            )
        except ValueError as exc:
            reason = str(exc)
            if reason not in {
                "too_few_samples",
                "nonfinite_time_step",
                "non_monotonic_time",
                "nonpositive_duration",
            }:
                raise
            excluded_rows.append(
                {
                    "trial": name,
                    "reason": reason,
                    "raw_csv": str(raw_csv),
                    "ground_truth_json": str(gt_json),
                }
            )

    per_trial = pd.DataFrame(rows).sort_values("trial").reset_index(drop=True)
    per_trial.to_csv(out_dir / "per_trial_results.csv", index=False)
    excluded = pd.DataFrame(excluded_rows)
    excluded.to_csv(out_dir / "excluded_trials.csv", index=False)

    summary = _aggregate_rows(per_trial)
    summary.to_csv(out_dir / "agreement_summary.csv", index=False)

    comparison, verdict = _compare_candidates(summary)
    comparison.to_csv(out_dir / "comparison_summary.csv", index=False)

    aggregate = {
        "n_trials": int(len(per_trial)),
        "n_total_trials_discovered": int(len(trials)),
        "n_excluded_trials": int(len(excluded)),
        "excluded_trials": _records_for_json(excluded) if not excluded.empty else [],
        "primary_reference": "HS",
        "sensitivity_reference": "TO",
        "anchors": [a[0] for a in ANCHORS],
        "metrics": [m[1] for m in METRICS],
        "bandpass_hz": [float(args.band_low), float(args.band_high)],
        "min_sep_sec": float(args.min_sep_sec),
        "winner_verdict": verdict,
        "agreement_summary": _records_for_json(summary),
        "comparison_summary": _records_for_json(comparison),
    }
    with open(out_dir / "aggregate_results.json", "w", encoding="utf-8") as f:
        json.dump(aggregate, f, indent=2)

    _write_summary(out_dir, per_trial, summary, comparison, verdict, args, n_total_trials=len(trials), n_excluded_trials=len(excluded))
    print(str(out_dir))


if __name__ == "__main__":
    main()
