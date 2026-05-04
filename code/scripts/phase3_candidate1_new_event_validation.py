#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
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


def _nearest_delta(x: float, arr: np.ndarray) -> float:
    if len(arr) == 0:
        return float("nan")
    idx = int(np.argmin(np.abs(arr - x)))
    return float(x - arr[idx])


@dataclass(frozen=True)
class PredPhase:
    trial: str
    subject: str
    mean_stride_time_sec: float
    event_time_sec: float
    nearest_label: str
    nearest_signed_sec: float
    within_tol: bool
    interval_type: str
    phase: float


def _subject_from_trial(trial: str) -> str:
    parts = str(trial).split("_")
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return str(trial)


def _compute_trial_phase_rows(
    trial_name: str,
    raw_csv: Path,
    gt_json: Path,
    mean_stride_time_sec: float,
    tol_sec: float,
    bandpass_hz: Tuple[float, float],
    min_sep_sec: float,
) -> List[PredPhase]:
    t, mag = _load_trial_signal(raw_csv)
    fs = _fs_from_t(t)
    idxs = proxy_derivative_phase_events(
        t,
        mag,
        fs,
        bandpass_hz=bandpass_hz,
        min_sep_sec=min_sep_sec,
    )
    pred = t[idxs.astype(int)] if len(idxs) else np.array([], dtype=float)
    gt = json.load(open(gt_json, "r", encoding="utf-8"))
    hs = np.sort(np.asarray(gt.get("all_hs_times_sec", []), dtype=float))
    to = np.sort(np.asarray(gt.get("all_to_times_sec", []), dtype=float))
    edges = sorted([(float(x), "HS") for x in hs] + [(float(x), "TO") for x in to])
    edge_times = np.asarray([x for x, _ in edges], dtype=float)
    rows: List[PredPhase] = []
    for x in pred.astype(float):
        hs_delta = _nearest_delta(float(x), hs)
        to_delta = _nearest_delta(float(x), to)
        if np.isfinite(hs_delta) and np.isfinite(to_delta):
            if abs(hs_delta) <= abs(to_delta):
                nearest_label = "HS"
                nearest_signed = hs_delta
            else:
                nearest_label = "TO"
                nearest_signed = to_delta
        elif np.isfinite(hs_delta):
            nearest_label = "HS"
            nearest_signed = hs_delta
        elif np.isfinite(to_delta):
            nearest_label = "TO"
            nearest_signed = to_delta
        else:
            nearest_label = "NA"
            nearest_signed = float("nan")

        if len(edge_times) < 2:
            continue
        right = int(np.searchsorted(edge_times, x, side="right"))
        if right <= 0 or right >= len(edges):
            continue
        prev_t, prev_lab = edges[right - 1]
        next_t, next_lab = edges[right]
        if not (prev_t <= x <= next_t):
            continue
        dur = float(next_t - prev_t)
        if dur <= 0:
            continue
        phase = float((x - prev_t) / dur)
        rows.append(
            PredPhase(
                trial=trial_name,
                subject=_subject_from_trial(trial_name),
                mean_stride_time_sec=float(mean_stride_time_sec),
                event_time_sec=float(x),
                nearest_label=nearest_label,
                nearest_signed_sec=float(nearest_signed),
                within_tol=bool(np.isfinite(nearest_signed) and abs(nearest_signed) <= float(tol_sec)),
                interval_type=f"{prev_lab}->{next_lab}",
                phase=phase,
            )
        )
    return rows


def _speed_bins(summary_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(summary_csv)
    df["trial"] = df["subject"] + "_" + df["trial"]
    df["speed_bin"] = pd.qcut(
        df["mean_stride_time_sec"],
        3,
        labels=["fast_like", "mid_like", "slow_like"],
    )
    return df[["trial", "mean_stride_time_sec", "speed_bin"]]


def _series_stats(x: pd.Series) -> Dict[str, float]:
    vals = x.dropna().astype(float)
    if vals.empty:
        return {"mean": float("nan"), "std": float("nan"), "median": float("nan"), "iqr": float("nan")}
    q1 = float(vals.quantile(0.25))
    q3 = float(vals.quantile(0.75))
    return {
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=0)),
        "median": float(vals.median()),
        "iqr": float(q3 - q1),
    }


def _compute_claim_tier(
    baseline: Dict[str, Any],
    dominant_interval_share: float,
    dominant_phase_iqr: float,
    subject_std_median: float,
    speed_mean_range: float,
) -> str:
    to_better = (
        baseline.get("to_f1_mean", 0.0) > baseline.get("hs_f1_mean", 0.0)
        and baseline.get("to_median_ae_sec_mean", 999.0) < baseline.get("hs_median_ae_sec_mean", 999.0)
    )
    to_nonzero = abs(float(baseline.get("to_median_signed_sec_mean", 0.0) or 0.0)) >= 0.015
    stable = (
        float(dominant_interval_share) >= 0.60
        and float(dominant_phase_iqr) <= 0.20
        and float(subject_std_median) <= 0.12
        and float(speed_mean_range) <= 0.10
    )
    if to_better and to_nonzero and stable:
        return "new gait-event-timing candidate distinct from HS/TO, currently closest to TO"
    if to_better:
        return "TO-adjacent gait-related landmark"
    return "inconclusive"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Validate Candidate 1 as a possible new gait-event timing candidate using public healthy lower-back data."
    )
    p.add_argument(
        "--gold-eval-dir",
        required=True,
        help="Output dir from phase3_candidate1_gold_timing_eval.py",
    )
    p.add_argument(
        "--ground-truth-dir",
        default=str(REPO_ROOT / "data" / "public_datasets" / "clinical_gait" / "converted"),
    )
    p.add_argument(
        "--summary-csv",
        default=str(REPO_ROOT / "data" / "public_datasets" / "clinical_gait" / "converted" / "summary.csv"),
    )
    p.add_argument("--tol-list", default="0.05,0.10,0.15")
    p.add_argument("--band-low", type=float, default=0.6)
    p.add_argument("--band-high", type=float, default=3.0)
    p.add_argument("--min-sep-sec", type=float, default=0.30)
    p.add_argument("--output-dir", default="")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    gold_eval_dir = Path(args.gold_eval_dir).expanduser().resolve()
    gt_dir = Path(args.ground_truth_dir).expanduser().resolve()
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / f"phase3_candidate1_new_event_validation_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline = json.load(open(gold_eval_dir / "aggregate_results.json", "r", encoding="utf-8"))
    speed_df = _speed_bins(Path(args.summary_csv))
    speed_map = dict(zip(speed_df["trial"], speed_df["mean_stride_time_sec"], strict=False))
    speed_bin_map = dict(zip(speed_df["trial"], speed_df["speed_bin"], strict=False))
    tolerances = [float(x.strip()) for x in str(args.tol_list).split(",") if x.strip()]
    bandpass_hz = (float(args.band_low), float(args.band_high))
    trials = _discover_trials(gt_dir)

    sens_rows: List[Dict[str, Any]] = []
    default_df: Optional[pd.DataFrame] = None
    default_tol = max(tolerances)
    for tol in tolerances:
        rows: List[PredPhase] = []
        for trial_name, raw_csv, gt_json in trials:
            rows.extend(
                _compute_trial_phase_rows(
                    trial_name,
                    raw_csv,
                    gt_json,
                    mean_stride_time_sec=float(speed_map.get(trial_name, np.nan)),
                    tol_sec=float(tol),
                    bandpass_hz=bandpass_hz,
                    min_sep_sec=float(args.min_sep_sec),
                )
            )
        df = pd.DataFrame([r.__dict__ for r in rows])
        if df.empty:
            continue
        df["speed_bin"] = df["trial"].map(speed_bin_map)
        matched = df[df["within_tol"]].copy()
        interval_share = matched["interval_type"].value_counts(normalize=True)
        dominant_interval = interval_share.index[0]
        dominant_share = float(interval_share.iloc[0])
        dom = matched[matched["interval_type"] == dominant_interval].copy()
        phase_stats = _series_stats(dom["phase"])
        subj = dom.groupby("subject")["phase"].agg(["mean", "std"]).reset_index()
        subj_std_median = float(subj["std"].dropna().median()) if subj["std"].dropna().size else float("nan")
        spd = dom.groupby("speed_bin", observed=False)["phase"].mean()
        speed_mean_range = float(spd.max() - spd.min()) if len(spd.dropna()) >= 2 else float("nan")
        sens_rows.append(
            {
                "tol_sec": float(tol),
                "n_predictions": int(len(df)),
                "n_within_tol": int(len(matched)),
                "dominant_interval": dominant_interval,
                "dominant_interval_share": dominant_share,
                "dominant_phase_median": phase_stats["median"],
                "dominant_phase_iqr": phase_stats["iqr"],
                "subject_std_median": subj_std_median,
                "speed_mean_range": speed_mean_range,
            }
        )
        if abs(float(tol) - float(default_tol)) < 1e-9:
            default_df = df.copy()

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(out_dir / "phase_sensitivity.csv", index=False)
    if default_df is None or default_df.empty:
        raise RuntimeError("No default tolerance phase rows computed.")

    default_df["speed_bin"] = default_df["trial"].map(speed_bin_map)
    matched = default_df[default_df["within_tol"]].copy()
    matched.to_csv(out_dir / "per_prediction_phase_rows.csv", index=False)

    interval_share = matched["interval_type"].value_counts(normalize=True)
    dominant_interval = str(interval_share.index[0])
    dominant_share = float(interval_share.iloc[0])
    dom = matched[matched["interval_type"] == dominant_interval].copy()
    trial_phase = dom.groupby("trial")["phase"].agg(["count", "median", "mean", "std"]).reset_index()
    trial_phase.to_csv(out_dir / "per_trial_phase_summary.csv", index=False)
    subj_phase = dom.groupby("subject")["phase"].agg(["count", "mean", "std", "median"]).reset_index()
    subj_phase.to_csv(out_dir / "per_subject_phase_summary.csv", index=False)
    speed_phase = dom.groupby("speed_bin", observed=False)["phase"].agg(["count", "mean", "std", "median"]).reset_index()
    speed_phase.to_csv(out_dir / "per_speedbin_phase_summary.csv", index=False)

    phase_stats = _series_stats(dom["phase"])
    subject_std_vals = subj_phase["std"].dropna().astype(float)
    subject_std_median = float(subject_std_vals.median()) if not subject_std_vals.empty else float("nan")
    speed_means = speed_phase["mean"].dropna().astype(float)
    speed_mean_range = float(speed_means.max() - speed_means.min()) if len(speed_means) >= 2 else float("nan")
    claim_tier = _compute_claim_tier(
        baseline,
        dominant_share,
        phase_stats["iqr"],
        subject_std_median,
        speed_mean_range,
    )

    aggregate = {
        "baseline_gold_eval_dir": str(gold_eval_dir),
        "n_trials": int(default_df["trial"].nunique()),
        "n_predictions": int(len(default_df)),
        "n_within_tol": int(len(matched)),
        "dominant_interval": dominant_interval,
        "dominant_interval_share": dominant_share,
        "dominant_phase_mean": phase_stats["mean"],
        "dominant_phase_std": phase_stats["std"],
        "dominant_phase_median": phase_stats["median"],
        "dominant_phase_iqr": phase_stats["iqr"],
        "subject_std_median": subject_std_median,
        "subject_std_p90": float(subject_std_vals.quantile(0.9)) if not subject_std_vals.empty else None,
        "speed_mean_range": speed_mean_range,
        "claim_tier": claim_tier,
    }
    with open(out_dir / "aggregate_results.json", "w", encoding="utf-8") as f:
        json.dump(aggregate, f, indent=2)

    lines: List[str] = []
    lines.append("# Candidate 1 New Gait-Event Validation")
    lines.append("")
    lines.append("- candidate: `derivative_phase_magnitude` (raw)")
    lines.append("- cohort scope: `healthy only (HS)`")
    lines.append(f"- baseline gold eval: `{gold_eval_dir}`")
    lines.append(f"- default tolerance: `{default_tol:.2f} s`")
    lines.append("")
    lines.append("## Baseline retained")
    lines.append("")
    lines.append(f"- TO F1 mean: `{baseline['to_f1_mean']:.3f}` vs HS `{baseline['hs_f1_mean']:.3f}`")
    lines.append(f"- TO median AE mean: `{baseline['to_median_ae_sec_mean']*1000:.1f} ms` vs HS `{baseline['hs_median_ae_sec_mean']*1000:.1f} ms`")
    lines.append(f"- TO median signed offset mean: `{baseline['to_median_signed_sec_mean']*1000:.1f} ms`")
    lines.append(f"- HS median signed offset mean: `{baseline['hs_median_signed_sec_mean']*1000:.1f} ms`")
    lines.append("")
    lines.append("## Cycle-position analysis")
    lines.append("")
    lines.append(f"- dominant interval: `{dominant_interval}`")
    lines.append(f"- dominant interval share: `{dominant_share:.3f}`")
    lines.append(f"- dominant phase median: `{phase_stats['median']:.3f}`")
    lines.append(f"- dominant phase IQR: `{phase_stats['iqr']:.3f}`")
    lines.append(f"- subject std median: `{subject_std_median:.3f}`")
    lines.append(f"- speed-bin mean range: `{speed_mean_range:.3f}`")
    lines.append("")
    lines.append("## Tolerance sensitivity")
    lines.append("")
    for _, r in sens_df.iterrows():
        lines.append(
            f"- tol={float(r['tol_sec']):.2f}: interval=`{r['dominant_interval']}`, share=`{float(r['dominant_interval_share']):.3f}`, "
            f"phase median=`{float(r['dominant_phase_median']):.3f}`, IQR=`{float(r['dominant_phase_iqr']):.3f}`"
        )
    lines.append("")
    lines.append("## Final claim tier")
    lines.append("")
    lines.append(f"- `{claim_tier}`")
    lines.append("")
    lines.append("## Files")
    lines.append("")
    for name in [
        "aggregate_results.json",
        "phase_sensitivity.csv",
        "per_prediction_phase_rows.csv",
        "per_trial_phase_summary.csv",
        "per_subject_phase_summary.csv",
        "per_speedbin_phase_summary.csv",
    ]:
        lines.append(f"- `{out_dir / name}`")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(str(out_dir))


if __name__ == "__main__":
    main()
