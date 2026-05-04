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


def _value_from_times(times: np.ndarray) -> Dict[str, float]:
    times = np.sort(np.asarray(times, dtype=float))
    if len(times) < 2:
        return {
            "n_events": int(len(times)),
            "mean_interval_sec": float("nan"),
            "cadence_spm": float("nan"),
        }
    intervals = np.diff(times)
    mean_interval = float(np.mean(intervals))
    cadence = float(60.0 / mean_interval) if mean_interval > 0 else float("nan")
    return {
        "n_events": int(len(times)),
        "mean_interval_sec": mean_interval,
        "cadence_spm": cadence,
    }


def _error_metrics(anchor_value: float, ref_value: float) -> Dict[str, float]:
    if not np.isfinite(anchor_value) or not np.isfinite(ref_value):
        return {
            "signed_error": float("nan"),
            "abs_error": float("nan"),
            "rel_error_pct": float("nan"),
            "abs_rel_error_pct": float("nan"),
        }
    signed = float(anchor_value - ref_value)
    abs_error = abs(signed)
    if ref_value == 0:
        rel = float("nan")
        abs_rel = float("nan")
    else:
        rel = float((signed / ref_value) * 100.0)
        abs_rel = abs(rel)
    return {
        "signed_error": signed,
        "abs_error": abs_error,
        "rel_error_pct": rel,
        "abs_rel_error_pct": abs_rel,
    }


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 2:
        return float("nan")
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _iqr(vals: np.ndarray) -> float:
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan")
    return float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25))


def _aggregate_pair(df: pd.DataFrame, value_name: str, ref_prefix: str) -> Dict[str, float]:
    anchor_col = f"anchor_{value_name}"
    ref_col = f"{ref_prefix}_{value_name}"
    abs_rel_col = f"{ref_prefix}_{value_name}_abs_rel_error_pct"
    signed_col = f"{ref_prefix}_{value_name}_signed_error"
    vals_abs_rel = df[abs_rel_col].to_numpy(dtype=float)
    vals_signed = df[signed_col].to_numpy(dtype=float)
    return {
        "n_trials": int(np.sum(np.isfinite(vals_abs_rel))),
        "median_abs_rel_error_pct": float(np.nanmedian(vals_abs_rel)),
        "iqr_abs_rel_error_pct": _iqr(vals_abs_rel),
        "mean_signed_error": float(np.nanmean(vals_signed)),
        "pearson_corr": _safe_corr(
            df[anchor_col].to_numpy(dtype=float),
            df[ref_col].to_numpy(dtype=float),
        ),
    }


def _support_level(median_abs_rel_error_pct: float, pearson_corr: float) -> str:
    if np.isfinite(median_abs_rel_error_pct) and np.isfinite(pearson_corr):
        if median_abs_rel_error_pct <= 5.0 and pearson_corr >= 0.90:
            return "supported"
        if median_abs_rel_error_pct <= 10.0 and pearson_corr >= 0.80:
            return "partially supported"
    return "not supported"


def _overall_verdict(cadence_level: str, step_level: str) -> str:
    if cadence_level == "supported" and step_level == "supported":
        return "supported by current evidence"
    if {cadence_level, step_level} <= {"supported", "partially supported"}:
        return "partially supported"
    return "not supported"


def _evaluate_trial(
    trial_name: str,
    raw_csv: Path,
    gt_json: Path,
    bandpass_hz: Tuple[float, float],
    min_sep_sec: float,
) -> Dict[str, Any]:
    t, mag = _load_trial_signal(raw_csv)
    fs = _fs_from_t(t)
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

    anchor_vals = _value_from_times(pred_times)
    hs_vals = _value_from_times(hs_times)
    to_vals = _value_from_times(to_times)

    row: Dict[str, Any] = {
        "trial": trial_name,
        "anchor_n_events": anchor_vals["n_events"],
        "hs_n_events": hs_vals["n_events"],
        "to_n_events": to_vals["n_events"],
        "anchor_mean_interval_sec": anchor_vals["mean_interval_sec"],
        "anchor_cadence_spm": anchor_vals["cadence_spm"],
        "hs_mean_interval_sec": hs_vals["mean_interval_sec"],
        "hs_cadence_spm": hs_vals["cadence_spm"],
        "to_mean_interval_sec": to_vals["mean_interval_sec"],
        "to_cadence_spm": to_vals["cadence_spm"],
    }

    for ref_prefix, ref_vals in [("hs", hs_vals), ("to", to_vals)]:
        for value_name in ["mean_interval_sec", "cadence_spm"]:
            metrics = _error_metrics(anchor_vals[value_name], ref_vals[value_name])
            for mk, mv in metrics.items():
                row[f"{ref_prefix}_{value_name}_{mk}"] = mv
    return row


def _write_summary(
    out_dir: Path,
    hs_step: Dict[str, float],
    hs_cad: Dict[str, float],
    to_step: Dict[str, float],
    to_cad: Dict[str, float],
    hs_step_level: str,
    hs_cad_level: str,
    verdict: str,
    args: argparse.Namespace,
) -> None:
    lines: List[str] = []
    lines.append("# Candidate 1 Value Agreement Evaluation")
    lines.append("")
    lines.append("- candidate: `derivative_phase_magnitude` (raw)")
    lines.append(f"- ground_truth_dir: `{args.ground_truth_dir}`")
    lines.append("- primary reference: `all_hs_times_sec`")
    lines.append("- sensitivity reference: `all_to_times_sec`")
    lines.append(f"- bandpass_hz: `{float(args.band_low):.1f}-{float(args.band_high):.1f}`")
    lines.append(f"- min_sep_sec: `{float(args.min_sep_sec):.2f}`")
    lines.append("")
    lines.append("## Primary (HS reference)")
    lines.append("")
    lines.append("### Step interval agreement")
    lines.append(f"- median abs relative error: `{hs_step['median_abs_rel_error_pct']:.2f}%`")
    lines.append(f"- IQR abs relative error: `{hs_step['iqr_abs_rel_error_pct']:.2f}%`")
    lines.append(f"- mean signed error: `{hs_step['mean_signed_error']*1000:.1f} ms`")
    lines.append(f"- Pearson correlation: `{hs_step['pearson_corr']:.3f}`")
    lines.append(f"- support level: `{hs_step_level}`")
    lines.append("")
    lines.append("### Cadence agreement")
    lines.append(f"- median abs relative error: `{hs_cad['median_abs_rel_error_pct']:.2f}%`")
    lines.append(f"- IQR abs relative error: `{hs_cad['iqr_abs_rel_error_pct']:.2f}%`")
    lines.append(f"- mean signed error: `{hs_cad['mean_signed_error']:.2f} steps/min`")
    lines.append(f"- Pearson correlation: `{hs_cad['pearson_corr']:.3f}`")
    lines.append(f"- support level: `{hs_cad_level}`")
    lines.append("")
    lines.append(f"## Overall Layer 3 verdict")
    lines.append("")
    lines.append(f"- `{verdict}`")
    lines.append("")
    lines.append("## TO sensitivity")
    lines.append("")
    lines.append(f"- step interval median abs relative error: `{to_step['median_abs_rel_error_pct']:.2f}%`")
    lines.append(f"- cadence median abs relative error: `{to_cad['median_abs_rel_error_pct']:.2f}%`")
    lines.append(f"- step interval correlation: `{to_step['pearson_corr']:.3f}`")
    lines.append(f"- cadence correlation: `{to_cad['pearson_corr']:.3f}`")
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append("- Layer 3 is judged by downstream value agreement, not by direct HS/TO event equivalence.")
    lines.append("- HS is the primary step-level reference.")
    lines.append("- TO is retained as a sensitivity reference only.")
    lines.append("")
    lines.append("## Files")
    lines.append("")
    lines.append(f"- `{out_dir / 'per_trial_results.csv'}`")
    lines.append(f"- `{out_dir / 'aggregate_results.json'}`")
    lines.append(f"- `{out_dir / 'summary.md'}`")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate Candidate 1 downstream value agreement against public HS/TO ground truth."
    )
    p.add_argument(
        "--ground-truth-dir",
        default=str(REPO_ROOT / "data" / "public_datasets" / "clinical_gait" / "converted"),
    )
    p.add_argument(
        "--summary-csv",
        default=str(REPO_ROOT / "data" / "public_datasets" / "clinical_gait" / "converted" / "summary.csv"),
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
        Path(args.output_dir)
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / f"phase3_candidate1_value_agreement_eval_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    trials = _discover_trials(gt_dir)
    if not trials:
        raise FileNotFoundError(f"No trials found under {gt_dir}")

    bandpass_hz = (float(args.band_low), float(args.band_high))
    rows = [
        _evaluate_trial(name, raw_csv, gt_json, bandpass_hz, float(args.min_sep_sec))
        for name, raw_csv, gt_json in trials
    ]
    df = pd.DataFrame(rows).sort_values("trial").reset_index(drop=True)
    df.to_csv(out_dir / "per_trial_results.csv", index=False)

    hs_step = _aggregate_pair(df, "mean_interval_sec", "hs")
    hs_cad = _aggregate_pair(df, "cadence_spm", "hs")
    to_step = _aggregate_pair(df, "mean_interval_sec", "to")
    to_cad = _aggregate_pair(df, "cadence_spm", "to")

    hs_step_level = _support_level(hs_step["median_abs_rel_error_pct"], hs_step["pearson_corr"])
    hs_cad_level = _support_level(hs_cad["median_abs_rel_error_pct"], hs_cad["pearson_corr"])
    verdict = _overall_verdict(hs_cad_level, hs_step_level)

    aggregate = {
        "n_trials": int(len(df)),
        "primary_reference": "HS",
        "sensitivity_reference": "TO",
        "step_interval_hs": hs_step,
        "cadence_hs": hs_cad,
        "step_interval_to": to_step,
        "cadence_to": to_cad,
        "step_interval_hs_support": hs_step_level,
        "cadence_hs_support": hs_cad_level,
        "overall_layer3_verdict": verdict,
    }
    with open(out_dir / "aggregate_results.json", "w", encoding="utf-8") as f:
        json.dump(aggregate, f, indent=2)

    _write_summary(out_dir, hs_step, hs_cad, to_step, to_cad, hs_step_level, hs_cad_level, verdict, args)
    print(str(out_dir))


if __name__ == "__main__":
    main()
