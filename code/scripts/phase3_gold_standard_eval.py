#!/usr/bin/env python3
"""Evaluate refined Phase-3 event predictions against ground-truth HS/TO
annotations from the public Clinical Gait Signals Dataset (Voisard et al. 2025).

Usage:
    python scripts/phase3_gold_standard_eval.py \
        --refined-run results/phase3/phase3_refined_20250601_120000 \
        --ground-truth-dir data/public_datasets/clinical_gait/converted \
        --max-match-sec 0.15

This answers the key research question:
    "How close are our unsupervised proxy-detected events to
     physiological gait events (heel-strike / toe-off)?"

This is the independent validation that internal metrics (template
correlation, IPI monotonicity) cannot provide.
"""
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _match_events(
    pred_times: np.ndarray,
    gt_times: np.ndarray,
    max_match_sec: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Optimal (Hungarian) matching of predicted events to ground truth.

    Builds a cost matrix of absolute time differences between all
    pred-GT pairs, then uses ``scipy.optimize.linear_sum_assignment``
    to find the minimum-cost one-to-one assignment.  Pairs whose cost
    exceeds *max_match_sec* are rejected (counted as FP / FN).

    Falls back to greedy matching if scipy is unavailable.

    Returns
    -------
    matched_errors : array of absolute errors for true-positive matches (sec)
    n_fp : number of false-positive predictions (no nearby GT event)
    n_fn : number of false-negative GT events (missed by predictions)
    """
    if len(pred_times) == 0 and len(gt_times) == 0:
        return np.array([], dtype=float), np.array(0), np.array(0)
    if len(pred_times) == 0:
        return np.array([], dtype=float), np.array(0), np.array(len(gt_times))
    if len(gt_times) == 0:
        return np.array([], dtype=float), np.array(len(pred_times)), np.array(0)

    pred = np.sort(np.asarray(pred_times, dtype=float))
    gt = np.sort(np.asarray(gt_times, dtype=float))

    # Build cost matrix: |pred_i - gt_j|
    cost = np.abs(pred[:, np.newaxis] - gt[np.newaxis, :])  # (P, G)

    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore
        row_idx, col_idx = linear_sum_assignment(cost)
    except ImportError:
        # Fallback: greedy matching (order-dependent but functional)
        row_idx, col_idx = _greedy_match(cost)

    matched_errors: List[float] = []
    pred_matched = set()
    gt_matched = set()

    for ri, ci in zip(row_idx, col_idx):
        if cost[ri, ci] <= max_match_sec:
            matched_errors.append(float(cost[ri, ci]))
            pred_matched.add(int(ri))
            gt_matched.add(int(ci))

    fp_count = len(pred) - len(pred_matched)
    fn_count = len(gt) - len(gt_matched)
    return np.array(matched_errors, dtype=float), np.array(fp_count), np.array(fn_count)


def _greedy_match(
    cost: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Greedy fallback: iteratively pick the smallest cost pair."""
    P, G = cost.shape
    used_p = np.zeros(P, dtype=bool)
    used_g = np.zeros(G, dtype=bool)
    rows: List[int] = []
    cols: List[int] = []
    flat = np.argsort(cost.ravel())
    for idx in flat:
        ri, ci = divmod(int(idx), G)
        if used_p[ri] or used_g[ci]:
            continue
        rows.append(ri)
        cols.append(ci)
        used_p[ri] = True
        used_g[ci] = True
        if len(rows) >= min(P, G):
            break
    return np.array(rows, dtype=int), np.array(cols, dtype=int)


def _precision_recall_f1(
    tp: int, fp: int, fn: int
) -> Tuple[float, float, float]:
    precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else float("nan")
    recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else float("nan")
    if precision + recall > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = float("nan")
    return precision, recall, f1


def _compute_metrics(
    matched_errors: np.ndarray, n_fp: int, n_fn: int
) -> Dict[str, float]:
    tp = len(matched_errors)
    precision, recall, f1 = _precision_recall_f1(tp, n_fp, n_fn)
    mae = float(np.mean(matched_errors)) if tp > 0 else float("nan")
    median_ae = float(np.median(matched_errors)) if tp > 0 else float("nan")
    return {
        "tp": tp,
        "fp": n_fp,
        "fn": n_fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mae_sec": mae,
        "median_ae_sec": median_ae,
    }


# ---------------------------------------------------------------------------
# Trial-level directory linkage
# ---------------------------------------------------------------------------


def _trial_name_from_per_dataset_dir(per_ds_name: str) -> str:
    """Convert a per_dataset dir name back to the ground-truth trial name.

    The refinement script replaces '/' with '__' in the dataset path.
    E.g. ``HS_1_HS_1_1__Data 1`` → ``HS_1_HS_1_1`` (strip the ``__Data *``
    suffix that corresponds to the phyphox subdirectory).
    """
    # Strip trailing ``__Data *`` (one or more digits) if present
    parts = per_ds_name.split("__")
    # Walk from the end: if last part matches "Data N", drop it
    while parts and parts[-1].startswith("Data "):
        parts = parts[:-1]
    return "__".join(parts) if parts else per_ds_name


def _discover_pairs(
    refined_run: Path,
    gt_dir: Path,
) -> List[Tuple[str, Path, Path]]:
    """Return (trial_name, events_csv, ground_truth_json) triples."""
    per_ds = refined_run / "per_dataset"
    if not per_ds.is_dir():
        raise FileNotFoundError(
            f"No per_dataset/ directory found in {refined_run}"
        )

    pairs: List[Tuple[str, Path, Path]] = []
    for ds_dir in sorted(per_ds.iterdir()):
        if not ds_dir.is_dir():
            continue
        events_csv = ds_dir / "events.csv"
        if not events_csv.is_file():
            continue

        trial_name = _trial_name_from_per_dataset_dir(ds_dir.name)

        # Try to find ground truth
        gt_json = gt_dir / trial_name / "ground_truth.json"
        if not gt_json.is_file():
            # Also try the raw dir name (in case no __Data suffix was used)
            gt_json = gt_dir / ds_dir.name / "ground_truth.json"
        if not gt_json.is_file():
            continue

        pairs.append((trial_name, events_csv, gt_json))

    return pairs


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _evaluate_trial(
    trial_name: str,
    events_csv: Path,
    gt_json: Path,
    max_match_sec: float,
) -> Dict[str, Any]:
    """Evaluate a single trial's predicted events against ground truth."""
    # --- Load predicted events ---
    try:
        ev_df = pd.read_csv(events_csv)
    except Exception as exc:
        print(f"  WARN: Cannot read {events_csv}: {exc}")
        return {"trial": trial_name, "status": "error_pred"}

    pred_times = ev_df["event_time_sec"].to_numpy(dtype=float) if "event_time_sec" in ev_df.columns else np.array([], dtype=float)

    # --- Load ground truth ---
    try:
        with open(gt_json, "r", encoding="utf-8") as f:
            gt = json.load(f)
    except Exception as exc:
        print(f"  WARN: Cannot read {gt_json}: {exc}")
        return {"trial": trial_name, "status": "error_gt"}

    hs_times = np.array(gt.get("all_hs_times_sec", []), dtype=float)
    to_times = np.array(gt.get("all_to_times_sec", []), dtype=float)
    fs = float(gt.get("sampling_rate_hz", 100.0))

    row: Dict[str, Any] = {
        "trial": trial_name,
        "status": "ok",
        "n_pred": len(pred_times),
        "n_gt_hs": len(hs_times),
        "n_gt_to": len(to_times),
        "sampling_rate_hz": fs,
    }

    # --- Match against HS ---
    hs_errors, hs_fp, hs_fn = _match_events(pred_times, hs_times, max_match_sec)
    hs_metrics = _compute_metrics(hs_errors, int(hs_fp), int(hs_fn))
    for k, v in hs_metrics.items():
        row[f"hs_{k}"] = v

    # --- Match against TO ---
    to_errors, to_fp, to_fn = _match_events(pred_times, to_times, max_match_sec)
    to_metrics = _compute_metrics(to_errors, int(to_fp), int(to_fn))
    for k, v in to_metrics.items():
        row[f"to_{k}"] = v

    # --- Best-fit: match against combined HS + TO ---
    combined_gt = np.sort(np.concatenate([hs_times, to_times]))
    bf_errors, bf_fp, bf_fn = _match_events(pred_times, combined_gt, max_match_sec)
    bf_metrics = _compute_metrics(bf_errors, int(bf_fp), int(bf_fn))
    for k, v in bf_metrics.items():
        row[f"best_{k}"] = v

    # --- Per-pred nearest GT (precision-oriented; does not require 1-to-1 matching) ---
    if len(pred_times) and len(combined_gt):
        pred = np.sort(np.asarray(pred_times, dtype=float))
        gt = np.sort(np.asarray(combined_gt, dtype=float))
        # For each prediction, distance to nearest GT event (many-to-one allowed).
        nearest = np.min(np.abs(pred[:, None] - gt[None, :]), axis=1).astype(float)
        row["nearest_gt_mae_sec"] = float(np.mean(nearest)) if nearest.size else float("nan")
        row["nearest_gt_median_ae_sec"] = float(np.median(nearest)) if nearest.size else float("nan")
        row["nearest_gt_p90_ae_sec"] = float(np.percentile(nearest, 90)) if nearest.size else float("nan")
        row["nearest_gt_p95_ae_sec"] = float(np.percentile(nearest, 95)) if nearest.size else float("nan")
    else:
        row["nearest_gt_mae_sec"] = float("nan")
        row["nearest_gt_median_ae_sec"] = float("nan")
        row["nearest_gt_p90_ae_sec"] = float("nan")
        row["nearest_gt_p95_ae_sec"] = float("nan")

    return row


def _load_trial_arrays(
    events_csv: Path,
    gt_json: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load (pred_times, hs_times, to_times) arrays for sensitivity sweeps."""
    ev_df = pd.read_csv(events_csv)
    pred_times = (
        ev_df["event_time_sec"].to_numpy(dtype=float)
        if "event_time_sec" in ev_df.columns
        else np.array([], dtype=float)
    )

    with open(gt_json, "r", encoding="utf-8") as f:
        gt = json.load(f)

    hs_times = np.array(gt.get("all_hs_times_sec", []), dtype=float)
    to_times = np.array(gt.get("all_to_times_sec", []), dtype=float)
    return pred_times, hs_times, to_times


def _evaluate_trial_arrays(
    trial_name: str,
    pred_times: np.ndarray,
    hs_times: np.ndarray,
    to_times: np.ndarray,
    max_match_sec: float,
) -> Dict[str, Any]:
    """Evaluate a single trial using already-loaded arrays (no file IO)."""
    combined_gt = np.sort(np.concatenate([hs_times, to_times]).astype(float))

    row: Dict[str, Any] = {
        "trial": trial_name,
        "status": "ok",
        "n_pred": int(len(pred_times)),
        "n_gt_hs": int(len(hs_times)),
        "n_gt_to": int(len(to_times)),
    }

    hs_errors, hs_fp, hs_fn = _match_events(pred_times, hs_times, max_match_sec)
    hs_metrics = _compute_metrics(hs_errors, int(hs_fp), int(hs_fn))
    for k, v in hs_metrics.items():
        row[f"hs_{k}"] = v

    to_errors, to_fp, to_fn = _match_events(pred_times, to_times, max_match_sec)
    to_metrics = _compute_metrics(to_errors, int(to_fp), int(to_fn))
    for k, v in to_metrics.items():
        row[f"to_{k}"] = v

    bf_errors, bf_fp, bf_fn = _match_events(pred_times, combined_gt, max_match_sec)
    bf_metrics = _compute_metrics(bf_errors, int(bf_fp), int(bf_fn))
    for k, v in bf_metrics.items():
        row[f"best_{k}"] = v

    # Per-pred nearest GT (many-to-one); precision-oriented timing distribution.
    if len(pred_times) and len(combined_gt):
        pred = np.sort(np.asarray(pred_times, dtype=float))
        gt = np.sort(np.asarray(combined_gt, dtype=float))
        nearest = np.min(np.abs(pred[:, None] - gt[None, :]), axis=1).astype(float)
        row["nearest_gt_mae_sec"] = float(np.mean(nearest)) if nearest.size else float("nan")
        row["nearest_gt_median_ae_sec"] = float(np.median(nearest)) if nearest.size else float("nan")
        row["nearest_gt_p90_ae_sec"] = float(np.percentile(nearest, 90)) if nearest.size else float("nan")
        row["nearest_gt_p95_ae_sec"] = float(np.percentile(nearest, 95)) if nearest.size else float("nan")
    else:
        row["nearest_gt_mae_sec"] = float("nan")
        row["nearest_gt_median_ae_sec"] = float("nan")
        row["nearest_gt_p90_ae_sec"] = float("nan")
        row["nearest_gt_p95_ae_sec"] = float("nan")

    return row


def _write_sensitivity(
    output_dir: Path,
    trial_data: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    tolerances: List[float],
) -> None:
    """Write max_match_sec sensitivity analysis to sensitivity.csv / sensitivity.md."""
    sens_rows: List[Dict[str, Any]] = []

    md_rows: List[Dict[str, str]] = []
    for tol in tolerances:
        rows = [_evaluate_trial_arrays(n, p, hs, to, max_match_sec=float(tol)) for (n, p, hs, to) in trial_data]
        agg = _aggregate(rows)
        sens_rows.append({"max_match_sec": float(tol), **{k: v for k, v in agg.items() if k != "n_trials"}})

        def _cell(key: str, unit: str = "") -> str:
            m = agg.get(f"{key}_mean")
            s = agg.get(f"{key}_std")
            if m is None or s is None:
                return "N/A"
            if unit == "ms":
                return f"{float(m)*1000:.1f}±{float(s)*1000:.1f}"
            return f"{float(m):.4f}±{float(s):.4f}"

        md_rows.append(
            {
                "max_match_sec": f"{float(tol):.3f}",
                "hs_mae_ms": _cell("hs_mae_sec", unit="ms"),
                "hs_precision": _cell("hs_precision"),
                "hs_recall": _cell("hs_recall"),
                "to_mae_ms": _cell("to_mae_sec", unit="ms"),
                "to_precision": _cell("to_precision"),
                "to_recall": _cell("to_recall"),
                "best_mae_ms": _cell("best_mae_sec", unit="ms"),
                "best_precision": _cell("best_precision"),
            }
        )

    pd.DataFrame(sens_rows).to_csv(output_dir / "sensitivity.csv", index=False)

    md_df = pd.DataFrame(md_rows)[
        [
            "max_match_sec",
            "hs_mae_ms",
            "hs_precision",
            "hs_recall",
            "to_mae_ms",
            "to_precision",
            "to_recall",
            "best_mae_ms",
            "best_precision",
        ]
    ]

    lines: List[str] = []
    lines.append("# Gold-eval sensitivity (max_match_sec)")
    lines.append("")
    lines.append("This report sweeps the Hungarian matching tolerance `max_match_sec` and shows how metrics change.")
    lines.append("")
    lines.append("Notes:")
    lines.append("- HS/TO recall/F1 are meaningful (one-to-one match against a single event type).")
    lines.append("- Best-fit recall/F1 against HS+TO is not used as a main metric for the one-per-step proxy task; track best-fit MAE/Precision instead.")
    lines.append("")
    lines.append("| " + " | ".join(md_df.columns) + " |")
    lines.append("|" + "|".join(["---"] * len(md_df.columns)) + "|")
    for _, r in md_df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in md_df.columns) + " |")
    lines.append("")
    lines.append("## Artifacts")
    lines.append(f"- `{output_dir / 'sensitivity.csv'}`")
    lines.append(f"- `{output_dir / 'sensitivity.md'}`")
    (output_dir / "sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute aggregate mean/std across all trials for numeric metrics."""
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    if not ok_rows:
        return {"n_trials": 0, "message": "No successful trials to aggregate."}

    # Collect all numeric keys (skip 'trial', 'status')
    numeric_keys = [
        k for k in ok_rows[0]
        if k not in ("trial", "status") and isinstance(ok_rows[0][k], (int, float))
    ]

    agg: Dict[str, Any] = {"n_trials": len(ok_rows)}
    for key in numeric_keys:
        vals = [float(r[key]) for r in ok_rows if key in r]
        finite = [v for v in vals if np.isfinite(v)]
        if finite:
            agg[f"{key}_mean"] = float(np.mean(finite))
            agg[f"{key}_std"] = float(np.std(finite))
        else:
            agg[f"{key}_mean"] = None
            agg[f"{key}_std"] = None

    return agg


def _write_readme(
    output_dir: Path,
    args: argparse.Namespace,
    n_trials: int,
    agg: Dict[str, Any],
) -> None:
    """Write a human-readable README summarising the evaluation."""
    lines = [
        "# Phase 3 – Gold-Standard Evaluation",
        "",
        "Evaluation of unsupervised proxy-detected events against",
        "ground-truth heel-strike (HS) and toe-off (TO) annotations from the",
        "Clinical Gait Signals Dataset (Voisard et al. 2025).",
        "",
        "## Parameters",
        "",
        f"- **Refined run:** `{args.refined_run}`",
        f"- **Ground-truth dir:** `{args.ground_truth_dir}`",
        f"- **Max match tolerance:** {args.max_match_sec:.3f} s",
        f"- **Trials evaluated:** {n_trials}",
        "",
        "## Artefacts",
        "",
        "| File | Description |",
        "|------|-------------|",
        "| `per_trial_results.csv` | One row per trial with HS/TO/best-fit metrics |",
        "| `aggregate_results.json` | Mean ± std across all trials |",
        "| `README.md` | This file |",
        "",
    ]

    # Interpretation section
    lines.append("## Aggregate Results (across trials)")
    lines.append("")

    def _fmt(key: str, label: str, unit: str = "") -> str:
        m = agg.get(f"{key}_mean")
        s = agg.get(f"{key}_std")
        if m is None:
            return f"- **{label}:** N/A"
        unit_str = f" {unit}" if unit else ""
        if s is not None:
            return f"- **{label}:** {m:.4f} ± {s:.4f}{unit_str}"
        return f"- **{label}:** {m:.4f}{unit_str}"

    lines.append("### Heel-Strike (HS) matching")
    lines.append("")
    lines.append(_fmt("hs_mae_sec", "MAE", "s"))
    lines.append(_fmt("hs_median_ae_sec", "Median AE", "s"))
    lines.append(_fmt("hs_precision", "Precision"))
    lines.append(_fmt("hs_recall", "Recall"))
    lines.append(_fmt("hs_f1", "F1"))
    lines.append("")

    lines.append("### Toe-Off (TO) matching")
    lines.append("")
    lines.append(_fmt("to_mae_sec", "MAE", "s"))
    lines.append(_fmt("to_median_ae_sec", "Median AE", "s"))
    lines.append(_fmt("to_precision", "Precision"))
    lines.append(_fmt("to_recall", "Recall"))
    lines.append(_fmt("to_f1", "F1"))
    lines.append("")

    lines.append("### Best-fit (HS + TO combined)")
    lines.append("")
    lines.append(_fmt("best_mae_sec", "MAE", "s"))
    lines.append(_fmt("best_median_ae_sec", "Median AE", "s"))
    lines.append(_fmt("best_precision", "Precision"))
    lines.append("")

    lines.append("### Per-pred nearest GT (HS + TO; many-to-one)")
    lines.append("")
    lines.append(_fmt("nearest_gt_mae_sec", "MAE", "s"))
    lines.append(_fmt("nearest_gt_median_ae_sec", "Median AE", "s"))
    lines.append(_fmt("nearest_gt_p90_ae_sec", "P90 AE", "s"))
    lines.append(_fmt("nearest_gt_p95_ae_sec", "P95 AE", "s"))
    lines.append("")

    lines.extend([
        "## Interpretation",
        "",
        "- **Best-fit** matching uses 1-to-1 assignment against the combined HS+TO",
        "  event list. Because our proxy is designed as a *one-per-step anchor*,",
        "  recall/F1 against HS+TO (two events per step) is not directly interpretable.",
        "  We report best-fit MAE/Median AE and Precision as conservative alignment",
        "  evidence, and use the per-pred nearest-GT distances for a precision-oriented",
        "  timing distribution.",
        "- **HS-specific** metrics reveal whether our events preferentially align",
        "  with heel-strikes (which produce the largest accelerometer impulse).",
        "- If HS recall >> TO recall, our proxy is primarily detecting",
        "  heel-strikes, consistent with the dominant accelerometer peak pattern.",
        "",
    ])

    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Evaluate Phase-3 refined events against ground-truth HS/TO "
            "annotations from the public Clinical Gait Signals Dataset."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--refined-run",
        required=True,
        help="Path to refined output dir (must contain per_dataset/).",
    )
    p.add_argument(
        "--ground-truth-dir",
        default=str(
            REPO_ROOT / "data" / "public_datasets" / "clinical_gait" / "converted"
        ),
        help=(
            "Path to converted public dataset dir with ground_truth.json files "
            "(default: data/public_datasets/clinical_gait/converted)."
        ),
    )
    p.add_argument(
        "--max-match-sec",
        type=float,
        default=0.15,
        help="Max time difference (s) for a pred→GT match (default: 0.15).",
    )
    p.add_argument(
        "--no-sensitivity",
        action="store_true",
        help="Skip writing max_match_sec sensitivity sweep (default: write 0.05/0.10/0.15).",
    )
    p.add_argument(
        "--sensitivity-max-match-sec",
        default="0.05,0.10,0.15",
        help="Comma-separated list of tolerances for sensitivity report (default: 0.05,0.10,0.15).",
    )
    p.add_argument(
        "--output-dir",
        default="",
        help=(
            "Output directory "
            "(default: results/phase3/phase3_gold_eval_<timestamp>)."
        ),
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = _parse_args()

    refined_run = Path(args.refined_run).expanduser().resolve()
    gt_dir = Path(args.ground_truth_dir).expanduser().resolve()
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / f"phase3_gold_eval_{_now_tag()}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Refined run : {refined_run}")
    print(f"Ground truth: {gt_dir}")
    print(f"Max match   : {args.max_match_sec:.3f} s")
    print(f"Output      : {output_dir}")
    print()

    # --- Discover matching trial pairs ---
    pairs = _discover_pairs(refined_run, gt_dir)
    if not pairs:
        print(
            "ERROR: No matching trial pairs found between refined run and "
            "ground-truth directory.",
            file=sys.stderr,
        )
        print(
            f"  Refined per_dataset: {refined_run / 'per_dataset'}",
            file=sys.stderr,
        )
        print(f"  Ground-truth dir  : {gt_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(pairs)} trial(s) with both predictions and ground truth.\n")

    trial_data: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for trial_name, events_csv, gt_json in pairs:
        try:
            pred_times, hs_times, to_times = _load_trial_arrays(events_csv, gt_json)
        except Exception:
            continue
        trial_data.append((trial_name, pred_times, hs_times, to_times))

    # --- Evaluate each trial ---
    rows: List[Dict[str, Any]] = []
    for trial_name, events_csv, gt_json in pairs:
        print(f"  Evaluating {trial_name} ...")
        row = _evaluate_trial(trial_name, events_csv, gt_json, args.max_match_sec)
        rows.append(row)

        if row.get("status") == "ok":
            bf_f1 = row.get("best_f1", float("nan"))
            bf_mae = row.get("best_mae_sec", float("nan"))
            hs_f1 = row.get("hs_f1", float("nan"))
            print(
                f"    best-fit F1={bf_f1:.3f}  MAE={bf_mae*1000:.1f}ms  |  "
                f"HS F1={hs_f1:.3f}  |  "
                f"pred={row['n_pred']}  gt_hs={row['n_gt_hs']}  gt_to={row['n_gt_to']}"
            )
        else:
            print(f"    status={row.get('status')}")

    # --- Per-trial CSV ---
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "per_trial_results.csv", index=False)

    # --- Aggregate ---
    agg = _aggregate(rows)
    with open(output_dir / "aggregate_results.json", "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2, default=str)

    # --- README ---
    n_ok = sum(1 for r in rows if r.get("status") == "ok")
    _write_readme(output_dir, args, n_ok, agg)

    # --- Sensitivity sweep ---
    if not bool(args.no_sensitivity) and trial_data:
        try:
            tolerances = [float(x.strip()) for x in str(args.sensitivity_max_match_sec).split(",") if x.strip()]
        except Exception as exc:
            raise ValueError(f"Invalid --sensitivity-max-match-sec: {args.sensitivity_max_match_sec}") from exc
        tolerances = sorted(set(tolerances))
        _write_sensitivity(output_dir, trial_data, tolerances)

    # --- Summary to stdout ---
    print(f"\n{'='*60}")
    print(f"Gold-standard evaluation complete  ({n_ok}/{len(rows)} trials OK)")
    print(f"{'='*60}")
    if n_ok > 0:
        print("\nAggregate results:")
        for prefix, label in [("best", "Best-fit"), ("hs", "HS"), ("to", "TO")]:
            mae_m = agg.get(f"{prefix}_mae_sec_mean")
            f1_m = agg.get(f"{prefix}_f1_mean")
            prec_m = agg.get(f"{prefix}_precision_mean")
            rec_m = agg.get(f"{prefix}_recall_mean")
            if mae_m is not None and f1_m is not None:
                print(
                    f"  {label:9s}  MAE={mae_m*1000:6.1f}ms  "
                    f"F1={f1_m:.3f}  P={prec_m:.3f}  R={rec_m:.3f}"
                )
            else:
                print(f"  {label:9s}  (no data)")
    print(f"\nOutputs: {output_dir}")


if __name__ == "__main__":
    main()
