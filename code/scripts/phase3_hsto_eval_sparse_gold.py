#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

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


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_times(events_csv: Path, time_col: str = "event_time_sec") -> np.ndarray:
    if not events_csv.exists():
        return np.array([], dtype=float)
    df = pd.read_csv(events_csv)
    if time_col not in df.columns:
        return np.array([], dtype=float)
    t = df[time_col].to_numpy(dtype=float)
    t = t[np.isfinite(t)]
    return np.sort(t)


def _match_events(
    truth: np.ndarray,
    pred: np.ndarray,
    tol: float,
) -> Tuple[int, int, int, np.ndarray, np.ndarray]:
    """
    Simple 1-1 matching:
    - each truth can match at most one pred
    - each pred can match at most one truth
    match if |pred - truth| <= tol
    greedy by nearest time in sorted order
    """
    truth = np.sort(truth.astype(float))
    pred = np.sort(pred.astype(float))
    used_pred = np.zeros(len(pred), dtype=bool)
    matches_truth: List[float] = []
    matches_pred: List[float] = []
    for t in truth:
        if pred.size == 0:
            continue
        # candidate indices within tol (binary search window)
        lo = int(np.searchsorted(pred, t - tol, side="left"))
        hi = int(np.searchsorted(pred, t + tol, side="right"))
        if hi <= lo:
            continue
        # choose unused pred closest to t
        best_i: Optional[int] = None
        best_abs = float("inf")
        for i in range(lo, hi):
            if used_pred[i]:
                continue
            d = float(abs(pred[i] - t))
            if d < best_abs:
                best_abs = d
                best_i = i
        if best_i is None:
            continue
        used_pred[best_i] = True
        matches_truth.append(float(t))
        matches_pred.append(float(pred[best_i]))
    tp = len(matches_truth)
    fn = int(len(truth) - tp)
    fp = int(len(pred) - tp)
    return tp, fp, fn, np.asarray(matches_truth, dtype=float), np.asarray(matches_pred, dtype=float)


def _summary_errors(matched_truth: np.ndarray, matched_pred: np.ndarray) -> Dict[str, float]:
    if matched_truth.size == 0 or matched_pred.size == 0:
        return {
            "n_matched": 0.0,
            "mean_signed": float("nan"),
            "median_signed": float("nan"),
            "median_abs": float("nan"),
            "p95_abs": float("nan"),
        }
    err = matched_pred - matched_truth
    abs_err = np.abs(err)
    return {
        "n_matched": float(len(err)),
        "mean_signed": float(np.mean(err)),
        "median_signed": float(np.median(err)),
        "median_abs": float(np.median(abs_err)),
        "p95_abs": float(np.quantile(abs_err, 0.95)),
    }


def _f1(tp: int, fp: int, fn: int) -> float:
    if tp <= 0:
        return 0.0
    return float((2 * tp) / (2 * tp + fp + fn))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate sparse HS/TO labels against teacher/student event times.")
    p.add_argument("--packets-dir", required=True, help="Output dir from phase3_hsto_make_labeling_packets.py")
    p.add_argument("--tol-sec", type=float, default=0.08, help="Match tolerance (sec). Default 0.08 (80ms).")
    p.add_argument(
        "--out",
        default="",
        help="Default: results/phase3/phase3_hsto_sparse_eval_<tag>/summary.md",
    )
    p.add_argument(
        "--use-student",
        action="store_true",
        help="Evaluate student_peaks.csv in each packet (default).",
    )
    p.add_argument(
        "--use-teacher",
        action="store_true",
        help="Evaluate teacher_events.csv in each packet.",
    )
    p.add_argument(
        "--extra-source-name",
        default="",
        help="Optional extra source name to evaluate (e.g. candidate1_raw).",
    )
    p.add_argument(
        "--extra-source-file",
        default="",
        help="Optional extra events CSV inside each packet directory (e.g. candidate1_raw.csv).",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    packets_dir = Path(args.packets_dir)
    if not packets_dir.exists():
        raise FileNotFoundError(str(packets_dir))

    out_path = (
        Path(args.out)
        if args.out
        else (REPO_ROOT / "results" / "phase3" / f"phase3_hsto_sparse_eval_{_now_tag()}" / "summary.md")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    eval_sources: List[Tuple[str, str]] = []
    if args.use_student or (not args.use_student and not args.use_teacher):
        eval_sources.append(("student", "student_peaks.csv"))
    if args.use_teacher:
        eval_sources.append(("teacher", "teacher_events.csv"))
    if str(args.extra_source_name).strip() and str(args.extra_source_file).strip():
        eval_sources.append((str(args.extra_source_name).strip(), str(args.extra_source_file).strip()))

    # iterate packets
    packets_root = packets_dir / "packets"
    packet_dirs = sorted([p for p in packets_root.iterdir() if p.is_dir()])
    if not packet_dirs:
        raise FileNotFoundError(f"No packets found under {packets_root}")

    all_rows: List[Dict[str, object]] = []

    for pkt in packet_dirs:
        labels_csv = pkt / "labels.csv"
        if not labels_csv.exists():
            continue
        labels_df = pd.read_csv(labels_csv)
        if labels_df.empty:
            continue
        if "event_time_sec" not in labels_df.columns:
            continue
        if "label" not in labels_df.columns:
            labels_df["label"] = "UNK"
        labels_df = labels_df.dropna(subset=["event_time_sec"])
        labels_df["event_time_sec"] = labels_df["event_time_sec"].astype(float)
        labels_df["label"] = labels_df["label"].astype(str)

        for src_name, src_file in eval_sources:
            pred_times = _load_times(pkt / src_file, time_col="event_time_sec")
            for label_name, g in labels_df.groupby("label"):
                truth_times = g["event_time_sec"].to_numpy(dtype=float)
                truth_times = truth_times[np.isfinite(truth_times)]
                if truth_times.size == 0:
                    continue
                tp, fp, fn, mt, mp = _match_events(truth_times, pred_times, float(args.tol_sec))
                errs = _summary_errors(mt, mp)
                all_rows.append(
                    {
                        "segment_id": pkt.name,
                        "source": src_name,
                        "label": label_name,
                        "tol_sec": float(args.tol_sec),
                        "n_truth": int(len(truth_times)),
                        "n_pred": int(len(pred_times)),
                        "tp": int(tp),
                        "fp": int(fp),
                        "fn": int(fn),
                        "f1": _f1(tp, fp, fn),
                        **errs,
                    }
                )

    if not all_rows:
        out_path.write_text("No labeled events found (labels.csv empty).\n", encoding="utf-8")
        print(str(out_path))
        return

    df = pd.DataFrame(all_rows)
    df.to_csv(out_path.parent / "per_segment_metrics.csv", index=False)

    # aggregate by (source,label)
    agg_rows: List[Dict[str, object]] = []
    for (src, lab), g in df.groupby(["source", "label"]):
        # pool matched errors (approx): weighted by matched count
        n_truth = int(g["n_truth"].sum())
        n_pred = int(g["n_pred"].sum())
        tp = int(g["tp"].sum())
        fp = int(g["fp"].sum())
        fn = int(g["fn"].sum())
        # for medians we approximate by taking median of per-segment medians; fine for small set
        agg_rows.append(
            {
                "source": src,
                "label": lab,
                "tol_sec": float(args.tol_sec),
                "n_truth": n_truth,
                "n_pred": n_pred,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "f1": _f1(tp, fp, fn),
                "median_abs_sec": float(np.nanmedian(g["median_abs"])),
                "p95_abs_sec": float(np.nanmedian(g["p95_abs"])),
                "median_signed_sec": float(np.nanmedian(g["median_signed"])),
                "mean_signed_sec": float(np.nanmean(g["mean_signed"])),
            }
        )

    agg_df = pd.DataFrame(agg_rows).sort_values(["source", "label"]).reset_index(drop=True)
    agg_df.to_csv(out_path.parent / "summary_table.csv", index=False)

    # write markdown
    lines: List[str] = []
    lines.append("# Phase3 Sparse HS/TO Validation (Summary)")
    lines.append("")
    lines.append(f"- packets_dir: `{packets_dir}`")
    lines.append(f"- tol_sec: `{float(args.tol_sec)}`")
    lines.append("")
    lines.append("## Summary table (median over segments)")
    lines.append("")
    lines.append("| source | label | n_truth | n_pred | tp | fp | fn | f1 | median_abs_sec | p95_abs_sec | median_signed_sec | mean_signed_sec |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in agg_df.iterrows():
        lines.append(
            "| {source} | {label} | {n_truth} | {n_pred} | {tp} | {fp} | {fn} | {f1:.3f} | {median_abs_sec:.3f} | {p95_abs_sec:.3f} | {median_signed_sec:.3f} | {mean_signed_sec:.3f} |".format(
                source=r["source"],
                label=r["label"],
                n_truth=int(r["n_truth"]),
                n_pred=int(r["n_pred"]),
                tp=int(r["tp"]),
                fp=int(r["fp"]),
                fn=int(r["fn"]),
                f1=float(r["f1"]),
                median_abs_sec=float(r["median_abs_sec"]),
                p95_abs_sec=float(r["p95_abs_sec"]),
                median_signed_sec=float(r["median_signed_sec"]),
                mean_signed_sec=float(r["mean_signed_sec"]),
            )
        )
    lines.append("")
    lines.append("## Files")
    lines.append(f"- `{out_path.parent / 'per_segment_metrics.csv'}`")
    lines.append(f"- `{out_path.parent / 'summary_table.csv'}`")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(str(out_path))


if __name__ == "__main__":
    main()
