#!/usr/bin/env python3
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


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _metrics(tp: int, fp: int, fn: int, tn: int) -> Dict[str, float]:
    eps = 1e-12
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    f1 = 2 * prec * rec / (prec + rec + eps)
    acc = (tp + tn) / (tp + tn + fp + fn + eps)
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "acc": float(acc)}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Scan bag-gate thresholds using per-step prediction probabilities. "
            "This is designed for a conservative deployment gate: only declare 'bag' when confident."
        )
    )
    p.add_argument("--step-predictions", required=True, help="CSV from phase3_placement_classifier_logreg.py")
    p.add_argument("--bag-prob-col", default="p_bag", help="Probability column to treat as P(bag).")
    p.add_argument("--true-col", default="placement_true", help="Ground-truth placement column.")
    p.add_argument("--bag-label", default="bag", help="Value in true-col that represents bag.")
    p.add_argument("--split-col", default="", help="Optional filter: only evaluate rows where split-col == split-val.")
    p.add_argument("--split-val", default="test", help="Value to match for split-col filtering.")
    p.add_argument("--thresholds", default="", help="Comma-separated thresholds. Default: 0.50..0.95 step 0.05 plus 0.99")
    p.add_argument("--output-dir", default="", help="Default: results/phase3/phase3_bag_gate_scan_<tag>")
    return p.parse_args()


def _default_thresholds() -> List[float]:
    out = [round(x, 2) for x in np.arange(0.50, 1.00, 0.05).tolist()]
    out.append(0.99)
    return out


def main() -> None:
    args = _parse_args()
    df = pd.read_csv(Path(args.step_predictions).expanduser().resolve())
    if args.split_col:
        df = df[df[str(args.split_col)] == str(args.split_val)].copy()

    prob_col = str(args.bag_prob_col)
    if prob_col not in df.columns:
        raise ValueError(f"Missing bag prob column: {prob_col}")

    true_col = str(args.true_col)
    if true_col not in df.columns:
        raise ValueError(f"Missing true label column: {true_col}")

    y_true = (df[true_col].astype(str) == str(args.bag_label)).to_numpy().astype(int)
    p_bag = df[prob_col].to_numpy().astype(float)

    thresholds = _default_thresholds()
    if str(args.thresholds).strip():
        thresholds = [float(x.strip()) for x in str(args.thresholds).split(",") if x.strip()]

    rows: List[Dict[str, Any]] = []
    for thr in thresholds:
        y_pred = (p_bag >= float(thr)).astype(int)
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        m = _metrics(tp, fp, fn, tn)
        rows.append(
            {
                "threshold": float(thr),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                **m,
            }
        )

    out_root = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "results" / f"phase3_bag_gate_scan_{_now_tag()}")
    out_root.mkdir(parents=True, exist_ok=True)

    out_df = pd.DataFrame(rows).sort_values("threshold")
    out_df.to_csv(out_root / "threshold_scan.csv", index=False)

    best_f1 = out_df.sort_values("f1", ascending=False).head(1).to_dict(orient="records")[0]
    best_prec = out_df.sort_values("precision", ascending=False).head(1).to_dict(orient="records")[0]

    result = {
        "step_predictions": str(Path(args.step_predictions).expanduser().resolve()),
        "bag_prob_col": prob_col,
        "n_rows": int(len(df)),
        "best_by_f1": best_f1,
        "best_by_precision": best_prec,
    }
    (out_root / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    lines: List[str] = []
    lines.append("# Phase3 bag gate threshold scan")
    lines.append("")
    lines.append(f"- step_predictions: `{result['step_predictions']}`")
    lines.append(f"- bag_prob_col: `{prob_col}`")
    lines.append(f"- n_rows: `{result['n_rows']}`")
    if args.split_col:
        lines.append(f"- filter: `{args.split_col} == {args.split_val}`")
    lines.append("")
    lines.append("## Best (by F1)")
    lines.append(f"- threshold: `{best_f1['threshold']}`")
    lines.append(f"- precision: `{best_f1['precision']:.4f}`, recall: `{best_f1['recall']:.4f}`, f1: `{best_f1['f1']:.4f}`")
    lines.append("")
    lines.append("## Best (by precision)")
    lines.append(f"- threshold: `{best_prec['threshold']}`")
    lines.append(f"- precision: `{best_prec['precision']:.4f}`, recall: `{best_prec['recall']:.4f}`, f1: `{best_prec['f1']:.4f}`")
    lines.append("")
    lines.append("## Artifacts")
    lines.append(f"- scan: `{out_root / 'threshold_scan.csv'}`")
    lines.append(f"- result: `{out_root / 'result.json'}`")
    lines.append("")
    (out_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(str(out_root / "summary.md"))


if __name__ == "__main__":
    main()
