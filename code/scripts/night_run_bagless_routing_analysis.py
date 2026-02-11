#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _auc_roc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    m = np.isfinite(y_score) & np.isfinite(y_true)
    y_true = y_true[m]
    y_score = y_score[m]
    if len(y_true) == 0:
        return float("nan")
    pos = int(np.sum(y_true == 1))
    neg = int(np.sum(y_true == 0))
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=float)
    # Handle ties: average ranks within each tie group.
    s_sorted = y_score[order]
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            avg = float(np.mean(ranks[order[i:j]]))
            ranks[order[i:j]] = avg
        i = j
    sum_r_pos = float(np.sum(ranks[y_true == 1]))
    auc = (sum_r_pos - pos * (pos + 1) / 2) / (pos * neg)
    return float(auc)


def _metrics_at_threshold(y_true: np.ndarray, y_score: np.ndarray, thr: float) -> Dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = (y_score >= float(thr)).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    eps = 1e-12
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    f1 = 2 * prec * rec / (prec + rec + eps)
    acc = (tp + tn) / (tp + tn + fp + fn + eps)
    return {
        "threshold": float(thr),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "acc": float(acc),
    }


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _plot_hist(out_png: Path, df: pd.DataFrame, *, p_col: str, label_col: str) -> None:
    plt.figure(figsize=(8, 4.5))
    for lab, color in [("bag", "#d62728"), ("non_bag", "#1f77b4")]:
        sub = df[df[label_col] == lab]
        x = sub[p_col].astype(float).to_numpy()
        x = x[np.isfinite(x)]
        plt.hist(x, bins=40, alpha=0.45, density=True, label=lab, color=color)
    plt.xlabel(p_col)
    plt.ylabel("density")
    plt.title("P(bag) distribution (test steps)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def _plot_by_placement(out_png: Path, df: pd.DataFrame, *, p_col: str) -> None:
    placements = ["right_pocket", "left_pocket", "handheld", "bag"]
    plt.figure(figsize=(9, 4.5))
    data: List[np.ndarray] = []
    labels: List[str] = []
    for pl in placements:
        sub = df[df["placement_true"].astype(str) == pl]
        x = sub[p_col].astype(float).to_numpy()
        x = x[np.isfinite(x)]
        if len(x) == 0:
            continue
        data.append(x)
        labels.append(pl)
    plt.boxplot(data, labels=labels, showfliers=False)
    plt.ylabel(p_col)
    plt.title("P(bag) by true placement (test steps)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


@dataclass(frozen=True)
class Args:
    step_predictions: Path
    output_dir: Path
    prob_col: str
    true_col: str
    split_col: str
    split_val: str


def _parse_args() -> Args:
    p = argparse.ArgumentParser(
        description=(
            "Analyze bag/nonbag routing robustness from placement step predictions. "
            "Focus: why soft gating is safer than hard bag/nonbag preclassification."
        )
    )
    p.add_argument("--step-predictions", required=True, help="CSV from phase3_placement_classifier_logreg.py")
    p.add_argument("--output-dir", default="", help="Default: results/tmp/night_run_bagless_routing_<tag>")
    p.add_argument("--prob-col", default="p_bag", help="Probability column to treat as P(bag).")
    p.add_argument("--true-col", default="placement_true", help="Ground-truth placement column.")
    p.add_argument("--split-col", default="", help="Optional filter column (e.g. 'split').")
    p.add_argument("--split-val", default="test", help="Value to match when using split-col.")
    a = p.parse_args()
    out = Path(a.output_dir) if str(a.output_dir).strip() else Path("results") / "tmp" / f"night_run_bagless_routing_{_now_tag()}"
    return Args(
        step_predictions=Path(a.step_predictions).expanduser().resolve(),
        output_dir=out,
        prob_col=str(a.prob_col),
        true_col=str(a.true_col),
        split_col=str(a.split_col),
        split_val=str(a.split_val),
    )


def main() -> int:
    args = _parse_args()
    _ensure_dir(args.output_dir)

    df = pd.read_csv(args.step_predictions)
    if args.split_col:
        df = df[df[args.split_col].astype(str) == args.split_val].copy()

    if args.prob_col not in df.columns:
        raise SystemExit(f"Missing prob-col '{args.prob_col}' in CSV.")
    if args.true_col not in df.columns:
        raise SystemExit(f"Missing true-col '{args.true_col}' in CSV.")

    df["label_bag"] = (df[args.true_col].astype(str) == "bag").map({True: "bag", False: "non_bag"})
    p_bag = df[args.prob_col].astype(float).to_numpy()
    y_true = (df["label_bag"] == "bag").to_numpy().astype(int)

    auc = _auc_roc(y_true, p_bag)
    thresholds = [0.50, 0.70, 0.80, 0.90, 0.95, 0.99]
    scan = [_metrics_at_threshold(y_true, p_bag, t) for t in thresholds]
    scan_df = pd.DataFrame(scan)
    scan_df.to_csv(args.output_dir / "threshold_scan.csv", index=False)

    # "Soft routing" = use p_bag as continuous weight for bag expert, (1-p_bag) for non-bag expert.
    correct_weight = np.where(y_true == 1, p_bag, 1.0 - p_bag)
    df["correct_weight_soft"] = correct_weight

    # "Hard routing" = pick bag expert if p_bag>=0.5 else non-bag expert.
    hard = (p_bag >= 0.5).astype(int)
    df["correct_weight_hard_0p5"] = np.where(y_true == 1, hard, 1.0 - hard).astype(float)

    # "Conservative hard gate" = only declare bag when confident; otherwise treat as non-bag.
    hard90 = (p_bag >= 0.9).astype(int)
    df["correct_weight_hard_0p9"] = np.where(y_true == 1, hard90, 1.0 - hard90).astype(float)

    def summarize_weight(col: str) -> Dict[str, Any]:
        x = df[col].astype(float).to_numpy()
        x = x[np.isfinite(x)]
        if len(x) == 0:
            return {"mean": float("nan")}
        return {
            "mean": float(np.mean(x)),
            "p05": float(np.quantile(x, 0.05)),
            "p50": float(np.quantile(x, 0.50)),
            "p95": float(np.quantile(x, 0.95)),
        }

    weight_summary = {
        "soft": summarize_weight("correct_weight_soft"),
        "hard_0p5": summarize_weight("correct_weight_hard_0p5"),
        "hard_0p9": summarize_weight("correct_weight_hard_0p9"),
    }

    # Plots
    _plot_hist(args.output_dir / "p_bag_hist.png", df, p_col=args.prob_col, label_col="label_bag")
    if "placement_true" in df.columns:
        _plot_by_placement(args.output_dir / "p_bag_by_placement.png", df, p_col=args.prob_col)

    result = {
        "step_predictions": str(args.step_predictions),
        "n_rows": int(len(df)),
        "auc_bag_vs_rest": float(auc),
        "threshold_scan_csv": str(args.output_dir / "threshold_scan.csv"),
        "weights": weight_summary,
        "plots": {
            "p_bag_hist": str(args.output_dir / "p_bag_hist.png"),
            "p_bag_by_placement": str(args.output_dir / "p_bag_by_placement.png"),
        },
    }
    (args.output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    lines: List[str] = []
    lines += [
        "# Bagless routing analysis (hard gate vs soft gate)",
        "",
        f"- step_predictions: `{args.step_predictions}`",
        f"- n_rows: `{len(df)}`",
        f"- AUC (bag vs rest): `{auc:.4f}`",
        "",
        "## Threshold scan (bag vs rest)",
        "",
        "| thr | precision | recall | f1 | acc | tp | fp | fn | tn |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in scan:
        lines.append(
            f"| {row['threshold']:.2f} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['acc']:.4f} | {row['tp']} | {row['fp']} | {row['fn']} | {row['tn']} |"
        )

    def fmt_w(d: Dict[str, Any]) -> str:
        return f"mean={d['mean']:.3f}, p05={d['p05']:.3f}, p50={d['p50']:.3f}, p95={d['p95']:.3f}"

    lines += [
        "",
        "## Routing robustness proxy (how much weight goes to the correct expert)",
        "",
        f"- soft (weight=p_bag): {fmt_w(weight_summary['soft'])}",
        f"- hard @0.5: {fmt_w(weight_summary['hard_0p5'])}",
        f"- hard @0.9 (conservative bag declaration): {fmt_w(weight_summary['hard_0p9'])}",
        "",
        "Interpretation:",
        "- Hard gating is brittle: one mistake routes 100% to the wrong expert.",
        "- Soft gating degrades gracefully: even if uncertain, the correct expert still receives partial weight.",
        "",
        "## Artifacts",
        f"- scan: `{args.output_dir / 'threshold_scan.csv'}`",
        f"- result: `{args.output_dir / 'result.json'}`",
        f"- plot: `{args.output_dir / 'p_bag_hist.png'}`",
        f"- plot: `{args.output_dir / 'p_bag_by_placement.png'}`",
        "",
    ]
    (args.output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(str(args.output_dir / "summary.md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
