#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List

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


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = []
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                if np.isfinite(v):
                    vals.append(f"{v:.6f}".rstrip("0").rstrip("."))
                else:
                    vals.append("nan")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _row(metric: str, values: np.ndarray) -> Dict[str, float | str]:
    vals = values[np.isfinite(values)]
    if len(vals) == 0:
        return {
            "metric": metric,
            "mean": float("nan"),
            "std": float("nan"),
            "p25": float("nan"),
            "p50": float("nan"),
            "p75": float("nan"),
            "n_trials": 0.0,
        }
    return {
        "metric": metric,
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "p25": float(np.percentile(vals, 25)),
        "p50": float(np.percentile(vals, 50)),
        "p75": float(np.percentile(vals, 75)),
        "n_trials": float(len(vals)),
    }


def main() -> None:
    per_trial_csv = REPO_ROOT / "results" / "phase3" / "phase3_gold_eval_hungarian" / "per_trial_results.csv"
    out_dir = REPO_ROOT / "results" / "phase3" / "phase3_refine_param_sweep_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(per_trial_csv)

    rows: List[Dict[str, float | str]] = []
    # Speed-agnostic metrics should stay aligned with the thesis narrative:
    # - Report timing alignment (MAE/Median AE) and precision-oriented evidence.
    # - Avoid using best-fit recall/F1 as a main metric (one-per-step proxy vs two-per-step HS+TO).
    metric_cols = [
        "n_pred",
        "hs_mae_sec",
        "hs_median_ae_sec",
        "hs_precision",
        "hs_recall",
        "hs_f1",
        "to_mae_sec",
        "to_median_ae_sec",
        "to_precision",
        "to_recall",
        "to_f1",
        "best_mae_sec",
        "best_median_ae_sec",
        "best_precision",
        "nearest_gt_mae_sec",
        "nearest_gt_median_ae_sec",
        "nearest_gt_p90_ae_sec",
        "nearest_gt_p95_ae_sec",
    ]

    for c in metric_cols:
        if c in df.columns:
            rows.append(_row(c, df[c].to_numpy(dtype=float)))

    table = pd.DataFrame(rows)
    table = table[["metric", "mean", "std", "p25", "p50", "p75", "n_trials"]]

    out_csv = out_dir / "independent_eval_speed_agnostic.csv"
    out_csv.write_text(table.to_csv(index=False), encoding="utf-8")

    out_md = out_dir / "independent_eval_speed_agnostic.md"
    lines: List[str] = []
    lines.append("# Independent evaluation (speed-agnostic metrics)")
    lines.append("")
    lines.append("This table avoids slow/normal/fast buckets and reports per-trial distribution directly.")
    lines.append("")
    lines.append("- source: `results/phase3/phase3_gold_eval_hungarian/per_trial_results.csv`")
    lines.append("- n_trials: `%d`" % int(len(df)))
    lines.append("- note: best-fit recall/F1 are intentionally omitted; use best-fit MAE/Precision and nearest-GT timing distribution instead.")
    lines.append("")
    lines.append(_md_table(table))
    lines.append("")
    lines.append("## Key point")
    lines.append("- Independent evaluation can be reported without NaN by using trial-level speed-agnostic metrics.")
    lines.append("")
    lines.append("## Artifacts")
    lines.append("- `results/phase3/phase3_refine_param_sweep_v2/independent_eval_speed_agnostic.csv`")
    lines.append("- `results/phase3/phase3_refine_param_sweep_v2/independent_eval_speed_agnostic.md`")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    thesis_md = REPO_ROOT / "research" / "phases" / "phase3" / "Phase3-Independent-Eval-Speed-Agnostic-2026-02-09.md"
    thesis_lines: List[str] = []
    thesis_lines.append("# Phase3 Independent Evaluation (Speed-Agnostic) -- 2026-02-09")
    thesis_lines.append("")
    thesis_lines.append("## Why")
    thesis_lines.append("`phase3_refine_param_sweep_v2` independent eval reported NaN in speed-bucket metrics because public datasets have no speed labels.")
    thesis_lines.append("This report uses speed-agnostic per-trial metrics to close that gap.")
    thesis_lines.append("")
    thesis_lines.append("## Trial-level distribution table")
    thesis_lines.append("")
    thesis_lines.append(_md_table(table))
    thesis_lines.append("")
    thesis_lines.append("## Conclusion")
    thesis_lines.append("Independent evaluation is reportable without NaN by relying on per-trial distribution metrics rather than speed buckets.")
    thesis_md.write_text("\n".join(thesis_lines) + "\n", encoding="utf-8")

    print(out_csv)
    print(out_md)
    print(thesis_md)


if __name__ == "__main__":
    main()
