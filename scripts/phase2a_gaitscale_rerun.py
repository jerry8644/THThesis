#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])

from src.phase2_axis_stability import run_phase2_axis_stability  # noqa: E402


def _discover_datasets(root: Path) -> List[str]:
    datasets: List[str] = []
    for speed_dir in sorted(root.iterdir()):
        if not speed_dir.is_dir():
            continue
        name_lower = speed_dir.name.lower()
        if "static" in name_lower:
            continue
        for sub in sorted(speed_dir.iterdir()):
            csv_path = sub / "Raw Data.csv"
            if csv_path.exists():
                datasets.append(f"{speed_dir.name}/{sub.name}")
    return datasets


def _mean(values: List[float]) -> float:
    vals = [v for v in values if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def main() -> None:
    output_root = Path("results") / "phase2A_gaitscale_rerun"
    output_root.mkdir(parents=True, exist_ok=True)

    datasets = _discover_datasets(Path("data/raw"))
    representations = ["axis:z", "axis:x", "magnitude"]
    min_seps = [0.4, 0.5]

    detail_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []

    for min_sep in min_seps:
        run_dir = output_root / f"sep{min_sep:.2f}"
        produced = run_phase2_axis_stability(
            {
                "datasets": datasets,
                "representations": representations,
                "event_polarity": "both",
                "event_min_separation_sec": min_sep,
                "segment_length_sec": 10.0,
                "hist_min_sec": 0.0,
                "hist_max_sec": 3.0,
                "hist_num_bins": 50,
                "output_dir": str(run_dir),
                "plots": [],
            }
        )

        metrics = json.loads(Path(produced["metrics_json"]).read_text())
        # annotate detail rows
        for row in metrics:
            row = dict(row)
            row["min_sep_sec"] = min_sep
            detail_rows.append(row)

        for rep in representations:
            per_dataset = [
                r
                for r in metrics
                if r.get("representation") == rep
                and r.get("dataset") != "aggregate"
                and r.get("speed") != "all"
            ]
            cross_row = next(
                (
                    r
                    for r in metrics
                    if r.get("representation") == rep
                    and r.get("dataset") == "aggregate"
                    and r.get("speed") == "all"
                ),
                None,
            )
            summary_rows.append(
                {
                    "min_sep_sec": min_sep,
                    "representation": rep,
                    "m1_cv_mean": _mean([r.get("m1_cv", float("nan")) for r in per_dataset]),
                    "m1_iqr_over_median_mean": _mean(
                        [r.get("m1_iqr_over_median", float("nan")) for r in per_dataset]
                    ),
                    "m2_within_record_l1_mean": _mean(
                        [r.get("m2_within_record_l1", float("nan")) for r in per_dataset]
                    ),
                    "num_peaks_mean": _mean(
                        [r.get("num_peaks", float("nan")) for r in per_dataset]
                    ),
                    "cross_speed_ratio": float(cross_row.get("cross_speed_ratio"))
                    if cross_row and cross_row.get("cross_speed_ratio") is not None
                    else float("nan"),
                }
            )

    detail_path = output_root / "detail.json"
    summary_path = output_root / "summary.json"
    detail_path.write_text(json.dumps(detail_rows, ensure_ascii=True, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary_rows, ensure_ascii=True, indent=2), encoding="utf-8")

    # write summary markdown
    lines = [
        "# Phase2A GaitScale Rerun Summary",
        "",
        "Settings: min_sep = 0.40, 0.50; segment_length = 10s; polarity = both.",
        "Representations: axis:z (timing), axis:x (intensity), magnitude (baseline).",
        "",
        "| min_sep | representation | m1_cv_mean | m1_iqr/median | m2_within_l1 | num_peaks_mean | cross_speed_ratio |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary_rows:
        lines.append(
            "| {min_sep_sec:.2f} | {representation} | {m1_cv_mean:.4f} | {m1_iqr_over_median_mean:.4f} | {m2_within_record_l1_mean:.4f} | {num_peaks_mean:.1f} | {cross_speed_ratio:.4f} |".format(
                **row
            )
        )
    (output_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
