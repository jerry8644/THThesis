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

from src.phase2_axis_stability import (  # noqa: E402
    HistogramSpec,
    _find_extrema_indices,
    _load_signal,
    _metric_m1_intervals,
    _metric_m2_within_record,
    _sampling_rate,
)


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


def _rng_for(tag: str) -> np.random.Generator:
    seed = abs(hash(tag)) % (2**32)
    return np.random.default_rng(seed)


def main() -> None:
    output_root = Path("results") / "phase2A_gaitscale_controls"
    output_root.mkdir(parents=True, exist_ok=True)

    datasets = _discover_datasets(Path("data/raw"))
    representations = ["axis:z", "axis:x", "magnitude"]
    min_seps = [0.4, 0.5]
    segment_length_sec = 10.0
    hist_spec = HistogramSpec(min_sec=0.0, max_sec=3.0, num_bins=50)

    detail_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []

    for min_sep in min_seps:
        for rep in representations:
            for dataset in datasets:
                data_path = Path("data/raw") / dataset
                csv_path = data_path / "Raw Data.csv"
                t, signal = _load_signal(csv_path, rep)
                fs = _sampling_rate(t)

                for condition in ["real", "shuffled", "random"]:
                    if condition == "real":
                        work = signal.copy()
                    elif condition == "shuffled":
                        rng = _rng_for(f"{dataset}:{rep}:{min_sep}:shuffled")
                        work = signal.copy()
                        rng.shuffle(work)
                    else:
                        rng = _rng_for(f"{dataset}:{rep}:{min_sep}:random")
                        mu = float(np.mean(signal))
                        sigma = float(np.std(signal)) if np.std(signal) > 0 else 1.0
                        work = rng.normal(mu, sigma, size=signal.shape)

                    peaks = _find_extrema_indices(
                        work, fs=fs, polarity="both", min_separation_sec=min_sep
                    )
                    t_peaks = t[peaks] if len(peaks) else np.array([])
                    m1_cv, m1_iqr = _metric_m1_intervals(t_peaks)
                    m2_within = _metric_m2_within_record(
                        t_peaks,
                        t_total=float(t[-1]),
                        segment_length_sec=segment_length_sec,
                        hist_spec=hist_spec,
                    )
                    detail_rows.append(
                        {
                            "dataset": dataset,
                            "representation": rep,
                            "min_sep_sec": min_sep,
                            "condition": condition,
                            "m1_cv": m1_cv,
                            "m1_iqr_over_median": m1_iqr,
                            "m2_within_record_l1": m2_within,
                            "num_peaks": int(len(peaks)),
                        }
                    )

            # summarize across datasets for each condition
            for condition in ["real", "shuffled", "random"]:
                subset = [
                    r
                    for r in detail_rows
                    if r["representation"] == rep
                    and r["min_sep_sec"] == min_sep
                    and r["condition"] == condition
                ]
                summary_rows.append(
                    {
                        "min_sep_sec": min_sep,
                        "representation": rep,
                        "condition": condition,
                        "m1_cv_mean": _mean([r["m1_cv"] for r in subset]),
                        "m1_iqr_over_median_mean": _mean(
                            [r["m1_iqr_over_median"] for r in subset]
                        ),
                        "m2_within_record_l1_mean": _mean(
                            [r["m2_within_record_l1"] for r in subset]
                        ),
                        "num_peaks_mean": _mean([r["num_peaks"] for r in subset]),
                    }
                )

    (output_root / "detail.json").write_text(
        json.dumps(detail_rows, ensure_ascii=True, indent=2), encoding="utf-8"
    )
    (output_root / "summary.json").write_text(
        json.dumps(summary_rows, ensure_ascii=True, indent=2), encoding="utf-8"
    )

    lines = [
        "# Phase2A GaitScale Negative Controls",
        "",
        "Settings: min_sep = 0.40, 0.50; segment_length = 10s; polarity = both.",
        "Representations: axis:z, axis:x, magnitude.",
        "",
        "| min_sep | representation | condition | m1_cv_mean | m1_iqr/median | m2_within_l1 | num_peaks_mean |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary_rows:
        lines.append(
            "| {min_sep_sec:.2f} | {representation} | {condition} | {m1_cv_mean:.4f} | {m1_iqr_over_median_mean:.4f} | {m2_within_record_l1_mean:.4f} | {num_peaks_mean:.1f} |".format(
                **row
            )
        )
    (output_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
