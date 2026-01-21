#!/usr/bin/env python3
"""Run Phase 2-B local extrema stability checks across modes and sensitivities."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.phase2_axis_stability import run_phase2_axis_stability  # noqa: E402


@dataclass(frozen=True)
class ExperimentConfig:
    datasets: Sequence[str]
    representations: Sequence[str]
    polarities: Sequence[str]
    min_separations_sec: Sequence[float]
    segment_length_sec: float = 10.0
    hist_min_sec: float = 0.0
    hist_max_sec: float = 3.0
    hist_num_bins: int = 50


def _float_tag(value: float) -> str:
    return f"{value:.2f}".replace(".", "p").rstrip("0").rstrip("p")


def _load_metrics(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["m1_cv"] = pd.to_numeric(df["m1_cv"], errors="coerce")
    df["m1_iqr_over_median"] = pd.to_numeric(df["m1_iqr_over_median"], errors="coerce")
    df["m2_within_record_l1"] = pd.to_numeric(df["m2_within_record_l1"], errors="coerce")
    df["num_peaks"] = pd.to_numeric(df["num_peaks"], errors="coerce")
    df["cross_speed_ratio"] = pd.to_numeric(df.get("cross_speed_ratio"), errors="coerce")
    return df


def _mean_or_nan(values: Iterable[float]) -> float:
    vals = [v for v in values if pd.notna(v)]
    if not vals:
        return float("nan")
    return float(pd.Series(vals).mean())


def _summarize_metrics(df: pd.DataFrame) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    non_agg = df[df["dataset"] != "aggregate"].copy()
    for rep in sorted(non_agg["representation"].unique()):
        rep_df = non_agg[non_agg["representation"] == rep]
        row = {
            "representation": rep,
            "mean_m1_cv": _mean_or_nan(rep_df["m1_cv"]),
            "mean_m1_iqr_over_median": _mean_or_nan(rep_df["m1_iqr_over_median"]),
            "mean_m2_within_record_l1": _mean_or_nan(rep_df["m2_within_record_l1"]),
            "mean_num_peaks": _mean_or_nan(rep_df["num_peaks"]),
        }
        for speed in sorted(rep_df["speed"].unique()):
            speed_df = rep_df[rep_df["speed"] == speed]
            row[f"mean_m1_cv_{speed}"] = _mean_or_nan(speed_df["m1_cv"])
            row[f"mean_m2_within_record_l1_{speed}"] = _mean_or_nan(speed_df["m2_within_record_l1"])
        cross = df[(df["dataset"] == "aggregate") & (df["representation"] == rep)]
        if not cross.empty:
            row["cross_speed_ratio"] = float(cross["cross_speed_ratio"].iloc[0])
        rows.append(row)
    return rows


def _relative_change(baseline: float, value: float) -> float:
    if pd.isna(baseline) or baseline == 0 or pd.isna(value):
        return float("nan")
    return abs(value - baseline) / abs(baseline)


def _decide_go_kill(
    summary_rows: List[Dict[str, object]],
    sensitivities: Dict[float, List[Dict[str, object]]],
    baseline_sep: float,
    max_relative_change: float = 0.2,
    max_cross_speed_ratio: float = 1.0,
) -> Dict[str, object]:
    decision_rows: List[Dict[str, object]] = []
    baseline_rows = {row["representation"]: row for row in summary_rows}

    for rep, base in baseline_rows.items():
        m1_changes: List[float] = []
        m2_changes: List[float] = []
        for sep, rows in sensitivities.items():
            if sep == baseline_sep:
                continue
            match = next((r for r in rows if r["representation"] == rep), None)
            if not match:
                continue
            m1_changes.append(_relative_change(base["mean_m1_cv"], match["mean_m1_cv"]))
            m2_changes.append(
                _relative_change(base["mean_m2_within_record_l1"], match["mean_m2_within_record_l1"])
            )
        max_m1_change = max([c for c in m1_changes if pd.notna(c)], default=float("nan"))
        max_m2_change = max([c for c in m2_changes if pd.notna(c)], default=float("nan"))
        cross_ratio = base.get("cross_speed_ratio")
        stable = (
            pd.notna(max_m1_change)
            and pd.notna(max_m2_change)
            and max_m1_change <= max_relative_change
            and max_m2_change <= max_relative_change
        )
        cross_ok = pd.notna(cross_ratio) and cross_ratio <= max_cross_speed_ratio
        decision_rows.append(
            {
                "representation": rep,
                "baseline_sep": baseline_sep,
                "max_m1_cv_relative_change": max_m1_change,
                "max_m2_within_record_l1_relative_change": max_m2_change,
                "cross_speed_ratio": cross_ratio,
                "stable_under_sensitivity": stable,
                "cross_speed_ok": cross_ok,
                "decision": "go" if stable and cross_ok else "kill",
            }
        )

    overall_go = any(row["decision"] == "go" for row in decision_rows)
    return {"overall_decision": "go" if overall_go else "kill", "by_representation": decision_rows}


def run_phase2b(config: ExperimentConfig, output_root: Path) -> Dict[str, object]:
    output_root.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Dict[str, object]] = {}
    baseline_sep = config.min_separations_sec[0]

    for polarity in config.polarities:
        results[polarity] = {}
        sensitivity_map: Dict[float, List[Dict[str, object]]] = {}
        for min_sep in config.min_separations_sec:
            sep_tag = _float_tag(min_sep)
            out_dir = output_root / polarity / f"sep{sep_tag}"
            produced = run_phase2_axis_stability(
                {
                    "datasets": list(config.datasets),
                    "representations": list(config.representations),
                    "event_polarity": polarity,
                    "event_min_separation_sec": min_sep,
                    "segment_length_sec": config.segment_length_sec,
                    "hist_min_sec": config.hist_min_sec,
                    "hist_max_sec": config.hist_max_sec,
                    "hist_num_bins": config.hist_num_bins,
                    "output_dir": str(out_dir),
                    "plots": [],
                }
            )
            metrics_df = _load_metrics(Path(produced["metrics_csv"]))
            summary_rows = _summarize_metrics(metrics_df)
            sensitivity_map[min_sep] = summary_rows
            results[polarity][sep_tag] = {
                "metrics_csv": str(produced["metrics_csv"]),
                "metrics_json": str(produced["metrics_json"]),
                "meta": str(produced["meta"]),
                "summary_rows": summary_rows,
            }

        baseline_rows = sensitivity_map.get(baseline_sep, [])
        decision = _decide_go_kill(baseline_rows, sensitivity_map, baseline_sep)
        results[polarity]["decision"] = decision

    summary_path = output_root / "phase2b_local_extrema_summary.json"
    summary_path.write_text(json.dumps(results, ensure_ascii=True, indent=2), encoding="utf-8")
    return {"summary": results, "summary_path": summary_path}


def main() -> None:
    config = ExperimentConfig(
        datasets=[
            "iphone_walk_slow_60_sec",
            "iphone_walk_normal_60_sec",
            "iphone_walk_fast_60_sec",
        ],
        representations=["magnitude"],
        polarities=["positive", "negative", "both"],
        min_separations_sec=[0.15, 0.10, 0.20],
    )
    output_root = Path("results") / "phase2B_local_extrema"
    run_phase2b(config, output_root)


if __name__ == "__main__":
    main()
