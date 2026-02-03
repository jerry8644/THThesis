#!/usr/bin/env python3
"""Phase 2-C label-free stability evaluation with negative controls."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import os
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Ensure repo root is on sys.path when run via MCP task runner.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Always prefer venv Python when available.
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
    _metric_m3_cross_speed_ratio,
    _speed_from_dataset,
)


def _parse_args(argv: List[str]) -> Dict[str, object]:
    parsed: Dict[str, object] = {}
    for item in argv:
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        if "," in value:
            value_out: object = [v for v in value.split(",") if v]
        else:
            value_out = value
        parsed[key.strip()] = value_out
    return parsed


def _csv_list(x):
    if x is None:
        return None
    if isinstance(x, list):
        return [str(t).strip() for t in x if str(t).strip()]
    s = str(x).strip()
    if not s:
        return None
    return [t.strip() for t in s.split(",") if t.strip()]


def _get(parsed: Dict[str, object], key: str, default: object) -> object:
    return parsed.get(key, default)


def _scan_datasets() -> List[str]:
    data_root = Path("data/raw")
    if not data_root.exists():
        return []
    csvs = sorted(data_root.glob("*/Data */Raw Data.csv"))
    datasets = []
    for csv_path in csvs:
        rel = csv_path.parent.relative_to(data_root)
        datasets.append(str(rel))
    return datasets


def _shuffle_within_windows(t: np.ndarray, signal: np.ndarray, window_sec: float) -> np.ndarray:
    shuffled = signal.copy()
    t0 = float(t[0])
    t_end = float(t[-1])
    start = t0
    while start < t_end:
        end = start + window_sec
        idx = np.where((t >= start) & (t < end))[0]
        if len(idx) > 1:
            shuffled[idx] = np.random.permutation(shuffled[idx])
        start = end
    return shuffled


def _random_peaks_from_counts(
    t: np.ndarray,
    peaks: np.ndarray,
    window_sec: float,
) -> np.ndarray:
    t0 = float(t[0])
    t_end = float(t[-1])
    start = t0
    random_times: List[float] = []
    while start < t_end:
        end = start + window_sec
        in_window = (t[peaks] >= start) & (t[peaks] < end)
        count = int(np.sum(in_window))
        if count > 0:
            random_times.extend(np.random.uniform(start, end, size=count).tolist())
        start = end
    if not random_times:
        return np.array([])
    return np.sort(np.array(random_times, dtype=float))


@dataclass
class MetricRow:
    condition: str
    representation: str
    speed: str
    dataset: str
    m1_cv: float
    m1_iqr_over_median: float
    m2_within_record_l1: float
    num_peaks: int
    segment_length_sec: float
    cross_speed_ratio: float | None = None

    def as_dict(self) -> Dict[str, object]:
        return {
            "condition": self.condition,
            "representation": self.representation,
            "speed": self.speed,
            "dataset": self.dataset,
            "m1_cv": self.m1_cv,
            "m1_iqr_over_median": self.m1_iqr_over_median,
            "m2_within_record_l1": self.m2_within_record_l1,
            "num_peaks": self.num_peaks,
            "segment_length_sec": self.segment_length_sec,
            "cross_speed_ratio": self.cross_speed_ratio,
        }


def _metrics_from_peaks(
    t_peaks: np.ndarray,
    t_total: float,
    segment_length_sec: float,
    hist_spec: HistogramSpec,
) -> Tuple[float, float, float]:
    m1_cv, m1_iqr_over_med = _metric_m1_intervals(t_peaks)
    m2_within = _metric_m2_within_record(
        t_peaks,
        t_total=t_total,
        segment_length_sec=segment_length_sec,
        hist_spec=hist_spec,
    )
    return m1_cv, m1_iqr_over_med, m2_within


def _mean_metrics(rows: List[MetricRow]) -> Dict[str, float]:
    vals = {
        "m1_cv": [],
        "m1_iqr_over_median": [],
        "m2_within_record_l1": [],
        "cross_speed_ratio": [],
    }
    for row in rows:
        vals["m1_cv"].append(row.m1_cv)
        vals["m1_iqr_over_median"].append(row.m1_iqr_over_median)
        vals["m2_within_record_l1"].append(row.m2_within_record_l1)
    return {
        key: float(np.nanmean(values)) if values else float("nan")
        for key, values in vals.items()
    }


def main() -> None:
    parsed = _parse_args(sys.argv[1:])
    datasets = _csv_list(_get(parsed, "datasets", None))
    if not datasets:
        datasets = _scan_datasets()
    if not datasets:
        raise ValueError("No datasets found under data/raw")

    representations = _csv_list(_get(parsed, "signal.representations", None))
    if not representations:
        representations = ["magnitude", "axis:x", "axis:y", "axis:z"]

    polarity = str(_get(parsed, "event_proxy.polarity", "both"))
    min_separation_sec = float(_get(parsed, "event_proxy.min_separation_sec", 0.15))
    segment_length_sec = float(_get(parsed, "segment_length_sec", 10.0))

    hist_spec = HistogramSpec(
        min_sec=float(_get(parsed, "histogram.min_sec", 0.0)),
        max_sec=float(_get(parsed, "histogram.max_sec", 3.0)),
        num_bins=int(_get(parsed, "histogram.num_bins", 50)),
    )

    seed = int(_get(parsed, "random_seed", 23))
    np.random.seed(seed)

    output_dir = Path(str(_get(parsed, "output_dir", "results/phase2/phase2C_stability")))
    output_dir.mkdir(parents=True, exist_ok=True)

    conditions = ["real", "shuffled", "random"]
    rows: List[MetricRow] = []
    m1_cv_by_cond_rep_speed: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        cond: {} for cond in conditions
    }

    for dataset in datasets:
        data_path = Path("data/raw") / dataset / "Raw Data.csv"
        if not data_path.exists():
            raise FileNotFoundError(f"CSV not found: {data_path}")
        for rep in representations:
            t, signal = _load_signal(data_path, rep)
            peaks = _find_extrema_indices(
                signal, fs=float(1.0 / np.mean(np.diff(t))), polarity=polarity, min_separation_sec=min_separation_sec
            )
            t_peaks = t[peaks] if len(peaks) else np.array([])
            speed = _speed_from_dataset(dataset)

            def _track(condition: str, t_peaks_in: np.ndarray, num_peaks: int) -> None:
                m1_cv, m1_iqr, m2_within = _metrics_from_peaks(
                    t_peaks_in, t_total=float(t[-1]), segment_length_sec=segment_length_sec, hist_spec=hist_spec
                )
                rows.append(
                    MetricRow(
                        condition=condition,
                        representation=rep,
                        speed=speed,
                        dataset=dataset,
                        m1_cv=m1_cv,
                        m1_iqr_over_median=m1_iqr,
                        m2_within_record_l1=m2_within,
                        num_peaks=num_peaks,
                        segment_length_sec=segment_length_sec,
                    )
                )
                m1_cv_by_cond_rep_speed.setdefault(condition, {}).setdefault(rep, {}).setdefault(speed, []).append(m1_cv)

            _track("real", t_peaks, int(len(peaks)))

            shuffled = _shuffle_within_windows(t, signal, segment_length_sec)
            peaks_shuffled = _find_extrema_indices(
                shuffled, fs=float(1.0 / np.mean(np.diff(t))), polarity=polarity, min_separation_sec=min_separation_sec
            )
            t_peaks_shuffled = t[peaks_shuffled] if len(peaks_shuffled) else np.array([])
            _track("shuffled", t_peaks_shuffled, int(len(peaks_shuffled)))

            random_times = _random_peaks_from_counts(t, peaks, segment_length_sec)
            _track("random", random_times, int(len(random_times)))

    for condition in conditions:
        for rep in representations:
            ratio = _metric_m3_cross_speed_ratio(
                m1_cv_by_cond_rep_speed.get(condition, {}).get(rep, {})
            )
            rows.append(
                MetricRow(
                    condition=condition,
                    representation=rep,
                    speed="all",
                    dataset="aggregate",
                    m1_cv=float("nan"),
                    m1_iqr_over_median=float("nan"),
                    m2_within_record_l1=float("nan"),
                    num_peaks=-1,
                    segment_length_sec=segment_length_sec,
                    cross_speed_ratio=ratio,
                )
            )

    metrics_json = output_dir / "phase2C_stability_metrics.json"
    metrics_csv = output_dir / "phase2C_stability_metrics.csv"
    metrics_json.write_text(
        json.dumps([row.as_dict() for row in rows], ensure_ascii=True, indent=2),
        encoding="utf-8",
    )
    fieldnames = list(rows[0].as_dict().keys()) if rows else []
    with metrics_csv.open("w", encoding="utf-8") as f:
        f.write(",".join(fieldnames) + "\n")
        for row in rows:
            data = row.as_dict()
            f.write(",".join(str(data[k]) for k in fieldnames) + "\n")

    # Decision summary.
    summary_lines = [
        "# Phase 2-C stability decision summary",
        "",
        "## Criteria checks (axis vs magnitude, real condition)",
    ]

    def _subset(condition: str, rep: str) -> List[MetricRow]:
        return [r for r in rows if r.condition == condition and r.representation == rep and r.dataset != "aggregate"]

    def _cross_speed(condition: str, rep: str) -> float:
        for row in rows:
            if (
                row.condition == condition
                and row.representation == rep
                and row.dataset == "aggregate"
                and row.speed == "all"
            ):
                return float(row.cross_speed_ratio) if row.cross_speed_ratio is not None else float("nan")
        return float("nan")

    magnitude_real = _mean_metrics(_subset("real", "magnitude"))
    magnitude_ratio = _cross_speed("real", "magnitude")
    controls = {
        "shuffled": _mean_metrics(_subset("shuffled", "magnitude")),
        "random": _mean_metrics(_subset("random", "magnitude")),
    }

    axis_reps = [r for r in representations if r != "magnitude"]
    go_axes = []
    for rep in axis_reps:
        rep_real = _mean_metrics(_subset("real", rep))
        rep_ratio = _cross_speed("real", rep)
        improved = (
            rep_real["m1_cv"] < magnitude_real["m1_cv"]
            and rep_real["m1_iqr_over_median"] < magnitude_real["m1_iqr_over_median"]
            and rep_real["m2_within_record_l1"] < magnitude_real["m2_within_record_l1"]
            and rep_ratio < magnitude_ratio
        )
        go_axes.append(improved)
        summary_lines.append(
            f"- {rep}: improved_vs_magnitude={improved} (m1_cv={rep_real['m1_cv']:.3f}, "
            f"m1_iqr/med={rep_real['m1_iqr_over_median']:.3f}, "
            f"m2_within={rep_real['m2_within_record_l1']:.3f}, "
            f"cross_speed_ratio={rep_ratio:.3f})"
        )

    summary_lines.append("")
    summary_lines.append("## Negative control sanity check (magnitude)")
    control_ok = (
        controls["shuffled"]["m1_cv"] > magnitude_real["m1_cv"]
        and controls["random"]["m1_cv"] > magnitude_real["m1_cv"]
    )
    summary_lines.append(
        f"- shuffled_m1_cv={controls['shuffled']['m1_cv']:.3f}, "
        f"random_m1_cv={controls['random']['m1_cv']:.3f}, "
        f"real_m1_cv={magnitude_real['m1_cv']:.3f}, controls_ok={control_ok}"
    )

    decision = "Go" if (all(go_axes) and control_ok) else "Kill"
    summary_lines.append("")
    summary_lines.append(f"## Decision: {decision}")

    (output_dir / "phase2C_stability_summary.md").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
