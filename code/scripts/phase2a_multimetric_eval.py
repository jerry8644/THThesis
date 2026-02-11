#!/usr/bin/env python3
"""Multi-metric Phase 2-A sweep (beyond M1/M2)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import os
import sys
from typing import Dict, List, Tuple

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


def _float_list(x):
    xs = _csv_list(x)
    if xs is None:
        return None
    return [float(v) for v in xs]


def _int_list(x):
    xs = _csv_list(x)
    if xs is None:
        return None
    return [int(v) for v in xs]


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


def _histograms_per_window(
    t_peaks: np.ndarray, t_total: float, segment_length_sec: float, bins: np.ndarray
) -> List[np.ndarray]:
    nseg = int(np.floor(t_total / segment_length_sec))
    hists: List[np.ndarray] = []
    for i in range(nseg):
        t0 = i * segment_length_sec
        t1 = (i + 1) * segment_length_sec
        seg_peaks = t_peaks[(t_peaks >= t0) & (t_peaks < t1)]
        dt = np.diff(seg_peaks)
        hist, _ = np.histogram(dt, bins=bins)
        hist = hist.astype(float)
        if hist.sum() > 0:
            hist = hist / hist.sum()
        hists.append(hist)
    return hists


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    eps = 1e-12
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log(p / m))
    kl_qm = np.sum(q * np.log(q / m))
    return float(0.5 * (kl_pm + kl_qm))


def _mean_jsd(hists: List[np.ndarray]) -> Tuple[float, float]:
    if len(hists) < 2:
        return float("nan"), float("nan")
    values = []
    for i in range(len(hists)):
        for j in range(i + 1, len(hists)):
            values.append(_js_divergence(hists[i], hists[j]))
    if not values:
        return float("nan"), float("nan")
    return float(np.mean(values)), float(np.median(values))


def _peak_rate_cv(t_peaks: np.ndarray, t_total: float, segment_length_sec: float) -> float:
    nseg = int(np.floor(t_total / segment_length_sec))
    if nseg <= 1:
        return float("nan")
    rates = []
    for i in range(nseg):
        t0 = i * segment_length_sec
        t1 = (i + 1) * segment_length_sec
        count = np.sum((t_peaks >= t0) & (t_peaks < t1))
        rates.append(count / segment_length_sec)
    rates = np.array(rates, dtype=float)
    if np.mean(rates) <= 0:
        return float("nan")
    return float(np.std(rates) / np.mean(rates))


@dataclass
class Row:
    setting: str
    representation: str
    speed: str
    dataset: str
    m1_cv: float
    m1_iqr_over_median: float
    m2_within_record_l1: float
    m2_within_record_jsd_mean: float
    m2_within_record_jsd_median: float
    peak_rate_cv: float
    num_peaks: int

    def as_dict(self) -> Dict[str, object]:
        return {
            "setting": self.setting,
            "representation": self.representation,
            "speed": self.speed,
            "dataset": self.dataset,
            "m1_cv": self.m1_cv,
            "m1_iqr_over_median": self.m1_iqr_over_median,
            "m2_within_record_l1": self.m2_within_record_l1,
            "m2_within_record_jsd_mean": self.m2_within_record_jsd_mean,
            "m2_within_record_jsd_median": self.m2_within_record_jsd_median,
            "peak_rate_cv": self.peak_rate_cv,
            "num_peaks": self.num_peaks,
        }


def main() -> None:
    parsed = _parse_args(sys.argv[1:])
    datasets = _csv_list(parsed.get("datasets"))
    if not datasets:
        datasets = _scan_datasets()
    if not datasets:
        raise ValueError("No datasets found under data/raw")

    representations = _csv_list(parsed.get("signal.representations"))
    if not representations:
        representations = ["magnitude", "axis:x", "axis:y", "axis:z"]

    min_seps = _float_list(parsed.get("event_proxy.min_separation_sec"))
    if not min_seps:
        min_seps = [0.10, 0.15, 0.20]

    segment_lengths = _int_list(parsed.get("segment_length_sec"))
    if not segment_lengths:
        segment_lengths = [8, 10, 12]

    hist_spec = HistogramSpec(
        min_sec=float(parsed.get("histogram.min_sec", 0.0)),
        max_sec=float(parsed.get("histogram.max_sec", 3.0)),
        num_bins=int(parsed.get("histogram.num_bins", 50)),
    )
    bins = hist_spec.bins()

    polarity = str(parsed.get("event_proxy.polarity", "both"))

    output_dir = Path(str(parsed.get("output_dir", "results/phase2/phase2A_axis_multimetric_sweep")))
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Row] = []
    by_setting_rep_speed: Dict[str, Dict[str, Dict[str, List[float]]]] = {}

    for sep in min_seps:
        for seg in segment_lengths:
            setting = f"sep{sep:.2f}_seg{seg}"
            by_setting_rep_speed.setdefault(setting, {})
            for dataset in datasets:
                data_path = Path("data/raw") / dataset / "Raw Data.csv"
                if not data_path.exists():
                    raise FileNotFoundError(f"CSV not found: {data_path}")
                for rep in representations:
                    t, signal = _load_signal(data_path, rep)
                    fs = float(1.0 / np.mean(np.diff(t)))
                    peaks = _find_extrema_indices(
                        signal, fs=fs, polarity=polarity, min_separation_sec=float(sep)
                    )
                    t_peaks = t[peaks] if len(peaks) else np.array([])
                    m1_cv, m1_iqr = _metric_m1_intervals(t_peaks)
                    m2_l1 = _metric_m2_within_record(
                        t_peaks, t_total=float(t[-1]), segment_length_sec=float(seg), hist_spec=hist_spec
                    )
                    hists = _histograms_per_window(t_peaks, float(t[-1]), float(seg), bins)
                    jsd_mean, jsd_median = _mean_jsd(hists)
                    peak_cv = _peak_rate_cv(t_peaks, float(t[-1]), float(seg))
                    speed = _speed_from_dataset(dataset)

                    rows.append(
                        Row(
                            setting=setting,
                            representation=rep,
                            speed=speed,
                            dataset=dataset,
                            m1_cv=m1_cv,
                            m1_iqr_over_median=m1_iqr,
                            m2_within_record_l1=m2_l1,
                            m2_within_record_jsd_mean=jsd_mean,
                            m2_within_record_jsd_median=jsd_median,
                            peak_rate_cv=peak_cv,
                            num_peaks=int(len(peaks)),
                        )
                    )
                    by_setting_rep_speed[setting].setdefault(rep, {}).setdefault(speed, []).append(m1_cv)

    detail_path = output_dir / "phase2A_multimetric_detail.json"
    detail_path.write_text(
        json.dumps([row.as_dict() for row in rows], ensure_ascii=True, indent=2),
        encoding="utf-8",
    )

    summary_rows = []
    for setting in sorted(set(r.setting for r in rows)):
        setting_rows = [r for r in rows if r.setting == setting and r.dataset != "aggregate"]
        reps = sorted(set(r.representation for r in setting_rows))
        for rep in reps:
            rep_rows = [r for r in setting_rows if r.representation == rep]
            if not rep_rows:
                continue
            m1 = float(np.nanmean([r.m1_cv for r in rep_rows]))
            m1_iqr = float(np.nanmean([r.m1_iqr_over_median for r in rep_rows]))
            m2_l1 = float(np.nanmean([r.m2_within_record_l1 for r in rep_rows]))
            jsd_mean = float(np.nanmean([r.m2_within_record_jsd_mean for r in rep_rows]))
            jsd_median = float(np.nanmean([r.m2_within_record_jsd_median for r in rep_rows]))
            peak_cv = float(np.nanmean([r.peak_rate_cv for r in rep_rows]))
            speed_means = []
            by_speed = by_setting_rep_speed.get(setting, {}).get(rep, {})
            for speed in ("slow", "normal", "fast"):
                vals = by_speed.get(speed, [])
                if vals:
                    speed_means.append(float(np.mean(vals)))
            if speed_means:
                mean_speed = float(np.mean(speed_means))
                m1_std = float(np.sqrt(np.mean([(v - mean_speed) ** 2 for v in speed_means])))
            else:
                m1_std = float("nan")
            summary_rows.append(
                {
                    "setting": setting,
                    "representation": rep,
                    "m1_cv_mean": m1,
                    "m1_iqr_over_median_mean": m1_iqr,
                    "m2_within_record_l1_mean": m2_l1,
                    "m2_jsd_mean": jsd_mean,
                    "m2_jsd_median": jsd_median,
                    "peak_rate_cv_mean": peak_cv,
                    "m1_cv_std_across_speeds": m1_std,
                }
            )

    # Add win-rate vs magnitude for each setting.
    for setting in sorted(set(r.setting for r in rows)):
        setting_rows = [r for r in rows if r.setting == setting]
        datasets = sorted(set(r.dataset for r in setting_rows))
        for rep in sorted(set(r.representation for r in setting_rows)):
            if rep == "magnitude":
                continue
            wins = {"m1_cv": 0, "m2_l1": 0, "m2_jsd": 0, "peak_cv": 0}
            total = 0
            for dataset in datasets:
                rep_row = next((r for r in setting_rows if r.dataset == dataset and r.representation == rep), None)
                mag_row = next((r for r in setting_rows if r.dataset == dataset and r.representation == "magnitude"), None)
                if not rep_row or not mag_row:
                    continue
                total += 1
                if rep_row.m1_cv < mag_row.m1_cv:
                    wins["m1_cv"] += 1
                if rep_row.m2_within_record_l1 < mag_row.m2_within_record_l1:
                    wins["m2_l1"] += 1
                if rep_row.m2_within_record_jsd_mean < mag_row.m2_within_record_jsd_mean:
                    wins["m2_jsd"] += 1
                if rep_row.peak_rate_cv < mag_row.peak_rate_cv:
                    wins["peak_cv"] += 1
            if total == 0:
                continue
            summary_rows.append(
                {
                    "setting": setting,
                    "representation": rep,
                    "m1_cv_win_rate": wins["m1_cv"] / total,
                    "m2_l1_win_rate": wins["m2_l1"] / total,
                    "m2_jsd_win_rate": wins["m2_jsd"] / total,
                    "peak_rate_cv_win_rate": wins["peak_cv"] / total,
                }
            )

    summary_path = output_dir / "phase2A_multimetric_summary.json"
    summary_path.write_text(json.dumps(summary_rows, ensure_ascii=True, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
