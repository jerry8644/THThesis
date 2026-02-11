#!/usr/bin/env python3
"""Phase 2-B completeness run: extra metrics + sensitivity sweeps (local)."""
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


def _shuffle_within_windows(t: np.ndarray, signal: np.ndarray, window_sec: float) -> np.ndarray:
    shuffled = signal.copy()
    start = float(t[0])
    end = float(t[-1])
    while start < end:
        stop = start + window_sec
        idx = np.where((t >= start) & (t < stop))[0]
        if len(idx) > 1:
            shuffled[idx] = np.random.permutation(shuffled[idx])
        start = stop
    return shuffled


def _random_peaks_from_counts(
    t: np.ndarray,
    peaks: np.ndarray,
    window_sec: float,
) -> np.ndarray:
    start = float(t[0])
    end = float(t[-1])
    random_times: List[float] = []
    while start < end:
        stop = start + window_sec
        in_window = (t[peaks] >= start) & (t[peaks] < stop)
        count = int(np.sum(in_window))
        if count > 0:
            random_times.extend(np.random.uniform(start, stop, size=count).tolist())
        start = stop
    if not random_times:
        return np.array([])
    return np.sort(np.array(random_times, dtype=float))


@dataclass
class MetricRow:
    setting: str
    polarity: str
    representation: str
    speed: str
    dataset: str
    m1_cv: float
    m1_iqr_over_median: float
    m2_within_record_l1: float
    m2_jsd_mean: float
    m2_jsd_median: float
    peak_rate_cv: float
    num_peaks: int

    def as_dict(self) -> Dict[str, object]:
        return {
            "setting": self.setting,
            "polarity": self.polarity,
            "representation": self.representation,
            "speed": self.speed,
            "dataset": self.dataset,
            "m1_cv": self.m1_cv,
            "m1_iqr_over_median": self.m1_iqr_over_median,
            "m2_within_record_l1": self.m2_within_record_l1,
            "m2_jsd_mean": self.m2_jsd_mean,
            "m2_jsd_median": self.m2_jsd_median,
            "peak_rate_cv": self.peak_rate_cv,
            "num_peaks": self.num_peaks,
        }


def main() -> None:
    datasets = _scan_datasets()
    if not datasets:
        raise ValueError("No datasets found under data/raw")

    representations = ["magnitude"]
    polarities = ["positive", "negative", "both"]
    min_seps = [0.10, 0.15, 0.20]
    seg_lengths = [8, 10, 12]

    hist_spec = HistogramSpec(min_sec=0.0, max_sec=3.0, num_bins=50)
    bins = hist_spec.bins()

    output_dir = Path("results") / "phase2B_completeness"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[MetricRow] = []
    summary: List[Dict[str, object]] = []
    m1_by_setting_rep_speed: Dict[str, Dict[str, Dict[str, List[float]]]] = {}

    for polarity in polarities:
        for min_sep in min_seps:
            for seg in seg_lengths:
                setting = f"{polarity}_sep{min_sep:.2f}_seg{seg}"
                m1_by_setting_rep_speed.setdefault(setting, {})
                for dataset in datasets:
                    csv_path = Path("data/raw") / dataset / "Raw Data.csv"
                    for rep in representations:
                        t, signal = _load_signal(csv_path, rep)
                        fs = float(1.0 / np.mean(np.diff(t)))
                        peaks = _find_extrema_indices(
                            signal,
                            fs=fs,
                            polarity=polarity,
                            min_separation_sec=min_sep,
                        )
                        t_peaks = t[peaks] if len(peaks) else np.array([])
                        m1_cv, m1_iqr = _metric_m1_intervals(t_peaks)
                        m2_l1 = _metric_m2_within_record(
                            t_peaks,
                            t_total=float(t[-1]),
                            segment_length_sec=float(seg),
                            hist_spec=hist_spec,
                        )
                        hists = _histograms_per_window(t_peaks, float(t[-1]), float(seg), bins)
                        jsd_mean, jsd_median = _mean_jsd(hists)
                        peak_cv = _peak_rate_cv(t_peaks, float(t[-1]), float(seg))
                        speed = _speed_from_dataset(dataset)
                        rows.append(
                            MetricRow(
                                setting=setting,
                                polarity=polarity,
                                representation=rep,
                                speed=speed,
                                dataset=dataset,
                                m1_cv=m1_cv,
                                m1_iqr_over_median=m1_iqr,
                                m2_within_record_l1=m2_l1,
                                m2_jsd_mean=jsd_mean,
                                m2_jsd_median=jsd_median,
                                peak_rate_cv=peak_cv,
                                num_peaks=int(len(peaks)),
                            )
                        )
                        m1_by_setting_rep_speed.setdefault(setting, {}).setdefault(rep, {}).setdefault(speed, []).append(m1_cv)

    # Summary + cross-speed ratio
    for setting in sorted(set(r.setting for r in rows)):
        for rep in representations:
            rep_rows = [r for r in rows if r.setting == setting and r.representation == rep]
            if not rep_rows:
                continue
            m1 = float(np.nanmean([r.m1_cv for r in rep_rows]))
            m1_iqr = float(np.nanmean([r.m1_iqr_over_median for r in rep_rows]))
            m2_l1 = float(np.nanmean([r.m2_within_record_l1 for r in rep_rows]))
            jsd_mean = float(np.nanmean([r.m2_jsd_mean for r in rep_rows]))
            jsd_median = float(np.nanmean([r.m2_jsd_median for r in rep_rows]))
            peak_cv = float(np.nanmean([r.peak_rate_cv for r in rep_rows]))
            cross = _metric_m3_cross_speed_ratio(m1_by_setting_rep_speed.get(setting, {}).get(rep, {}))
            summary.append(
                {
                    "setting": setting,
                    "representation": rep,
                    "m1_cv_mean": m1,
                    "m1_iqr_over_median_mean": m1_iqr,
                    "m2_within_record_l1_mean": m2_l1,
                    "m2_jsd_mean": jsd_mean,
                    "m2_jsd_median": jsd_median,
                    "peak_rate_cv_mean": peak_cv,
                    "cross_speed_ratio": cross,
                }
            )

    # Baseline negative controls (polarity=both, min_sep=0.15, seg=10)
    controls: Dict[str, List[Dict[str, object]]] = {"shuffled": [], "random": []}
    baseline_setting = "both_sep0.15_seg10"
    for dataset in datasets:
        csv_path = Path("data/raw") / dataset / "Raw Data.csv"
        t, signal = _load_signal(csv_path, "magnitude")
        fs = float(1.0 / np.mean(np.diff(t)))
        peaks = _find_extrema_indices(signal, fs=fs, polarity="both", min_separation_sec=0.15)
        shuffled = _shuffle_within_windows(t, signal, 10.0)
        peaks_shuffled = _find_extrema_indices(shuffled, fs=fs, polarity="both", min_separation_sec=0.15)
        random_times = _random_peaks_from_counts(t, peaks, 10.0)
        for label, t_peaks in [("shuffled", t[peaks_shuffled]), ("random", random_times)]:
            m1_cv, m1_iqr = _metric_m1_intervals(t_peaks)
            m2_l1 = _metric_m2_within_record(t_peaks, float(t[-1]), 10.0, hist_spec)
            hists = _histograms_per_window(t_peaks, float(t[-1]), 10.0, bins)
            jsd_mean, jsd_median = _mean_jsd(hists)
            peak_cv = _peak_rate_cv(t_peaks, float(t[-1]), 10.0)
            controls[label].append(
                {
                    "setting": baseline_setting,
                    "dataset": dataset,
                    "m1_cv": m1_cv,
                    "m1_iqr_over_median": m1_iqr,
                    "m2_within_record_l1": m2_l1,
                    "m2_jsd_mean": jsd_mean,
                    "m2_jsd_median": jsd_median,
                    "peak_rate_cv": peak_cv,
                }
            )

    detail_path = output_dir / "phase2B_completeness_detail.json"
    summary_path = output_dir / "phase2B_completeness_summary.json"
    controls_path = output_dir / "phase2B_completeness_controls.json"
    detail_path.write_text(json.dumps([r.as_dict() for r in rows], ensure_ascii=True, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")
    controls_path.write_text(json.dumps(controls, ensure_ascii=True, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
