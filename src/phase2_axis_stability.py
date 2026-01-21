import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks


_SPEED_ALIASES = {
    "walking_slow": "iphone_walk_slow_60_sec",
    "walking_normal": "iphone_walk_normal_60_sec",
    "walking_fast": "iphone_walk_fast_60_sec",
    "slow": "iphone_walk_slow_60_sec",
    "normal": "iphone_walk_normal_60_sec",
    "fast": "iphone_walk_fast_60_sec",
}


@dataclass(frozen=True)
class HistogramSpec:
    min_sec: float
    max_sec: float
    num_bins: int

    def bins(self) -> np.ndarray:
        return np.linspace(self.min_sec, self.max_sec, self.num_bins + 1)


def _find_column(df: pd.DataFrame, prefix: str) -> Optional[str]:
    prefix_lower = prefix.lower()
    for col in df.columns:
        if col.lower().startswith(prefix_lower):
            return col
    return None


def _load_signal(csv_path: Path, representation: str) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    time_col = _find_column(df, "Time (s)") or _find_column(df, "Time")
    if not time_col:
        raise ValueError("Missing time column in CSV.")
    t = df[time_col].to_numpy()
    t = t - t[0]

    ax_col = _find_column(df, "Linear Acceleration x")
    ay_col = _find_column(df, "Linear Acceleration y")
    az_col = _find_column(df, "Linear Acceleration z")
    abs_col = _find_column(df, "Absolute acceleration")

    if representation == "magnitude":
        if abs_col:
            signal = df[abs_col].to_numpy()
        else:
            if not (ax_col and ay_col and az_col):
                raise ValueError("Missing acceleration axis columns for magnitude.")
            ax = df[ax_col].to_numpy()
            ay = df[ay_col].to_numpy()
            az = df[az_col].to_numpy()
            signal = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
    elif representation.startswith("axis:"):
        if not (ax_col and ay_col and az_col):
            raise ValueError("Missing acceleration axis columns for axis representation.")
        axis = representation.split(":", 1)[1]
        if axis == "x":
            signal = df[ax_col].to_numpy()
        elif axis == "y":
            signal = df[ay_col].to_numpy()
        elif axis == "z":
            signal = df[az_col].to_numpy()
        else:
            raise ValueError(f"Unsupported axis representation: {representation}")
    elif representation.startswith("plane:"):
        if not (ax_col and ay_col and az_col):
            raise ValueError("Missing acceleration axis columns for plane representation.")
        plane = representation.split(":", 1)[1]
        ax = df[ax_col].to_numpy()
        ay = df[ay_col].to_numpy()
        az = df[az_col].to_numpy()
        if plane == "xy":
            signal = np.sqrt(ax ** 2 + ay ** 2)
        elif plane == "xz":
            signal = np.sqrt(ax ** 2 + az ** 2)
        elif plane == "yz":
            signal = np.sqrt(ay ** 2 + az ** 2)
        else:
            raise ValueError(f"Unsupported plane representation: {representation}")
    elif representation == "pca1":
        if not (ax_col and ay_col and az_col):
            raise ValueError("Missing acceleration axis columns for pca1 representation.")
        ax = df[ax_col].to_numpy()
        ay = df[ay_col].to_numpy()
        az = df[az_col].to_numpy()
        mat = np.column_stack([ax, ay, az]).astype(float)
        mat = mat - np.mean(mat, axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(mat, full_matrices=False)
        signal = mat @ vh[0]
    else:
        raise ValueError(f"Unsupported representation: {representation}")

    return t, signal


def _sampling_rate(t: np.ndarray) -> float:
    if len(t) < 2:
        raise ValueError("Insufficient samples to estimate sampling rate.")
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        raise ValueError("Non-positive sampling interval.")
    return 1.0 / dt


def _find_extrema_indices(
    signal: np.ndarray,
    fs: float,
    polarity: str,
    min_separation_sec: float,
) -> np.ndarray:
    min_sep = max(1, int(round(min_separation_sec * fs)))
    polarity = polarity.lower()
    if polarity not in {"positive", "negative", "both"}:
        raise ValueError(f"Unsupported polarity: {polarity}")

    peaks_pos = np.array([], dtype=int)
    peaks_neg = np.array([], dtype=int)

    if polarity in {"positive", "both"}:
        peaks_pos, _ = find_peaks(signal, distance=min_sep)
    if polarity in {"negative", "both"}:
        peaks_neg, _ = find_peaks(-signal, distance=min_sep)

    if polarity == "positive":
        return peaks_pos
    if polarity == "negative":
        return peaks_neg
    return np.sort(np.concatenate([peaks_pos, peaks_neg]))


def _metric_m1_intervals(t_peaks: np.ndarray) -> Tuple[float, float]:
    dt = np.diff(t_peaks)
    if len(dt) == 0:
        return np.nan, np.nan
    mean = float(np.mean(dt))
    cv = float(np.std(dt) / mean) if mean > 0 else np.nan
    iqr = float(np.percentile(dt, 75) - np.percentile(dt, 25))
    med = float(np.median(dt))
    iqr_over_med = float(iqr / med) if med > 0 else np.nan
    return cv, iqr_over_med


def _metric_m2_within_record(
    t_peaks: np.ndarray,
    t_total: float,
    segment_length_sec: float,
    hist_spec: HistogramSpec,
) -> float:
    if segment_length_sec <= 0:
        return np.nan
    nseg = int(t_total // segment_length_sec)
    if nseg < 2:
        return np.nan

    bins = hist_spec.bins()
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

    if len(hists) < 2:
        return np.nan

    total = 0.0
    count = 0
    for i in range(len(hists)):
        for j in range(i + 1, len(hists)):
            total += float(np.sum(np.abs(hists[i] - hists[j])))
            count += 1
    return float(total / count) if count else np.nan


def _metric_m3_cross_speed_ratio(m1_by_speed: Dict[str, List[float]]) -> float:
    within_vars: List[float] = []
    mean_vals: List[float] = []
    for speed, values in m1_by_speed.items():
        vals = [v for v in values if not np.isnan(v)]
        if not vals:
            continue
        mean_vals.append(float(np.mean(vals)))
        within_vars.append(float(np.var(vals)))
    if not mean_vals:
        return np.nan
    within = float(np.mean(within_vars)) if within_vars else np.nan
    between = float(np.var(mean_vals))
    if within is None or within <= 0:
        return np.nan
    return float(between / within)


def _speed_from_dataset(name: str) -> str:
    lower = name.lower()
    if "slow" in lower:
        return "slow"
    if "normal" in lower:
        return "normal"
    if "fast" in lower:
        return "fast"
    return "unknown"


def _normalize_dataset_list(datasets: Sequence[str]) -> List[str]:
    normalized = []
    for item in datasets:
        key = item.strip()
        if key in _SPEED_ALIASES:
            normalized.append(_SPEED_ALIASES[key])
        else:
            normalized.append(key)
    return normalized


def run_phase2_axis_stability(config: Dict[str, object]) -> Dict[str, Path]:
    datasets_in = config.get("datasets", [])
    if isinstance(datasets_in, str):
        datasets = [datasets_in]
    else:
        datasets = list(datasets_in)
    if not datasets:
        datasets = [
            "iphone_walk_slow_60_sec",
            "iphone_walk_normal_60_sec",
            "iphone_walk_fast_60_sec",
        ]
    datasets = _normalize_dataset_list(datasets)

    representations_in = config.get("representations", [])
    if isinstance(representations_in, str):
        representations = [representations_in]
    else:
        representations = list(representations_in)
    if not representations:
        representations = ["magnitude", "axis:x", "axis:y", "axis:z"]

    polarity = str(config.get("event_polarity", "both"))
    min_separation_sec = float(config.get("event_min_separation_sec", 0.15))
    segment_length_sec = float(config.get("segment_length_sec", 10.0))

    hist_spec = HistogramSpec(
        min_sec=float(config.get("hist_min_sec", 0.0)),
        max_sec=float(config.get("hist_max_sec", 3.0)),
        num_bins=int(config.get("hist_num_bins", 50)),
    )

    output_dir = Path(str(config["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_requested = set(config.get("plots", []))

    rows: List[Dict[str, object]] = []
    dt_values: Dict[Tuple[str, str], List[np.ndarray]] = {}
    m1_cv_by_rep_speed: Dict[str, Dict[str, List[float]]] = {
        rep: {} for rep in representations
    }

    for dataset in datasets:
        data_path = Path("data/raw") / dataset
        csv_path = data_path / "Raw Data.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")

        speed = _speed_from_dataset(dataset)
        for rep in representations:
            t, signal = _load_signal(csv_path, rep)
            fs = _sampling_rate(t)
            peaks = _find_extrema_indices(
                signal, fs=fs, polarity=polarity, min_separation_sec=min_separation_sec
            )
            t_peaks = t[peaks] if len(peaks) else np.array([])
            m1_cv, m1_iqr_over_med = _metric_m1_intervals(t_peaks)
            m2_within = _metric_m2_within_record(
                t_peaks, t_total=float(t[-1]), segment_length_sec=segment_length_sec, hist_spec=hist_spec
            )

            dt = np.diff(t_peaks)
            dt_values.setdefault((speed, rep), []).append(dt)
            m1_cv_by_rep_speed.setdefault(rep, {}).setdefault(speed, []).append(m1_cv)

            rows.append(
                {
                    "representation": rep,
                    "speed": speed,
                    "dataset": dataset,
                    "m1_cv": m1_cv,
                    "m1_iqr_over_median": m1_iqr_over_med,
                    "m2_within_record_l1": m2_within,
                    "num_peaks": int(len(peaks)),
                    "segment_length_sec": segment_length_sec,
                }
            )

    cross_speed_ratios: Dict[str, float] = {}
    for rep in representations:
        ratio = _metric_m3_cross_speed_ratio(m1_cv_by_rep_speed.get(rep, {}))
        cross_speed_ratios[rep] = ratio
        rows.append(
            {
                "representation": rep,
                "speed": "all",
                "dataset": "aggregate",
                "m1_cv": np.nan,
                "m1_iqr_over_median": np.nan,
                "m2_within_record_l1": np.nan,
                "cross_speed_ratio": ratio,
                "num_peaks": np.nan,
                "segment_length_sec": segment_length_sec,
            }
        )

    csv_path = output_dir / "phase2_axis_stability_metrics.csv"
    json_path = output_dir / "phase2_axis_stability_metrics.json"

    fieldnames = list(rows[0].keys()) if rows else []
    if "cross_speed_ratio" not in fieldnames:
        fieldnames.append("cross_speed_ratio")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            if "cross_speed_ratio" not in row:
                row = {**row, "cross_speed_ratio": np.nan}
            writer.writerow(row)

    json_path.write_text(json.dumps(rows, ensure_ascii=True, indent=2), encoding="utf-8")

    produced: Dict[str, Path] = {"metrics_csv": csv_path, "metrics_json": json_path}

    if plots_requested:
        plots_dir = output_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        if "delta_t_hist_overlay" in plots_requested:
            bins = hist_spec.bins()
            for speed in sorted({s for s, _ in dt_values.keys()}):
                plt.figure(figsize=(7, 4))
                for rep in representations:
                    all_dt = np.concatenate(dt_values.get((speed, rep), [])) if dt_values.get((speed, rep)) else np.array([])
                    if len(all_dt) == 0:
                        continue
                    plt.hist(all_dt, bins=bins, alpha=0.4, label=rep)
                plt.xlabel("Delta t (s)")
                plt.ylabel("Count")
                plt.title(f"Delta t distribution overlay ({speed})")
                plt.legend()
                plt.tight_layout()
                out_path = plots_dir / f"delta_t_hist_overlay_{speed}.png"
                plt.savefig(out_path, dpi=150)
                plt.close()

        if "m1_vs_speed" in plots_requested:
            speeds = ["slow", "normal", "fast"]
            plt.figure(figsize=(6, 4))
            for rep in representations:
                y_vals = []
                for speed in speeds:
                    vals = m1_cv_by_rep_speed.get(rep, {}).get(speed, [])
                    vals = [v for v in vals if not np.isnan(v)]
                    y_vals.append(float(np.mean(vals)) if vals else np.nan)
                plt.plot(speeds, y_vals, marker="o", label=rep)
            plt.xlabel("Speed")
            plt.ylabel("M1 CV")
            plt.title("M1 CV vs speed")
            plt.legend()
            plt.tight_layout()
            out_path = plots_dir / "m1_cv_vs_speed.png"
            plt.savefig(out_path, dpi=150)
            plt.close()

        produced["plots_dir"] = plots_dir

    meta = {
        "datasets": datasets,
        "representations": representations,
        "event_polarity": polarity,
        "event_min_separation_sec": min_separation_sec,
        "segment_length_sec": segment_length_sec,
        "histogram": {
            "min_sec": hist_spec.min_sec,
            "max_sec": hist_spec.max_sec,
            "num_bins": hist_spec.num_bins,
        },
        "plots": list(plots_requested),
    }
    meta_path = output_dir / "phase2_axis_stability_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=True, indent=2), encoding="utf-8")
    produced["meta"] = meta_path

    return produced
