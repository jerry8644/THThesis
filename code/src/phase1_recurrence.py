import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist


def _load_signal(csv_path: Path, use_magnitude: bool) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    t = df["Time (s)"].to_numpy()
    t = t - t[0]

    if use_magnitude:
        signal = df["Absolute acceleration (m/s^2)"].to_numpy()
    else:
        raise ValueError("Only magnitude signal is supported for now.")

    return t, signal


def _window_signal(
    t: np.ndarray, signal: np.ndarray, window_length_sec: float, step_sec: float
) -> Tuple[np.ndarray, np.ndarray]:
    if len(t) < 2:
        raise ValueError("Signal too short for windowing.")
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        raise ValueError("Non-positive sampling interval.")

    window_len = max(1, int(round(window_length_sec / dt)))
    step_len = max(1, int(round(step_sec / dt)))
    if window_len < 2:
        raise ValueError("Window length too short after discretization.")

    windows = []
    centers = []
    for start in range(0, len(signal) - window_len + 1, step_len):
        end = start + window_len
        windows.append(signal[start:end])
        centers.append(t[start + window_len // 2])

    if not windows:
        raise ValueError("No windows generated with the given parameters.")

    return np.vstack(windows), np.asarray(centers)


def _preprocess_windows(
    windows: np.ndarray, per_window_demean: bool, per_window_normalize: bool
) -> np.ndarray:
    out = windows.astype(float)
    if per_window_demean:
        out = out - out.mean(axis=1, keepdims=True)
    if per_window_normalize:
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        out = out / norms
    return out


def _masked_upper_triangle(
    dist: np.ndarray, ignore_steps: int
) -> np.ndarray:
    n = dist.shape[0]
    mask = np.ones_like(dist, dtype=bool)
    tri = np.triu_indices(n, k=1)
    mask[tri] = False
    if ignore_steps > 0:
        for i in range(n):
            lo = max(0, i - ignore_steps)
            hi = min(n, i + ignore_steps + 1)
            mask[i, lo:hi] = True
    return dist[~mask]


def run_phase1_recurrence(config: Dict[str, object]) -> Dict[str, Path]:
    data_path = Path(str(config["data_path"]))
    csv_path = data_path / "Raw Data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    window_length_sec = float(config["window_length_sec"])
    step_sec = float(config["step_sec"])
    per_window_demean = bool(config["per_window_demean"])
    per_window_normalize = bool(config["per_window_normalize"])
    ignore_nearby_windows_sec = float(config["ignore_nearby_windows_sec"])
    use_magnitude = bool(config["use_magnitude"])
    outputs = config["outputs"]
    out_dir = Path(str(config["output_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)

    t, signal = _load_signal(csv_path, use_magnitude=use_magnitude)
    windows, centers = _window_signal(t, signal, window_length_sec, step_sec)
    windows = _preprocess_windows(windows, per_window_demean, per_window_normalize)

    dist = cdist(windows, windows, metric="euclidean")

    ignore_steps = max(0, int(round(ignore_nearby_windows_sec / step_sec)))
    distances = _masked_upper_triangle(dist, ignore_steps)

    produced = {}
    if "distance_matrix" in outputs:
        out_path = out_dir / "distance_matrix.npy"
        np.save(out_path, dist)
        produced["distance_matrix"] = out_path

    if "distance_distribution" in outputs:
        out_path = out_dir / "distance_distribution.png"
        plt.figure(figsize=(6, 4))
        plt.hist(distances, bins=50)
        plt.xlabel("Shape distance")
        plt.ylabel("Count")
        plt.title("Window shape distance distribution")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        produced["distance_distribution"] = out_path

    if "recurrence_plot" in outputs:
        out_path = out_dir / "recurrence_plot.png"
        plot_dist = dist.copy()
        if ignore_steps > 0:
            for i in range(plot_dist.shape[0]):
                lo = max(0, i - ignore_steps)
                hi = min(plot_dist.shape[0], i + ignore_steps + 1)
                plot_dist[i, lo:hi] = np.nan
        vmax = np.nanpercentile(plot_dist, 95)
        plt.figure(figsize=(6, 5))
        plt.imshow(plot_dist, aspect="auto", cmap="magma", vmin=0, vmax=vmax)
        plt.colorbar(label="Shape distance")
        plt.title("Recurrence visualization (distance heatmap)")
        plt.xlabel("Window index")
        plt.ylabel("Window index")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        produced["recurrence_plot"] = out_path

    # Save metadata for traceability
    meta_path = out_dir / "phase1_recurrence_meta.json"
    meta = {
        "data_path": str(data_path),
        "window_length_sec": window_length_sec,
        "step_sec": step_sec,
        "per_window_demean": per_window_demean,
        "per_window_normalize": per_window_normalize,
        "ignore_nearby_windows_sec": ignore_nearby_windows_sec,
        "use_magnitude": use_magnitude,
        "num_windows": int(windows.shape[0]),
        "window_size": int(windows.shape[1]),
        "outputs": list(outputs),
    }
    meta_path.write_text(
        json_dumps(meta, indent=2), encoding="utf-8"
    )
    produced["meta"] = meta_path

    return produced


def json_dumps(obj: Dict[str, object], indent: int = 2) -> str:
    import json

    return json.dumps(obj, ensure_ascii=True, indent=indent)
