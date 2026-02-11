import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks


def _load_signal(
    csv_path: Path, use_magnitude: bool, shuffle_time: bool
) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    t = df["Time (s)"].to_numpy()
    t = t - t[0]

    if use_magnitude:
        signal = df["Absolute acceleration (m/s^2)"].to_numpy()
    else:
        raise ValueError("Only magnitude signal is supported for now.")

    if shuffle_time:
        rng = np.random.default_rng(0)
        rng.shuffle(signal)
    return t, signal


def _find_extrema(
    t: np.ndarray,
    signal: np.ndarray,
    polarity: str,
    min_separation_sec: float,
) -> np.ndarray:
    if len(t) < 2:
        return np.array([], dtype=int)
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        raise ValueError("Non-positive sampling interval.")

    min_sep = max(1, int(round(min_separation_sec / dt)))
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


def run_phase1_event_proxy(config: Dict[str, object]) -> Dict[str, Path]:
    data_path = Path(str(config["data_path"]))
    csv_path = data_path / "Raw Data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    use_magnitude = bool(config["use_magnitude"])
    shuffle_time = bool(config["shuffle_time"])
    event_type = str(config["event_type"])
    polarity = str(config["polarity"])
    min_separation_sec = float(config["min_separation_sec"])
    reuse_events = bool(config.get("reuse_events", False))
    reuse_events_path = Path(str(config.get("reuse_events_path", "")))
    shuffle_target = str(config.get("shuffle_target", ""))
    shuffle_mode = str(config.get("shuffle_mode", ""))
    null_model_type = str(config.get("null_model_type", ""))
    null_model_rebuild = bool(config.get("null_model_rebuild", False))
    null_model_seed = int(config.get("null_model_seed", 0))
    compute_intervals = bool(config["compute_intervals"])
    outputs = list(config["outputs"])
    out_dir = Path(str(config["output_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)

    if event_type != "local_extrema":
        raise ValueError(f"Unsupported event_proxy.type: {event_type}")

    if not compute_intervals and any(
        out in {"interval_distribution", "interval_time_series"} for out in outputs
    ):
        raise ValueError("analysis.compute_intervals must be true for interval outputs")

    t, signal = _load_signal(
        csv_path, use_magnitude=use_magnitude, shuffle_time=shuffle_time
    )
    event_idx = np.array([], dtype=int)
    if reuse_events:
        if not reuse_events_path.exists():
            raise FileNotFoundError(
                f"reuse_events_path not found: {reuse_events_path}"
            )
        event_times = np.load(reuse_events_path)
    else:
        event_idx = _find_extrema(t, signal, polarity, min_separation_sec)
        event_times = t[event_idx]

    # Save event times for reuse.
    np.save(out_dir / "event_times.npy", event_times)

    if shuffle_target:
        if shuffle_target != "event_times":
            raise ValueError(f"Unsupported shuffle_target: {shuffle_target}")
        if shuffle_mode and shuffle_mode != "permutation":
            raise ValueError(f"Unsupported shuffle_mode: {shuffle_mode}")
        rng = np.random.default_rng(0)
        event_times = rng.permutation(event_times)

    event_times_used = event_times
    intervals_used = np.diff(event_times_used) if len(event_times_used) > 1 else np.array([])

    if null_model_type:
        if null_model_type != "shuffle_intervals":
            raise ValueError(f"Unsupported null_model_type: {null_model_type}")
        if not null_model_rebuild:
            raise ValueError("null_model.rebuild_times must be true for shuffle_intervals")
        event_times_sorted = np.sort(event_times)
        if len(event_times_sorted) < 3:
            raise ValueError("shuffle_intervals requires at least 3 events")
        if not np.all(np.diff(event_times_sorted) > 0):
            raise ValueError("event_times must be strictly increasing for shuffle_intervals")
        intervals = np.diff(event_times_sorted)
        rng = np.random.default_rng(null_model_seed)
        intervals_null = rng.permutation(intervals)
        event_times_null = event_times_sorted[0] + np.concatenate(
            [[0.0], np.cumsum(intervals_null)]
        )
        event_times_used = event_times_null
        intervals_used = intervals_null
    elif shuffle_target == "event_times":
        event_times_used = np.sort(event_times)
        intervals_used = np.diff(event_times_used) if len(event_times_used) > 1 else np.array([])

    produced: Dict[str, Path] = {}

    if "interval_distribution" in outputs:
        out_path = out_dir / "interval_distribution.png"
        plt.figure(figsize=(6, 4))
        plt.hist(intervals_used, bins=50)
        plt.xlabel("Interval (s)")
        plt.ylabel("Count")
        plt.title("Inter-event interval distribution")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        produced["interval_distribution"] = out_path

    if "interval_time_series" in outputs:
        out_path = out_dir / "interval_time_series.png"
        plt.figure(figsize=(8, 3))
        if len(intervals_used) > 0:
            plt.plot(event_times_used[1:], intervals_used, lw=1.0)
        plt.xlabel("Time (s)")
        plt.ylabel("Interval (s)")
        plt.title("Inter-event intervals over time")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        produced["interval_time_series"] = out_path

    meta_path = out_dir / "phase1_event_proxy_meta.json"
    meta = {
        "data_path": str(data_path),
        "use_magnitude": use_magnitude,
        "shuffle_time": shuffle_time,
        "event_type": event_type,
        "polarity": polarity,
        "min_separation_sec": min_separation_sec,
        "reuse_events": reuse_events,
        "reuse_events_path": str(reuse_events_path),
        "shuffle_target": shuffle_target,
        "shuffle_mode": shuffle_mode,
        "null_model_type": null_model_type,
        "null_model_rebuild": null_model_rebuild,
        "null_model_seed": null_model_seed,
        "compute_intervals": compute_intervals,
        "num_events": int(len(event_times_used)),
        "outputs": list(outputs),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=True, indent=2), encoding="utf-8")
    produced["meta"] = meta_path

    return produced
