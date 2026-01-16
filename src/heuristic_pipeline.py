# Phase 1 + Phase 2: Heuristic Gait Event Detection & Pseudo-Label Filtering
# --------------------------------------------------
# Phase 1:
#   Rule 1: Amplitude-based noise rejection (STATIC reference)
#   Rule 3: Consistency-based high-confidence clustering
#
# Phase 2 (improved, more defensible):
#   A) Walking-bout segmentation (split by large temporal gaps)
#   B) Per-bout temporal sanity (IQR bounds computed per bout)
#   C) Bidirectional Δt check (each event needs reasonable prev & next spacing)
#
# Outputs (per dataset folder):
#   - *_phase1_events.csv
#   - *_pseudo_labels.csv
#   - *_phase1_overlay.png
#   - *_pseudo_overlay.png
#   - *_dt_phase1.png
#   - *_dt_pseudo.png
# --------------------------------------------------

import os
from enum import Enum
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks


class WalkingMode(Enum):
    STATIC_10_SEC = "iphone_walk_static_10_sec"
    SLOW_60_SEC = "iphone_walk_slow_60_sec"
    NORMAL_60_SEC = "iphone_walk_normal_60_sec"
    FAST_60_SEC = "iphone_walk_fast_60_sec"


BASE_DIR = "/Users/jerry/Desktop/THThesis/data/raw"
OUTPUT_DIR = "/Users/jerry/Desktop/THThesis/results"


# -------------------------
# IO
# -------------------------
def load_signal(csv_path: str):
    df = pd.read_csv(csv_path)
    t = df["Time (s)"].to_numpy()
    t = t - t[0]
    signal = df["Absolute acceleration (m/s^2)"].to_numpy()
    return t, signal


def compute_static_noise_threshold(static_csv_path: str):
    _, signal = load_signal(static_csv_path)
    peaks, _ = find_peaks(signal)
    peak_vals = signal[peaks]
    return {
        "p95": float(np.percentile(peak_vals, 95)),
        "p99": float(np.percentile(peak_vals, 99)),
        "max": float(np.max(peak_vals)),
        "num_peaks": int(len(peaks)),
    }


# -------------------------
# Phase 1 (Rule 3): consistency clustering
# -------------------------
def assign_high_confidence(peaks_t: np.ndarray, min_cluster_size: int = 3):
    """
    Simple clustering: if inter-event gaps stay below 2 * median_dt, treat as a cluster.
    Keep clusters with size >= min_cluster_size.
    Returns indices into peaks_t.
    """
    if len(peaks_t) < min_cluster_size:
        return np.array([], dtype=int)

    dt = np.diff(peaks_t)
    if len(dt) == 0:
        return np.array([], dtype=int)

    median_dt = np.median(dt)

    clusters = []
    current = [0]
    for i in range(1, len(peaks_t)):
        if peaks_t[i] - peaks_t[i - 1] < 2.0 * median_dt:
            current.append(i)
        else:
            clusters.append(current)
            current = [i]
    clusters.append(current)

    keep = []
    for c in clusters:
        if len(c) >= min_cluster_size:
            keep.extend(c)

    return np.array(keep, dtype=int)


# -------------------------
# Phase 2: improved filtering
# -------------------------
def segment_bouts(
    peaks_t: np.ndarray, gap_factor: float = 2.5, min_bout_events: int = 5
):
    """
    Split events into walking bouts by detecting large temporal gaps.
    Large gap threshold is defined relative to the median Δt of the sequence.

    Returns a list of (start_idx, end_idx) over peaks_t (inclusive indices).
    """
    if len(peaks_t) < min_bout_events:
        return []

    dt = np.diff(peaks_t)
    if len(dt) == 0:
        return []

    median_dt = np.median(dt)
    gap_threshold = gap_factor * median_dt

    boundaries = [0]
    for i, d in enumerate(dt, start=1):
        if d > gap_threshold:
            boundaries.append(i)
    boundaries.append(len(peaks_t))

    bouts = []
    for b0, b1 in zip(boundaries[:-1], boundaries[1:]):
        if (b1 - b0) >= min_bout_events:
            bouts.append((b0, b1 - 1))  # inclusive end
    return bouts


def iqr_bounds(x: np.ndarray, k: float = 1.5):
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    return float(lower), float(upper)


def refine_bout_bidirectional(
    peaks_t: np.ndarray, bout_start: int, bout_end: int, iqr_k: float = 1.5
):
    """
    Per-bout temporal sanity:
      - compute dt within this bout
      - compute IQR bounds (per bout)
      - keep events whose prev and next Δt are both within bounds
    Returns indices into peaks_t.
    """
    idx = np.arange(bout_start, bout_end + 1)
    if len(idx) < 3:
        return np.array([], dtype=int)

    t_bout = peaks_t[idx]
    dt = np.diff(t_bout)

    # If dt distribution is degenerate, keep the whole bout
    if len(dt) < 2:
        return idx

    lower, upper = iqr_bounds(dt, k=iqr_k)

    keep_local = []

    # For each event in the bout, check prev and next spacing when available
    for j in range(len(t_bout)):
        ok_prev = True
        ok_next = True

        if j > 0:
            d_prev = t_bout[j] - t_bout[j - 1]
            ok_prev = lower <= d_prev <= upper

        if j < len(t_bout) - 1:
            d_next = t_bout[j + 1] - t_bout[j]
            ok_next = lower <= d_next <= upper

        # We require BOTH sides to be reasonable for internal points.
        # For endpoints, only the available side is checked.
        if ok_prev and ok_next:
            keep_local.append(idx[j])

    # Optional: require at least a minimal contiguous run after filtering
    if len(keep_local) < 3:
        return np.array([], dtype=int)

    return np.array(keep_local, dtype=int)


def plot_dt_hist(dt: np.ndarray, title: str, out_path: str):
    plt.figure(figsize=(6, 4))
    plt.hist(dt, bins=40)
    plt.xlabel("Δt (s)")
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_overlay(t, signal, event_idx, title: str, out_path: str, marker_label: str):
    plt.figure(figsize=(12, 4))
    plt.plot(t, signal, alpha=0.7, label="signal")
    if len(event_idx) > 0:
        plt.scatter(
            t[event_idx], signal[event_idx], c="black", s=20, label=marker_label
        )
    plt.title(title)
    plt.xlabel("Time (s)")
    plt.ylabel("Acceleration (m/s^2)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# -------------------------
# Main
# -------------------------
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    modes = [
        WalkingMode.STATIC_10_SEC,
        WalkingMode.SLOW_60_SEC,
        WalkingMode.NORMAL_60_SEC,
        WalkingMode.FAST_60_SEC,
    ]

    # STATIC baseline
    static_csv = os.path.join(BASE_DIR, WalkingMode.STATIC_10_SEC.value, "Raw Data.csv")
    if not os.path.exists(static_csv):
        raise FileNotFoundError(f"STATIC CSV not found: {static_csv}")

    noise = compute_static_noise_threshold(static_csv)
    noise_p99 = noise["p99"]

    print("\n=== STATIC noise baseline ===")
    print(noise)
    print("\n=== Phase 1 + Phase 2 Pipeline (improved) ===")

    for mode in modes:
        data_dir = os.path.join(BASE_DIR, mode.value)
        out_dir = os.path.join(OUTPUT_DIR, mode.value)
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(data_dir, "Raw Data.csv")

        if not os.path.exists(csv_path):
            print(f"[SKIP] {mode.value} (CSV not found)")
            continue

        t, signal = load_signal(csv_path)

        # -----------------
        # Raw peaks
        # -----------------
        raw_peaks, _ = find_peaks(signal)

        # -----------------
        # Phase 1 - Rule 1: amplitude gate
        # -----------------
        rule1_peaks = raw_peaks[signal[raw_peaks] >= noise_p99]
        rule1_times = t[rule1_peaks]

        # -----------------
        # Phase 1 - Rule 3: consistency clustering
        # -----------------
        hc_idx = assign_high_confidence(rule1_times, min_cluster_size=3)
        hc_peaks = rule1_peaks[hc_idx]
        hc_times = t[hc_peaks]

        # Save Phase 1 events
        phase1_df = pd.DataFrame(
            {
                "time": hc_times,
                "amplitude": signal[hc_peaks],
                "source": "phase1_high_conf",
            }
        )
        phase1_path = os.path.join(out_dir, f"{mode.value}_phase1_events.csv")
        phase1_df.to_csv(phase1_path, index=False)

        # Phase 1 diagnostics
        dt_phase1 = np.diff(hc_times) if len(hc_times) > 1 else np.array([])
        plot_dt_hist(
            dt_phase1,
            title=f"{mode.value} | Δt (Phase 1 high-conf)",
            out_path=os.path.join(out_dir, f"{mode.value}_dt_phase1.png"),
        )
        plot_overlay(
            t,
            signal,
            hc_peaks,
            title=f"{mode.value} | Phase 1 high-confidence events",
            out_path=os.path.join(out_dir, f"{mode.value}_phase1_overlay.png"),
            marker_label="phase1 high-conf",
        )

        # -----------------
        # Phase 2 (improved)
        #   A) Segment into bouts
        #   B) Refine each bout with per-bout IQR + bidirectional Δt check
        # -----------------
        pseudo_keep = []

        bouts = segment_bouts(hc_times, gap_factor=2.5, min_bout_events=5)
        for b0, b1 in bouts:
            keep_idx = refine_bout_bidirectional(hc_times, b0, b1, iqr_k=1.5)
            if len(keep_idx) > 0:
                pseudo_keep.extend(list(keep_idx))

        pseudo_keep = np.array(sorted(set(pseudo_keep)), dtype=int)

        pseudo_peaks = (
            hc_peaks[pseudo_keep] if len(pseudo_keep) > 0 else np.array([], dtype=int)
        )
        pseudo_times = t[pseudo_peaks] if len(pseudo_peaks) > 0 else np.array([])

        # Phase 2 diagnostics
        dt_pseudo = np.diff(pseudo_times) if len(pseudo_times) > 1 else np.array([])
        plot_dt_hist(
            dt_pseudo,
            title=f"{mode.value} | Δt (Phase 2 pseudo labels)",
            out_path=os.path.join(out_dir, f"{mode.value}_dt_pseudo.png"),
        )
        plot_overlay(
            t,
            signal,
            pseudo_peaks,
            title=f"{mode.value} | Phase 2 pseudo labels (final)",
            out_path=os.path.join(out_dir, f"{mode.value}_pseudo_overlay.png"),
            marker_label="pseudo labels",
        )

        # Save Phase 2 pseudo labels
        pseudo_df = pd.DataFrame(
            {
                "time": pseudo_times,
                "amplitude": signal[pseudo_peaks] if len(pseudo_peaks) > 0 else [],
                "label": "gait_event",
            }
        )
        pseudo_path = os.path.join(out_dir, f"{mode.value}_pseudo_labels.csv")
        pseudo_df.to_csv(pseudo_path, index=False)

        print(
            f"[OK] {mode.value} | raw={len(raw_peaks)} | "
            f"phase1={len(hc_peaks)} | bouts={len(bouts)} | pseudo={len(pseudo_peaks)}"
        )

    print("\nPipeline finished. Pseudo labels ready for training.")


if __name__ == "__main__":
    main()
