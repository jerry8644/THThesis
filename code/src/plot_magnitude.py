import os
from enum import Enum

import pandas as pd
import matplotlib.pyplot as plt


class WalkingMode(Enum):
    STATIC_10_SEC = "iphone_walk_static_10_sec"
    SLOW_60_SEC = "iphone_walk_slow_60_sec"
    NORMAL_60_SEC = "iphone_walk_normal_60_sec"
    FAST_60_SEC = "iphone_walk_fast_60_sec"


BASE_DIR = "/Users/jerry/Desktop/THThesis/data/raw"
OUTPUT_DIR = "/Users/jerry/Desktop/THThesis/results"


def get_paths(mode: WalkingMode):
    data_dir = os.path.join(BASE_DIR, mode.value)
    csv_path = os.path.join(data_dir, "Raw Data.csv")
    fig_path = os.path.join(OUTPUT_DIR, mode.value, f"{mode.value}.png")
    return data_dir, csv_path, fig_path


def load_signal(csv_path: str):
    df = pd.read_csv(csv_path)

    t = df["Time (s)"].to_numpy()
    t = t - t[0]  # ensure starts from 0

    signal = df["Absolute acceleration (m/s^2)"].to_numpy()
    return t, signal


def plot_magnitude(t, signal, title: str, fig_path: str):
    plt.figure(figsize=(12, 4))
    plt.plot(t, signal, label="Absolute acceleration")
    plt.xlabel("Time (s)")
    plt.ylabel("Acceleration (m/s^2)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    modes = [
        WalkingMode.STATIC_10_SEC,
        WalkingMode.SLOW_60_SEC,
        WalkingMode.NORMAL_60_SEC,
        WalkingMode.FAST_60_SEC,
    ]

    print("=== Plot magnitude ===")
    for mode in modes:
        os.makedirs(os.path.join(OUTPUT_DIR, mode.value), exist_ok=True)
        data_dir, csv_path, fig_path = get_paths(mode)

        if not os.path.exists(csv_path):
            print(f"[SKIP] {mode.value}: CSV not found -> {csv_path}")
            continue

        t, signal = load_signal(csv_path)

        plot_magnitude(
            t=t,
            signal=signal,
            title=f"{mode.value}",
            fig_path=fig_path,
        )

        print(f"[OK] {mode.value} | duration={t[-1]:.2f}s | fig={fig_path}")

    print("Done.")


if __name__ == "__main__":
    main()
