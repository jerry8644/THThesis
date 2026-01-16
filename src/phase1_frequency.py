import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import detrend as scipy_detrend
from scipy.signal import butter, filtfilt
from scipy.signal import welch


def _load_signal(csv_path: Path, use_magnitude: bool) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    t = df["Time (s)"].to_numpy()
    t = t - t[0]

    if use_magnitude:
        signal = df["Absolute acceleration (m/s^2)"].to_numpy()
    else:
        raise ValueError("Only magnitude signal is supported for now.")

    return t, signal


def _prepare_signal(
    signal: np.ndarray,
    do_detrend: bool,
    normalize: bool,
    bandpass_hz: Tuple[float, float] | None,
    fs_hz: float,
) -> np.ndarray:
    out = signal.astype(float)
    if do_detrend:
        out = scipy_detrend(out, type="linear")
    if bandpass_hz is not None:
        low, high = bandpass_hz
        if not (0 < low < high < fs_hz / 2):
            raise ValueError("bandpass_hz must be within (0, Nyquist).")
        b, a = butter(4, [low / (fs_hz / 2), high / (fs_hz / 2)], btype="band")
        out = filtfilt(b, a, out)
    if normalize:
        std = np.std(out)
        if std > 0:
            out = out / std
    return out


def run_phase1_frequency(config: Dict[str, object]) -> Dict[str, Path]:
    data_path = Path(str(config["data_path"]))
    csv_path = data_path / "Raw Data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    use_magnitude = bool(config["use_magnitude"])
    do_detrend = bool(config["detrend"])
    normalize = bool(config["normalize"])
    bandpass_raw = config.get("bandpass_hz", "")
    method = str(config["method"])
    window_sec = float(config["window_sec"])
    overlap = float(config["overlap"])
    outputs = list(config["outputs"])
    out_dir = Path(str(config["output_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)

    if method != "power_spectrum":
        raise ValueError(f"Unsupported analysis.method: {method}")
    if not (0 <= overlap < 1):
        raise ValueError("analysis.overlap must be in [0, 1)")

    t, signal = _load_signal(csv_path, use_magnitude=use_magnitude)
    if len(t) < 2:
        raise ValueError("Signal too short for frequency analysis.")
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        raise ValueError("Non-positive sampling interval.")
    fs = 1.0 / dt

    bandpass_hz = None
    if isinstance(bandpass_raw, (list, tuple)) and len(bandpass_raw) == 2:
        bandpass_hz = (float(bandpass_raw[0]), float(bandpass_raw[1]))
    elif isinstance(bandpass_raw, str) and bandpass_raw:
        parts = [p for p in bandpass_raw.strip("[]").split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError("preprocessing.bandpass_hz must be [low, high]")
        bandpass_hz = (float(parts[0]), float(parts[1]))
    elif bandpass_raw not in ("", None):
        raise ValueError("preprocessing.bandpass_hz must be [low, high]")

    signal = _prepare_signal(
        signal,
        do_detrend=do_detrend,
        normalize=normalize,
        bandpass_hz=bandpass_hz,
        fs_hz=fs,
    )

    nperseg = max(2, int(round(window_sec * fs)))
    noverlap = int(round(nperseg * overlap))
    if noverlap >= nperseg:
        raise ValueError("analysis.overlap too large for window length.")

    freqs, psd = welch(signal, fs=fs, nperseg=nperseg, noverlap=noverlap)

    produced: Dict[str, Path] = {}
    if "power_spectrum" in outputs:
        out_path = out_dir / "power_spectrum.png"
        plt.figure(figsize=(6, 4))
        plt.semilogy(freqs, psd)
        plt.xlim(0, 5)
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Power")
        plt.title("Power spectrum (Welch)")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        produced["power_spectrum"] = out_path

    meta_path = out_dir / "phase1_frequency_meta.json"
    meta = {
        "data_path": str(data_path),
        "use_magnitude": use_magnitude,
        "detrend": do_detrend,
        "normalize": normalize,
        "bandpass_hz": bandpass_hz,
        "method": method,
        "window_sec": window_sec,
        "overlap": overlap,
        "fs_hz": fs,
        "nperseg": nperseg,
        "noverlap": noverlap,
        "outputs": list(outputs),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=True, indent=2), encoding="utf-8")
    produced["meta"] = meta_path

    return produced
