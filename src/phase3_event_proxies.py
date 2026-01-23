from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt, find_peaks, hilbert, welch


def demean_and_scale(sig: np.ndarray) -> np.ndarray:
    x = sig.astype(float) - float(np.mean(sig))
    s = float(np.std(x))
    if s > 0:
        x = x / s
    return x


def bandpass(sig: np.ndarray, fs: float, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:
    if not (0 < low_hz < high_hz < fs / 2):
        raise ValueError("Invalid bandpass range.")
    b, a = butter(order, [low_hz / (fs / 2), high_hz / (fs / 2)], btype="band")
    return filtfilt(b, a, sig.astype(float))


def _interp_crossing_time(t: np.ndarray, y: np.ndarray, i0: int, i1: int, y0: float = 0.0) -> float:
    x0 = float(t[i0])
    x1 = float(t[i1])
    v0 = float(y[i0] - y0)
    v1 = float(y[i1] - y0)
    if v1 == v0:
        return x0
    alpha = (0.0 - v0) / (v1 - v0)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return x0 + alpha * (x1 - x0)


def enforce_min_sep_indices(idxs: np.ndarray, fs: float, min_sep_sec: float) -> np.ndarray:
    if len(idxs) == 0:
        return idxs
    min_sep = max(1, int(round(float(min_sep_sec) * float(fs))))
    kept: List[int] = [int(idxs[0])]
    last = kept[0]
    for i in idxs[1:]:
        ii = int(i)
        if ii - last >= min_sep:
            kept.append(ii)
            last = ii
    return np.asarray(kept, dtype=int)


def _dominant_freq_hz(x: np.ndarray, fs: float, band: Tuple[float, float]) -> float:
    f, pxx = welch(x.astype(float), fs=fs, nperseg=min(len(x), int(round(4 * fs))))
    lo, hi = band
    mask = (f >= lo) & (f <= hi)
    if not np.any(mask):
        return float("nan")
    ff = f[mask]
    pp = pxx[mask]
    if pp.size == 0 or float(np.max(pp)) <= 0:
        return float("nan")
    return float(ff[int(np.argmax(pp))])


def _emd_sift_once(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    if len(x) < 8:
        return x
    max_idx, _ = find_peaks(x)
    min_idx, _ = find_peaks(-x)
    if len(max_idx) < 2 or len(min_idx) < 2:
        return x
    max_idx = np.unique(np.concatenate([[0], max_idx, [len(x) - 1]])).astype(int)
    min_idx = np.unique(np.concatenate([[0], min_idx, [len(x) - 1]])).astype(int)
    upper = CubicSpline(t[max_idx], x[max_idx])(t)
    lower = CubicSpline(t[min_idx], x[min_idx])(t)
    m = (upper + lower) / 2.0
    return x - m


def _emd_extract_imfs(t: np.ndarray, x: np.ndarray, max_imfs: int = 3, sifts: int = 8) -> List[np.ndarray]:
    residual = x.astype(float)
    imfs: List[np.ndarray] = []
    for _ in range(int(max_imfs)):
        h = residual.copy()
        for _ in range(int(sifts)):
            h = _emd_sift_once(h, t)
        imfs.append(h)
        residual = residual - h
    return imfs


@dataclass(frozen=True)
class ProxyConfig:
    name: str
    bandpass_hz: Tuple[float, float]
    min_sep_sec: float


def proxy_derivative_phase_events(
    t: np.ndarray,
    sig: np.ndarray,
    fs: float,
    *,
    bandpass_hz: Tuple[float, float] = (0.6, 3.0),
    min_sep_sec: float = 0.30,
) -> np.ndarray:
    low, high = bandpass_hz
    bp = bandpass(demean_and_scale(sig), fs, float(low), float(high))
    vel = np.gradient(bp)
    phase = np.unwrap(np.arctan2(vel, bp))
    k = np.floor(phase / (2 * np.pi)).astype(int)
    changes = np.where(np.diff(k) != 0)[0]
    times: List[float] = []
    for i in changes:
        target = float((k[i] + 1) * 2 * np.pi)
        times.append(_interp_crossing_time(t, phase, int(i), int(i + 1), y0=target))
    idxs = np.searchsorted(t, np.asarray(times, dtype=float), side="left")
    idxs = np.clip(idxs, 0, len(t) - 1).astype(int)
    return enforce_min_sep_indices(idxs, fs=fs, min_sep_sec=min_sep_sec)


def proxy_emd_zero_cross_events(
    t: np.ndarray,
    sig: np.ndarray,
    fs: float,
    *,
    bandpass_hz: Tuple[float, float] = (0.6, 3.0),
    max_imfs: int = 3,
    sifts: int = 8,
    min_sep_sec: float = 0.20,
) -> np.ndarray:
    low, high = bandpass_hz
    x = bandpass(demean_and_scale(sig), fs, float(low), float(high))
    imfs = _emd_extract_imfs(t, x, max_imfs=max_imfs, sifts=sifts)
    best_imf = imfs[0]
    best_score = -1.0
    for imf in imfs:
        f0 = _dominant_freq_hz(imf, fs, band=(float(low), float(high)))
        if np.isfinite(f0):
            score = -abs(f0 - 0.5 * (float(low) + float(high)))
            if score > best_score:
                best_score = score
                best_imf = imf
    s = best_imf
    zc = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    times: List[float] = []
    for i in zc:
        times.append(_interp_crossing_time(t, s, int(i), int(i + 1), y0=0.0))
    idxs = np.searchsorted(t, np.asarray(times, dtype=float), side="left")
    idxs = np.clip(idxs, 0, len(t) - 1).astype(int)
    return enforce_min_sep_indices(idxs, fs=fs, min_sep_sec=min_sep_sec)


def proxy_bandpass_zero_cross_events(
    t: np.ndarray,
    sig: np.ndarray,
    fs: float,
    *,
    bandpass_hz: Tuple[float, float] = (0.6, 3.0),
    min_sep_sec: float = 0.20,
) -> np.ndarray:
    low, high = bandpass_hz
    x = bandpass(demean_and_scale(sig), fs, float(low), float(high))
    zc = np.where((x[:-1] < 0) & (x[1:] >= 0))[0]
    times: List[float] = []
    for i in zc:
        times.append(_interp_crossing_time(t, x, int(i), int(i + 1), y0=0.0))
    idxs = np.searchsorted(t, np.asarray(times, dtype=float), side="left")
    idxs = np.clip(idxs, 0, len(t) - 1).astype(int)
    return enforce_min_sep_indices(idxs, fs=fs, min_sep_sec=min_sep_sec)
