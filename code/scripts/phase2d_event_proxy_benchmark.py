#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])

from scipy.signal import butter, filtfilt, hilbert, stft, welch, find_peaks, fftconvolve  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402

from src.phase2_axis_stability import _load_signal, _sampling_rate, _speed_from_dataset  # noqa: E402
from src.phase3_event_proxies import select_candidate2_imf  # noqa: E402


def _scan_datasets() -> List[str]:
    data_root = Path("data/raw")
    if not data_root.exists():
        return []
    csvs = sorted(data_root.glob("*/Data */Raw Data.csv"))
    datasets: List[str] = []
    for csv_path in csvs:
        rel = csv_path.parent.relative_to(data_root)
        datasets.append(str(rel))
    return datasets


def _stable_seed(*parts: str) -> int:
    h = hashlib.md5("||".join(parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], byteorder="little", signed=False)


def _shuffle_signal(sig: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(sig))
    return sig[idx]


def _time_shift_signal(sig: np.ndarray, seed: int) -> np.ndarray:
    if len(sig) == 0:
        return sig
    rng = np.random.default_rng(seed)
    shift = int(rng.integers(0, len(sig)))
    return np.roll(sig, shift)


def _phase_randomize_signal(sig: np.ndarray, seed: int) -> np.ndarray:
    """
    Fourier phase randomization: preserve power spectrum, destroy phase structure.
    Stronger negative control than full permutation for bandpass-driven methods.
    """
    x = _demean_and_scale(sig)
    if len(x) < 4:
        return x
    rng = np.random.default_rng(seed)
    X = np.fft.rfft(x)
    mag = np.abs(X)
    new_phase = rng.uniform(0.0, 2.0 * np.pi, size=len(X))
    new_phase[0] = 0.0  # keep DC real
    if len(x) % 2 == 0 and len(X) > 1:
        new_phase[-1] = 0.0  # Nyquist (real) for even-length signals
    Y = mag * np.exp(1j * new_phase)
    y = np.fft.irfft(Y, n=len(x))
    return y.astype(float)

def _bandpass(sig: np.ndarray, fs: float, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:
    if not (0 < low_hz < high_hz < fs / 2):
        raise ValueError("Invalid bandpass range.")
    b, a = butter(order, [low_hz / (fs / 2), high_hz / (fs / 2)], btype="band")
    return filtfilt(b, a, sig.astype(float))


def _demean_and_scale(sig: np.ndarray) -> np.ndarray:
    out = sig.astype(float) - float(np.mean(sig))
    std = float(np.std(out))
    if std > 0:
        out = out / std
    return out


def _enforce_min_sep_indices(idxs: np.ndarray, fs: float, min_sep_sec: float) -> np.ndarray:
    if len(idxs) == 0:
        return idxs
    min_sep = max(1, int(round(min_sep_sec * fs)))
    kept: List[int] = [int(idxs[0])]
    last = kept[0]
    for i in idxs[1:]:
        ii = int(i)
        if ii - last >= min_sep:
            kept.append(ii)
            last = ii
    return np.asarray(kept, dtype=int)


def _jitter_event_indices(idxs: np.ndarray, n: int, fs: float, jitter_sec: float, seed: int) -> np.ndarray:
    if len(idxs) == 0:
        return idxs
    rng = np.random.default_rng(int(seed))
    jitter = int(round(float(jitter_sec) * float(fs)))
    if jitter < 1:
        return idxs
    offsets = rng.integers(-jitter, jitter + 1, size=len(idxs))
    out = (idxs.astype(int) + offsets.astype(int)).astype(int)
    out = np.clip(out, 0, max(0, int(n) - 1))
    out = np.sort(out)
    return out


def _random_event_indices(
    n_events: int, n: int, fs: float, min_sep_sec: float, window_sec: float, seed: int
) -> np.ndarray:
    if n_events <= 0 or n <= 0:
        return np.array([], dtype=int)
    half_len = int(round(float(window_sec) * float(fs)))
    lo = max(0, half_len)
    hi = max(lo + 1, int(n) - half_len - 1)
    if hi <= lo:
        return np.array([], dtype=int)

    rng = np.random.default_rng(int(seed))
    # NOTE: We intentionally DO NOT enforce min-sep here. A repulsion constraint can
    # accidentally create quasi-regular spacing that aliases to the gait period and
    # yields a misleadingly "stable" template under the null.
    idxs = rng.integers(lo, hi, size=int(n_events)).astype(int)
    if len(idxs) < 3:
        return np.array([], dtype=int)
    return np.sort(idxs)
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


def _events_from_unwrapped_phase(t: np.ndarray, phase_unwrapped: np.ndarray, phase0: float = 0.0) -> np.ndarray:
    if len(t) < 2:
        return np.array([], dtype=float)
    k = np.floor((phase_unwrapped - phase0) / (2 * np.pi)).astype(int)
    changes = np.where(np.diff(k) != 0)[0]
    times: List[float] = []
    for i in changes:
        # find crossing of next 2pi boundary
        target = float((k[i] + 1) * 2 * np.pi + phase0)
        times.append(_interp_crossing_time(t, phase_unwrapped, int(i), int(i + 1), y0=target))
    return np.asarray(times, dtype=float)


def _to_indices_from_times(t: np.ndarray, times: np.ndarray) -> np.ndarray:
    if len(times) == 0:
        return np.array([], dtype=int)
    idxs = np.searchsorted(t, times, side="left")
    idxs = np.clip(idxs, 0, len(t) - 1)
    return idxs.astype(int)


def _ipi_stats(event_times: np.ndarray) -> Dict[str, float]:
    if len(event_times) < 2:
        return {"count": 0.0, "mean": float("nan"), "median": float("nan"), "std": float("nan"), "cv": float("nan")}
    ipi = np.diff(np.asarray(event_times, dtype=float))
    mean = float(np.mean(ipi))
    std = float(np.std(ipi))
    cv = float(std / mean) if mean > 0 else float("nan")
    return {"count": float(len(ipi)), "mean": mean, "median": float(np.median(ipi)), "std": std, "cv": cv}


def _template_eval(
    t: np.ndarray,
    target: np.ndarray,
    event_idxs: np.ndarray,
    fs: float,
    window_sec: float,
    template_len: int = 201,
) -> Tuple[np.ndarray, float]:
    half_len = int(round(window_sec * fs))
    if half_len < 2:
        return np.array([]), float("nan")
    segs: List[np.ndarray] = []
    for idx in event_idxs:
        start = int(idx) - half_len
        end = int(idx) + half_len + 1
        if start < 0 or end > len(target):
            continue
        s = target[start:end].astype(float)
        s = s - float(np.mean(s))
        x = np.linspace(0.0, 1.0, len(s))
        x_new = np.linspace(0.0, 1.0, template_len)
        segs.append(np.interp(x_new, x, s))
    if not segs:
        return np.array([]), float("nan")
    arr = np.vstack(segs)
    mean_tmpl = np.mean(arr, axis=0)
    rms = float(np.sqrt(float(np.mean(mean_tmpl**2))))
    return mean_tmpl, rms


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) != len(b) or len(a) == 0:
        return float("nan")
    if float(np.std(a)) == 0 or float(np.std(b)) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


@dataclass(frozen=True)
class EvalResult:
    method: str
    anchor: str
    target: str
    params: Dict[str, object]
    condition: str
    min_sep_sec: float
    corr_mean: float
    corr_slow_normal: float
    corr_slow_fast: float
    corr_normal_fast: float
    peak_time_std_sec: float
    peak_time_slow_sec: float
    peak_time_normal_sec: float
    peak_time_fast_sec: float
    template_rms_mean: float
    ipi_slow_mean: float
    ipi_normal_mean: float
    ipi_fast_mean: float
    ipi_monotonic_ok: bool
    peaks_slow: int
    peaks_normal: int
    peaks_fast: int


MethodFn = Callable[[np.ndarray, np.ndarray, float, Dict[str, object]], np.ndarray]


def _method_hilbert_phase(t: np.ndarray, sig: np.ndarray, fs: float, params: Dict[str, object]) -> np.ndarray:
    low, high = params["bandpass_hz"]
    bp = _bandpass(_demean_and_scale(sig), fs, float(low), float(high))
    analytic = hilbert(bp)
    phase = np.unwrap(np.angle(analytic))
    return _events_from_unwrapped_phase(t, phase, phase0=0.0)


def _method_derivative_phase(t: np.ndarray, sig: np.ndarray, fs: float, params: Dict[str, object]) -> np.ndarray:
    low, high = params["bandpass_hz"]
    bp = _bandpass(_demean_and_scale(sig), fs, float(low), float(high))
    vel = np.gradient(bp)
    phase = np.unwrap(np.arctan2(vel, bp))
    return _events_from_unwrapped_phase(t, phase, phase0=0.0)


def _method_autocorr_lag_oscillator(t: np.ndarray, sig: np.ndarray, fs: float, params: Dict[str, object]) -> np.ndarray:
    low, high = params["bandpass_hz"]
    win_sec = float(params["window_sec"])
    step_sec = float(params["step_sec"])
    lag_min = float(params["lag_min_sec"])
    lag_max = float(params["lag_max_sec"])
    bp = _bandpass(_demean_and_scale(sig), fs, float(low), float(high))

    win = max(4, int(round(win_sec * fs)))
    step = max(1, int(round(step_sec * fs)))
    lag_lo = max(1, int(round(lag_min * fs)))
    lag_hi = max(lag_lo + 1, int(round(lag_max * fs)))
    centers: List[int] = []
    periods: List[float] = []
    for start in range(0, len(bp) - win + 1, step):
        w = bp[start : start + win]
        w = w - float(np.mean(w))
        ac = np.correlate(w, w, mode="full")[win - 1 :]
        ac[0] = 0.0
        search = ac[lag_lo:lag_hi]
        if len(search) == 0 or float(np.max(search)) <= 0:
            continue
        lag = int(np.argmax(search)) + lag_lo
        centers.append(start + win // 2)
        periods.append(float(lag) / fs)
    if len(centers) < 3:
        return np.array([], dtype=float)
    centers = np.asarray(centers, dtype=int)
    periods = np.asarray(periods, dtype=float)
    # Smooth periods by median filter (cheap)
    if len(periods) >= 5:
        k = 5
        periods_s = periods.copy()
        for i in range(len(periods)):
            lo = max(0, i - k // 2)
            hi = min(len(periods), i + k // 2 + 1)
            periods_s[i] = float(np.median(periods[lo:hi]))
        periods = periods_s
    # Phase accumulator across center samples
    times = t[centers]
    phase = np.zeros_like(times)
    for i in range(1, len(times)):
        dt = float(times[i] - times[i - 1])
        p = float(periods[i]) if float(periods[i]) > 1e-6 else float("nan")
        if not np.isfinite(p) or p <= 0:
            phase[i] = phase[i - 1]
        else:
            phase[i] = phase[i - 1] + (2 * np.pi) * (dt / p)
    return _events_from_unwrapped_phase(times, phase, phase0=0.0)


def _method_wavelet_ridge(t: np.ndarray, sig: np.ndarray, fs: float, params: Dict[str, object]) -> np.ndarray:
    # SciPy in this environment does not include CWT/Morlet helpers.
    # Approximate a wavelet ridge using a narrow-band filter bank + envelope max.
    low, high = params["bandpass_hz"]
    centers = [float(v) for v in params.get("center_freqs_hz", [])]
    if not centers:
        centers = list(np.linspace(float(low), float(high), 10))
    bw = float(params.get("bandwidth_hz", 0.6))
    x = _demean_and_scale(sig)
    envelopes: List[np.ndarray] = []
    for fc in centers:
        lo = max(0.05, fc - 0.5 * bw)
        hi = min((fs / 2) - 0.05, fc + 0.5 * bw)
        if not (0 < lo < hi < fs / 2):
            continue
        y = _bandpass(x, fs, lo, hi)
        envelopes.append(np.abs(hilbert(y)))
    if not envelopes:
        return np.array([], dtype=float)
    ridge = np.max(np.vstack(envelopes), axis=0)
    min_sep_sec = float(params.get("min_sep_sec", 0.4))
    distance = max(1, int(round(min_sep_sec * fs)))
    peaks, _ = find_peaks(ridge, distance=distance)
    return t[peaks]


def _spectral_entropy(pxx: np.ndarray, eps: float = 1e-12) -> float:
    p = pxx.astype(float)
    p = p / (float(np.sum(p)) + eps)
    return float(-np.sum(p * np.log(p + eps)))


def _method_spectral_entropy_minima(t: np.ndarray, sig: np.ndarray, fs: float, params: Dict[str, object]) -> np.ndarray:
    low, high = params["bandpass_hz"]
    win_sec = float(params["window_sec"])
    hop_sec = float(params["hop_sec"])
    nperseg = max(16, int(round(win_sec * fs)))
    noverlap = max(0, nperseg - int(round(hop_sec * fs)))
    f, tt, Zxx = stft(_demean_and_scale(sig), fs=fs, nperseg=nperseg, noverlap=noverlap)
    pxx = np.abs(Zxx) ** 2
    band = (f >= float(low)) & (f <= float(high))
    if not np.any(band):
        band = (f >= 0) & (f <= fs / 2)
    ent = np.array([_spectral_entropy(pxx[band, i]) for i in range(pxx.shape[1])], dtype=float)
    min_sep_sec = float(params.get("min_sep_sec", 0.4))
    distance = max(1, int(round(min_sep_sec / max(hop_sec, 1e-6))))
    # event at minima -> peaks of negative entropy
    peaks, _ = find_peaks(-ent, distance=distance)
    if len(peaks) == 0:
        return np.array([], dtype=float)
    # map stft times to full t: stft tt is in seconds from start
    return np.asarray(tt[peaks], dtype=float)


def _method_energy_ratio_changepoint(t: np.ndarray, sig: np.ndarray, fs: float, params: Dict[str, object]) -> np.ndarray:
    low1, high1 = params["low_band_hz"]
    low2, high2 = params["high_band_hz"]
    x = _demean_and_scale(sig)
    a = _bandpass(x, fs, float(low1), float(high1))
    b = _bandpass(x, fs, float(low2), float(high2))
    ea = np.abs(hilbert(a))
    eb = np.abs(hilbert(b))
    ratio = ea / (eb + 1e-9)
    ratio = ratio - float(np.mean(ratio))
    min_sep_sec = float(params.get("min_sep_sec", 0.4))
    distance = max(1, int(round(min_sep_sec * fs)))
    peaks, _ = find_peaks(ratio, distance=distance)
    return t[peaks]


def _method_highband_energy_peaks(t: np.ndarray, sig: np.ndarray, fs: float, params: Dict[str, object]) -> np.ndarray:
    """
    Ablation for energy_ratio:
    Instead of ratio(low_envelope / high_envelope), detect peaks directly on the high-band envelope.
    This matches the intuition: "events happen when high-frequency energy spikes".
    """
    low2, high2 = params["high_band_hz"]
    x = _demean_and_scale(sig)
    b = _bandpass(x, fs, float(low2), float(high2))
    eb = np.abs(hilbert(b))
    eb = eb - float(np.mean(eb))
    min_sep_sec = float(params.get("min_sep_sec", 0.4))
    distance = max(1, int(round(min_sep_sec * fs)))
    peaks, _ = find_peaks(eb, distance=distance)
    return t[peaks]


def _method_recurrence_density(t: np.ndarray, sig: np.ndarray, fs: float, params: Dict[str, object]) -> np.ndarray:
    win_sec = float(params["window_sec"])
    step_sec = float(params["step_sec"])
    eps_quantile = float(params.get("eps_quantile", 0.10))
    ignore_nearby_sec = float(params.get("ignore_nearby_sec", 0.50))
    win = max(8, int(round(win_sec * fs)))
    step = max(1, int(round(step_sec * fs)))
    ignore_steps = max(0, int(round(ignore_nearby_sec / max(step_sec, 1e-6))))
    windows: List[np.ndarray] = []
    centers: List[float] = []
    x = _demean_and_scale(sig)
    for start in range(0, len(x) - win + 1, step):
        end = start + win
        w = x[start:end]
        w = w - float(np.mean(w))
        n = float(np.linalg.norm(w))
        if n > 0:
            w = w / n
        windows.append(w)
        centers.append(float(t[start + win // 2]))
    if len(windows) < 10:
        return np.array([], dtype=float)
    W = np.vstack(windows)
    # distance matrix (euclidean)
    # compute squared norms trick
    norms = np.sum(W * W, axis=1, keepdims=True)
    dist2 = norms + norms.T - 2.0 * (W @ W.T)
    dist2 = np.maximum(dist2, 0.0)
    dist = np.sqrt(dist2)
    # ignore diagonal band
    for i in range(dist.shape[0]):
        lo = max(0, i - ignore_steps)
        hi = min(dist.shape[0], i + ignore_steps + 1)
        dist[i, lo:hi] = np.nan
    flat = dist[np.isfinite(dist)]
    if flat.size == 0:
        return np.array([], dtype=float)
    eps = float(np.quantile(flat, eps_quantile))
    rec = np.sum(dist <= eps, axis=1)
    rec = rec.astype(float)
    min_sep_sec = float(params.get("min_sep_sec", 0.4))
    distance = max(1, int(round(min_sep_sec / max(step_sec, 1e-6))))
    peaks, _ = find_peaks(rec, distance=distance)
    return np.asarray([centers[int(i)] for i in peaks], dtype=float)


def _ssa_reconstruct_first_component(x: np.ndarray, L: int) -> np.ndarray:
    x = x.astype(float)
    N = len(x)
    L = int(max(2, min(L, N - 1)))
    K = N - L + 1
    X = np.column_stack([x[i : i + K] for i in range(L)]).T  # (L, K)
    X = X - np.mean(X, axis=1, keepdims=True)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    # reconstruct rank-1
    X1 = (s[0] * np.outer(U[:, 0], Vt[0, :]))
    # diagonal averaging (Hankelization)
    out = np.zeros(N, dtype=float)
    counts = np.zeros(N, dtype=float)
    for i in range(L):
        for j in range(K):
            out[i + j] += X1[i, j]
            counts[i + j] += 1.0
    counts[counts == 0] = 1.0
    return out / counts


def _method_ssa_component_peaks(t: np.ndarray, sig: np.ndarray, fs: float, params: Dict[str, object]) -> np.ndarray:
    L_sec = float(params.get("embed_sec", 2.0))
    L = int(round(L_sec * fs))
    rec = _ssa_reconstruct_first_component(_demean_and_scale(sig), L=L)
    min_sep_sec = float(params.get("min_sep_sec", 0.4))
    distance = max(1, int(round(min_sep_sec * fs)))
    peaks, _ = find_peaks(rec, distance=distance)
    return t[peaks]


def _emd_sift_once(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    # envelope mean of maxima/minima
    if len(x) < 8:
        return x
    max_idx, _ = find_peaks(x)
    min_idx, _ = find_peaks(-x)
    if len(max_idx) < 2 or len(min_idx) < 2:
        return x
    # include endpoints
    max_idx = np.unique(np.concatenate([[0], max_idx, [len(x) - 1]])).astype(int)
    min_idx = np.unique(np.concatenate([[0], min_idx, [len(x) - 1]])).astype(int)
    upper = CubicSpline(t[max_idx], x[max_idx])(t)
    lower = CubicSpline(t[min_idx], x[min_idx])(t)
    m = (upper + lower) / 2.0
    return x - m


def _emd_extract_imfs(t: np.ndarray, x: np.ndarray, max_imfs: int = 3, sifts: int = 8) -> List[np.ndarray]:
    residual = x.astype(float)
    imfs: List[np.ndarray] = []
    for _ in range(max_imfs):
        h = residual.copy()
        for _ in range(sifts):
            h = _emd_sift_once(h, t)
        imfs.append(h)
        residual = residual - h
    return imfs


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


def _method_emd_zero_crossings(t: np.ndarray, sig: np.ndarray, fs: float, params: Dict[str, object]) -> np.ndarray:
    low, high = params["bandpass_hz"]
    select_mode = str(params.get("imf_select", "dominant")).strip().lower()
    if select_mode == "v2":
        s = select_candidate2_imf(
            t,
            sig,
            fs,
            bandpass_hz=(float(low), float(high)),
            max_imfs=int(params.get("max_imfs", 6)),
            sifts=int(params.get("sifts", 8)),
        ).selected_imf
    else:
        x = _bandpass(_demean_and_scale(sig), fs, float(low), float(high))
        imfs = _emd_extract_imfs(t, x, max_imfs=int(params.get("max_imfs", 3)), sifts=int(params.get("sifts", 8)))
        best_imf = imfs[0]
        best_score = -1.0
        if select_mode not in {"dominant", "center"}:
            select_mode = "dominant"
        f_target = _dominant_freq_hz(x, fs, band=(float(low), float(high))) if select_mode == "dominant" else float("nan")
        if not np.isfinite(f_target):
            f_target = 0.5 * (float(low) + float(high))
        for imf in imfs:
            f0 = _dominant_freq_hz(imf, fs, band=(float(low), float(high)))
            if np.isfinite(f0):
                score = -abs(f0 - float(f_target))
                if score > best_score:
                    best_score = score
                    best_imf = imf
        s = best_imf
    idxs = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    times: List[float] = []
    for i in idxs:
        times.append(_interp_crossing_time(t, s, int(i), int(i + 1), y0=0.0))
    return np.asarray(times, dtype=float)


def _method_bandpass_zero_crossings(t: np.ndarray, sig: np.ndarray, fs: float, params: Dict[str, object]) -> np.ndarray:
    """
    Baseline ablation for EMD-based proxy:
    Same bandpass, but directly use positive-going zero-crossings on the filtered signal.
    """
    low, high = params["bandpass_hz"]
    x = _bandpass(_demean_and_scale(sig), fs, float(low), float(high))
    idxs = np.where((x[:-1] < 0) & (x[1:] >= 0))[0]
    times: List[float] = []
    for i in idxs:
        times.append(_interp_crossing_time(t, x, int(i), int(i + 1), y0=0.0))
    return np.asarray(times, dtype=float)


def _method_ar_prediction_error_peaks(t: np.ndarray, sig: np.ndarray, fs: float, params: Dict[str, object]) -> np.ndarray:
    p = int(params.get("ar_order", 10))
    win_sec = float(params.get("window_sec", 2.0))
    hop_sec = float(params.get("hop_sec", 0.05))
    x = _demean_and_scale(sig)
    win = max(p + 2, int(round(win_sec * fs)))
    hop = max(1, int(round(hop_sec * fs)))
    centers: List[float] = []
    errs: List[float] = []
    for start in range(0, len(x) - win, hop):
        w = x[start : start + win]
        y = w[p:]
        # design matrix
        X = np.column_stack([w[p - k : -k] for k in range(1, p + 1)])
        # least squares
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ coef
        e = y - pred
        errs.append(float(np.sqrt(float(np.mean(e**2)))))
        centers.append(float(t[start + win // 2]))
    if len(errs) < 5:
        return np.array([], dtype=float)
    e = np.asarray(errs, dtype=float)
    min_sep_sec = float(params.get("min_sep_sec", 0.4))
    distance = max(1, int(round(min_sep_sec / max(hop_sec, 1e-6))))
    peaks, _ = find_peaks(e, distance=distance)
    return np.asarray([centers[int(i)] for i in peaks], dtype=float)


def _method_masked_pca_recon_error(t: np.ndarray, sig: np.ndarray, fs: float, params: Dict[str, object]) -> np.ndarray:
    win_sec = float(params.get("window_sec", 1.0))
    hop_sec = float(params.get("hop_sec", 0.05))
    rank = int(params.get("rank", 6))
    mask_frac = float(params.get("mask_frac", 0.3))
    x = _demean_and_scale(sig)
    win = max(16, int(round(win_sec * fs)))
    hop = max(1, int(round(hop_sec * fs)))
    windows: List[np.ndarray] = []
    centers: List[float] = []
    for start in range(0, len(x) - win, hop):
        w = x[start : start + win].copy()
        w = w - float(np.mean(w))
        windows.append(w)
        centers.append(float(t[start + win // 2]))
    if len(windows) < max(10, rank + 2):
        return np.array([], dtype=float)
    W = np.vstack(windows)  # (n, win)
    # learn low-rank basis via SVD
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    r = int(max(1, min(rank, Vt.shape[0])))
    B = Vt[:r].T  # (win, r)
    # masked reconstruction error per window
    rng = np.random.default_rng(int(params.get("seed", 0)))
    errs: List[float] = []
    for i in range(W.shape[0]):
        w = W[i].copy()
        m = rng.random(win) < mask_frac
        obs = w.copy()
        obs[m] = 0.0
        # project observed onto basis (least squares)
        coef, *_ = np.linalg.lstsq(B[~m], obs[~m], rcond=None)
        recon = B @ coef
        err = w - recon
        errs.append(float(np.sqrt(float(np.mean(err**2)))))
    e = np.asarray(errs, dtype=float)
    min_sep_sec = float(params.get("min_sep_sec", 0.4))
    distance = max(1, int(round(min_sep_sec / max(hop_sec, 1e-6))))
    # interpret minima as "most predictable rhythm moments"
    peaks, _ = find_peaks(-e, distance=distance)
    return np.asarray([centers[int(i)] for i in peaks], dtype=float)


def _method_poincare_section_crossing(t: np.ndarray, sig: np.ndarray, fs: float, params: Dict[str, object]) -> np.ndarray:
    low, high = params["bandpass_hz"]
    x = _bandpass(_demean_and_scale(sig), fs, float(low), float(high))
    f0 = _dominant_freq_hz(x, fs, band=(float(low), float(high)))
    if not np.isfinite(f0) or f0 <= 0:
        return np.array([], dtype=float)
    tau = int(round((0.25 / f0) * fs))
    tau = int(np.clip(tau, 1, max(1, len(x) // 4)))
    x1 = x[tau:]
    x0 = x[:-tau]
    tt = t[tau:]
    angle = np.unwrap(np.arctan2(x0, x1))
    return _events_from_unwrapped_phase(tt, angle, phase0=0.0)


def _logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    a_max = np.max(a, axis=axis, keepdims=True)
    out = a_max + np.log(np.sum(np.exp(a - a_max), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


def _gaussian_logpdf_diag(x: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    var = np.maximum(var, 1e-9)
    d = x.shape[1]
    diff = x - mean
    return -0.5 * (d * np.log(2 * np.pi) + np.sum(np.log(var)) + np.sum((diff * diff) / var, axis=1))


def _fit_gaussian_hmm_diag(
    x: np.ndarray,
    n_states: int,
    n_iter: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, d = x.shape
    k = int(n_states)
    # init
    pi = np.full(k, 1.0 / k, dtype=float)
    A = np.full((k, k), 1.0 / k, dtype=float)
    np.fill_diagonal(A, 0.90)
    A = A / np.sum(A, axis=1, keepdims=True)
    # means: pick random points
    idx = rng.choice(n, size=k, replace=False) if n >= k else np.arange(n)
    means = x[idx].copy()
    var0 = np.var(x, axis=0) + 1e-3
    vars_ = np.tile(var0, (k, 1))

    for _ in range(int(n_iter)):
        # emission log-likelihoods
        logB = np.zeros((n, k), dtype=float)
        for s in range(k):
            logB[:, s] = _gaussian_logpdf_diag(x, means[s], vars_[s])

        logA = np.log(np.maximum(A, 1e-12))
        logpi = np.log(np.maximum(pi, 1e-12))

        # forward
        log_alpha = np.zeros((n, k), dtype=float)
        log_alpha[0] = logpi + logB[0]
        for i in range(1, n):
            log_alpha[i] = logB[i] + _logsumexp(log_alpha[i - 1][:, None] + logA, axis=0)

        # backward
        log_beta = np.zeros((n, k), dtype=float)
        for i in range(n - 2, -1, -1):
            log_beta[i] = _logsumexp(logA + (logB[i + 1] + log_beta[i + 1])[None, :], axis=1)

        log_gamma = log_alpha + log_beta
        log_norm = _logsumexp(log_gamma, axis=1)
        gamma = np.exp(log_gamma - log_norm[:, None])

        # xi
        xi_sum = np.zeros((k, k), dtype=float)
        for i in range(n - 1):
            log_xi = (
                log_alpha[i][:, None]
                + logA
                + logB[i + 1][None, :]
                + log_beta[i + 1][None, :]
            )
            log_xi_norm = _logsumexp(log_xi.reshape(-1), axis=0)
            xi = np.exp(log_xi - log_xi_norm)
            xi_sum += xi

        pi = gamma[0]
        A = xi_sum / np.maximum(np.sum(xi_sum, axis=1, keepdims=True), 1e-12)
        # update means/vars
        for s in range(k):
            w = gamma[:, s]
            wsum = float(np.sum(w))
            if wsum <= 1e-9:
                continue
            m = np.sum(x * w[:, None], axis=0) / wsum
            means[s] = m
            v = np.sum(((x - m) ** 2) * w[:, None], axis=0) / wsum
            vars_[s] = np.maximum(v, 1e-6)

    return pi, A, means, vars_


def _viterbi_decode(pi: np.ndarray, A: np.ndarray, logB: np.ndarray) -> np.ndarray:
    n, k = logB.shape
    logA = np.log(np.maximum(A, 1e-12))
    logpi = np.log(np.maximum(pi, 1e-12))
    dp = np.zeros((n, k), dtype=float)
    ptr = np.zeros((n, k), dtype=int)
    dp[0] = logpi + logB[0]
    for i in range(1, n):
        trans = dp[i - 1][:, None] + logA
        ptr[i] = np.argmax(trans, axis=0)
        dp[i] = logB[i] + np.max(trans, axis=0)
    states = np.zeros(n, dtype=int)
    states[-1] = int(np.argmax(dp[-1]))
    for i in range(n - 2, -1, -1):
        states[i] = int(ptr[i + 1, states[i + 1]])
    return states


def _method_hmm_rhythm_states(t: np.ndarray, sig: np.ndarray, fs: float, params: Dict[str, object]) -> np.ndarray:
    low, high = params["bandpass_hz"]
    n_states = int(params.get("n_states", 4))
    n_iter = int(params.get("n_iter", 12))
    downsample_hz = float(params.get("downsample_hz", 25.0))

    x = _bandpass(_demean_and_scale(sig), fs, float(low), float(high))
    # downsample for speed
    step = max(1, int(round(fs / downsample_hz)))
    xd = x[::step]
    td = t[::step]
    if len(xd) < max(50, n_states * 5):
        return np.array([], dtype=float)
    vd = np.gradient(xd)
    feat = np.column_stack([xd, vd]).astype(float)
    feat = feat - np.mean(feat, axis=0, keepdims=True)
    feat_std = np.std(feat, axis=0, keepdims=True)
    feat_std[feat_std == 0] = 1.0
    feat = feat / feat_std

    seed = int(params.get("seed", 0))
    pi, A, means, vars_ = _fit_gaussian_hmm_diag(feat, n_states=n_states, n_iter=n_iter, seed=seed)
    # emissions
    logB = np.zeros((feat.shape[0], n_states), dtype=float)
    for s in range(n_states):
        logB[:, s] = _gaussian_logpdf_diag(feat, means[s], vars_[s])
    states = _viterbi_decode(pi, A, logB)
    # event when state changes
    change_idx = np.where(np.diff(states) != 0)[0]
    if len(change_idx) == 0:
        return np.array([], dtype=float)
    return np.asarray([float(td[int(i) + 1]) for i in change_idx], dtype=float)


def _method_registry() -> Dict[str, Tuple[MethodFn, List[Dict[str, object]]]]:
    # Each method returns event times (sec). We auto-try a few parameter presets per method.
    return {
        "hilbert_phase": (
            _method_hilbert_phase,
            [
                {"bandpass_hz": (0.6, 3.0)},
                {"bandpass_hz": (0.8, 2.5)},
            ],
        ),
        "derivative_phase": (
            _method_derivative_phase,
            [
                {"bandpass_hz": (0.6, 3.0)},
                {"bandpass_hz": (0.8, 2.5)},
            ],
        ),
        "autocorr_lag_osc": (
            _method_autocorr_lag_oscillator,
            [
                {"bandpass_hz": (0.6, 3.0), "window_sec": 2.0, "step_sec": 0.10, "lag_min_sec": 0.25, "lag_max_sec": 1.50},
                {"bandpass_hz": (0.6, 3.0), "window_sec": 3.0, "step_sec": 0.15, "lag_min_sec": 0.25, "lag_max_sec": 1.50},
            ],
        ),
        "wavelet_ridge": (
            _method_wavelet_ridge,
            [
                {"bandpass_hz": (0.6, 3.0), "center_freqs_hz": list(np.linspace(0.6, 3.0, 10)), "bandwidth_hz": 0.6, "min_sep_sec": 0.40},
                {"bandpass_hz": (0.8, 2.5), "center_freqs_hz": list(np.linspace(0.8, 2.5, 10)), "bandwidth_hz": 0.6, "min_sep_sec": 0.40},
            ],
        ),
        "spectral_entropy_minima": (
            _method_spectral_entropy_minima,
            [
                {"bandpass_hz": (0.6, 3.0), "window_sec": 1.0, "hop_sec": 0.10, "min_sep_sec": 0.40},
                {"bandpass_hz": (0.8, 2.5), "window_sec": 1.2, "hop_sec": 0.10, "min_sep_sec": 0.40},
            ],
        ),
        "energy_ratio": (
            _method_energy_ratio_changepoint,
            [
                {"low_band_hz": (0.6, 2.0), "high_band_hz": (2.0, 6.0), "min_sep_sec": 0.40},
                {"low_band_hz": (0.6, 2.5), "high_band_hz": (2.5, 7.0), "min_sep_sec": 0.40},
            ],
        ),
        "highband_energy_peaks": (
            _method_highband_energy_peaks,
            [
                {"low_band_hz": (0.6, 2.0), "high_band_hz": (2.0, 6.0), "min_sep_sec": 0.40},
                {"low_band_hz": (0.6, 2.5), "high_band_hz": (2.5, 7.0), "min_sep_sec": 0.40},
            ],
        ),
        "recurrence_density": (
            _method_recurrence_density,
            [
                {"window_sec": 1.0, "step_sec": 0.25, "ignore_nearby_sec": 0.50, "eps_quantile": 0.10, "min_sep_sec": 0.50},
                {"window_sec": 1.2, "step_sec": 0.25, "ignore_nearby_sec": 0.50, "eps_quantile": 0.12, "min_sep_sec": 0.50},
            ],
        ),
        "ssa_component": (
            _method_ssa_component_peaks,
            [
                {"embed_sec": 2.0, "min_sep_sec": 0.40},
                {"embed_sec": 1.5, "min_sep_sec": 0.40},
            ],
        ),
        "emd_zero_crossing": (
            _method_emd_zero_crossings,
            [
                {"bandpass_hz": (0.6, 3.0), "max_imfs": 6, "sifts": 8, "imf_select": "v2"},
                {"bandpass_hz": (0.8, 2.5), "max_imfs": 6, "sifts": 10, "imf_select": "v2"},
            ],
        ),
        # Alternative: IMF chosen by proximity to the filtered signal's dominant frequency (exploratory).
        "emd_zero_crossing_dominant": (
            _method_emd_zero_crossings,
            [
                {"bandpass_hz": (0.6, 3.0), "max_imfs": 3, "sifts": 8, "imf_select": "dominant"},
                {"bandpass_hz": (0.8, 2.5), "max_imfs": 3, "sifts": 10, "imf_select": "dominant"},
            ],
        ),
        "bandpass_zero_crossing": (
            _method_bandpass_zero_crossings,
            [
                {"bandpass_hz": (0.6, 3.0)},
                {"bandpass_hz": (0.8, 2.5)},
                {"bandpass_hz": (0.6, 3.5)},
            ],
        ),
        "ar_pred_error_peaks": (
            _method_ar_prediction_error_peaks,
            [
                {"ar_order": 10, "window_sec": 2.0, "hop_sec": 0.05, "min_sep_sec": 0.40},
                {"ar_order": 16, "window_sec": 2.5, "hop_sec": 0.06, "min_sep_sec": 0.40},
            ],
        ),
        "masked_pca_recon_minima": (
            _method_masked_pca_recon_error,
            [
                {"window_sec": 1.0, "hop_sec": 0.05, "rank": 6, "mask_frac": 0.30, "min_sep_sec": 0.40, "seed": 0},
                {"window_sec": 1.2, "hop_sec": 0.06, "rank": 8, "mask_frac": 0.30, "min_sep_sec": 0.40, "seed": 0},
            ],
        ),
        "poincare_crossing": (
            _method_poincare_section_crossing,
            [
                {"bandpass_hz": (0.6, 3.0)},
                {"bandpass_hz": (0.8, 2.5)},
            ],
        ),
        "hmm_rhythm_states": (
            _method_hmm_rhythm_states,
            [
                {"bandpass_hz": (0.6, 3.0), "n_states": 4, "n_iter": 12, "downsample_hz": 25.0, "seed": 0},
                {"bandpass_hz": (0.8, 2.5), "n_states": 3, "n_iter": 12, "downsample_hz": 25.0, "seed": 0},
            ],
        ),
    }


def _score_candidate(
    corr_mean: float,
    peak_time_std: float,
    ipi_monotonic_ok: bool,
    corr_anchor_ctrl: float,
    corr_target_ctrl: float,
    rms_real: float,
    rms_ctrl: float,
) -> float:
    # Higher is better. Encourage: monotonic IPI; high corr_mean; low peak_time_std; controls collapse; real template energy.
    if not np.isfinite(corr_mean):
        return -1e9
    score = 0.0
    score += 2.0 * float(corr_mean)
    if np.isfinite(peak_time_std):
        score += 1.0 * float(max(0.0, 0.25 - peak_time_std))
    score += 0.5 if ipi_monotonic_ok else -0.5
    # controls should be near 0 and rms lower
    score += float(max(0.0, 0.20 - abs(corr_anchor_ctrl))) * 1.0
    score += float(max(0.0, 0.20 - abs(corr_target_ctrl))) * 1.0
    if np.isfinite(rms_real) and np.isfinite(rms_ctrl) and rms_ctrl > 0:
        score += float(min(2.0, rms_real / rms_ctrl)) * 0.5
    return score


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase2D: benchmark alternative event-proxy mechanisms.")
    parser.add_argument("--methods", nargs="+", default=["all"])
    parser.add_argument("--anchors", nargs="+", default=["axis:x", "magnitude"])
    parser.add_argument("--target", default="magnitude", choices=["axis:x", "axis:y", "axis:z", "magnitude"])
    parser.add_argument(
        "--controls",
        nargs="+",
        default=["real", "shuffled_anchor", "shuffled_target", "jittered_events", "half_cycle_shift"],
        help="Which conditions to evaluate. Default keeps runtime low; add stronger controls as needed.",
    )
    parser.add_argument("--min-sep-sec", type=float, default=0.40)
    parser.add_argument("--window-sec", type=float, default=0.50)
    parser.add_argument("--output-dir", default="results/phase2/phase2D_event_proxy_benchmark")
    parser.add_argument("--datasets", nargs="*", default=[])
    parser.add_argument("--max-hours", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    out_root = Path(str(args.output_dir))
    out_root.mkdir(parents=True, exist_ok=True)
    progress_path = out_root / "progress.jsonl"
    run_seed = int(args.seed)

    datasets = [d for d in (args.datasets or []) if d]
    if not datasets:
        datasets = _scan_datasets()
    if not datasets:
        raise ValueError("No datasets found under data/raw")

    reg = _method_registry()
    requested = [m.strip() for m in args.methods]
    if "all" in requested:
        methods = sorted(reg.keys())
    else:
        methods = [m for m in requested if m in reg]
    if not methods:
        raise ValueError("No valid methods selected.")

    all_results: List[Dict[str, object]] = []
    best_results: List[Dict[str, object]] = []

    for anchor in args.anchors:
        for method_name in methods:
            fn, presets = reg[method_name]
            method_dir = out_root / method_name / anchor.replace(":", "_")
            method_dir.mkdir(parents=True, exist_ok=True)

            candidate_rows: List[EvalResult] = []

            for preset_idx, preset in enumerate(presets):
                # Evaluate 3 conditions: real / shuffled_anchor / shuffled_target
                conditions = [c.strip() for c in (args.controls or []) if c.strip()]
                if not conditions:
                    conditions = ["real", "shuffled_anchor", "shuffled_target"]
                if "real" not in set(conditions):
                    conditions = ["real", *conditions]

                real_idxs_by_dataset: Dict[str, np.ndarray] = {}
                for cond in conditions:
                    templates_by_speed: Dict[str, List[np.ndarray]] = {"slow": [], "normal": [], "fast": []}
                    template_rms_by_speed: Dict[str, float] = {}
                    peak_counts: Dict[str, int] = {"slow": 0, "normal": 0, "fast": 0}
                    ipi_means_by_speed: Dict[str, List[float]] = {"slow": [], "normal": [], "fast": []}

                    for dataset in datasets:
                        speed = _speed_from_dataset(dataset)
                        if speed not in templates_by_speed:
                            continue
                        csv_path = Path("data/raw") / dataset / "Raw Data.csv"
                        t, sig_anchor = _load_signal(csv_path, anchor)
                        _, sig_target = _load_signal(csv_path, str(args.target))
                        fs = _sampling_rate(t)

                        if cond == "shuffled_anchor":
                            seed = _stable_seed(
                                "anchor",
                                cond,
                                f"run_seed={run_seed}",
                                dataset,
                                anchor,
                                method_name,
                                json.dumps(preset, sort_keys=True),
                            )
                            sig_anchor_used = _shuffle_signal(sig_anchor, seed=seed)
                            sig_target_used = sig_target
                        elif cond == "shuffled_target":
                            seed = _stable_seed(
                                "target",
                                cond,
                                f"run_seed={run_seed}",
                                dataset,
                                anchor,
                                method_name,
                                json.dumps(preset, sort_keys=True),
                            )
                            sig_anchor_used = sig_anchor
                            sig_target_used = _shuffle_signal(sig_target, seed=seed)
                        elif cond == "phase_randomized_anchor":
                            seed = _stable_seed(
                                "anchor",
                                cond,
                                f"run_seed={run_seed}",
                                dataset,
                                anchor,
                                method_name,
                                json.dumps(preset, sort_keys=True),
                            )
                            sig_anchor_used = _phase_randomize_signal(sig_anchor, seed=seed)
                            sig_target_used = sig_target
                        elif cond == "phase_randomized_target":
                            seed = _stable_seed(
                                "target",
                                cond,
                                f"run_seed={run_seed}",
                                dataset,
                                anchor,
                                method_name,
                                json.dumps(preset, sort_keys=True),
                            )
                            sig_anchor_used = sig_anchor
                            sig_target_used = _phase_randomize_signal(sig_target, seed=seed)
                        elif cond == "time_shifted_anchor":
                            seed = _stable_seed(
                                "anchor",
                                cond,
                                f"run_seed={run_seed}",
                                dataset,
                                anchor,
                                method_name,
                                json.dumps(preset, sort_keys=True),
                            )
                            sig_anchor_used = _time_shift_signal(sig_anchor, seed=seed)
                            sig_target_used = sig_target
                        elif cond == "time_shifted_target":
                            seed = _stable_seed(
                                "target",
                                cond,
                                f"run_seed={run_seed}",
                                dataset,
                                anchor,
                                method_name,
                                json.dumps(preset, sort_keys=True),
                            )
                            sig_anchor_used = sig_anchor
                            sig_target_used = _time_shift_signal(sig_target, seed=seed)
                        else:
                            sig_anchor_used = sig_anchor
                            sig_target_used = sig_target

                        try:
                            if cond == "jittered_events":
                                t_events = np.array([], dtype=float)
                            elif cond == "random_events":
                                t_events = np.array([], dtype=float)
                            elif cond == "half_cycle_shift":
                                t_events = np.array([], dtype=float)
                            else:
                                t_events = fn(t, sig_anchor_used, fs, dict(preset))
                        except Exception:
                            t_events = np.array([], dtype=float)
                        if cond == "jittered_events":
                            base = real_idxs_by_dataset.get(dataset)
                            if base is None or len(base) == 0:
                                continue
                            seed = _stable_seed(
                                "jitter",
                                cond,
                                f"run_seed={run_seed}",
                                dataset,
                                anchor,
                                method_name,
                                json.dumps(preset, sort_keys=True),
                            )
                            idxs = _jitter_event_indices(
                                np.asarray(base, dtype=int),
                                n=len(t),
                                fs=fs,
                                jitter_sec=max(0.5, float(args.window_sec)),
                                seed=seed,
                            )
                        elif cond == "random_events":
                            base = real_idxs_by_dataset.get(dataset)
                            if base is None or len(base) == 0:
                                continue
                            seed = _stable_seed(
                                "random",
                                cond,
                                f"run_seed={run_seed}",
                                dataset,
                                anchor,
                                method_name,
                                json.dumps(preset, sort_keys=True),
                            )
                            idxs = _random_event_indices(
                                n_events=int(len(base)),
                                n=len(t),
                                fs=fs,
                                min_sep_sec=float(args.min_sep_sec),
                                window_sec=float(args.window_sec),
                                seed=seed,
                            )
                        elif cond == "half_cycle_shift":
                            base = real_idxs_by_dataset.get(dataset)
                            if base is None or len(base) == 0:
                                continue
                            median_ipi = np.median(np.diff(base))
                            shift = int(round(median_ipi / 2))
                            idxs = np.clip(base + shift, 0, len(t) - 1)
                        else:
                            if len(t_events) == 0:
                                continue
                            idxs = _to_indices_from_times(t, np.asarray(t_events, dtype=float))
                        idxs = _enforce_min_sep_indices(idxs, fs, float(args.min_sep_sec))
                        if len(idxs) < 3:
                            continue
                        if cond == "real":
                            real_idxs_by_dataset[dataset] = idxs.copy()
                        peak_counts[speed] += int(len(idxs))

                        tmpl, rms = _template_eval(
                            t, sig_target_used, idxs, fs=fs, window_sec=float(args.window_sec)
                        )
                        if tmpl.size > 0:
                            templates_by_speed[speed].append(tmpl)
                        # compute IPI on this dataset and average later
                        ipi = _ipi_stats(t[idxs])
                        if np.isfinite(ipi["mean"]):
                            ipi_means_by_speed[speed].append(float(ipi["mean"]))

                    mean_templates: Dict[str, np.ndarray] = {}
                    for spd, segs in templates_by_speed.items():
                        if not segs:
                            continue
                        mean_templates[spd] = np.mean(np.vstack(segs), axis=0)
                        template_rms_by_speed[spd] = float(np.sqrt(float(np.mean(mean_templates[spd] ** 2))))

                    pairs = [("slow", "normal"), ("slow", "fast"), ("normal", "fast")]
                    corrs: Dict[str, float] = {}
                    for a, b in pairs:
                        if a in mean_templates and b in mean_templates:
                            corrs[f"{a}-{b}"] = _corr(mean_templates[a], mean_templates[b])
                        else:
                            corrs[f"{a}-{b}"] = float("nan")

                    time_axis = np.linspace(-float(args.window_sec), float(args.window_sec), 201)
                    peak_times: Dict[str, float] = {}
                    for spd, tmpl in mean_templates.items():
                        idx = int(np.argmax(np.abs(tmpl)))
                        peak_times[spd] = float(time_axis[idx])
                    peak_time_vals = [v for v in peak_times.values() if np.isfinite(v)]
                    peak_time_std = float(np.std(peak_time_vals)) if len(peak_time_vals) >= 2 else float("nan")

                    corr_vals = [v for v in corrs.values() if np.isfinite(v)]
                    corr_mean = float(np.mean(corr_vals)) if corr_vals else float("nan")

                    rms_vals = [v for v in template_rms_by_speed.values() if np.isfinite(v)]
                    rms_mean = float(np.mean(rms_vals)) if rms_vals else float("nan")

                    def _mean(xs: Iterable[float]) -> float:
                        vals = [float(v) for v in xs if np.isfinite(v)]
                        return float(np.mean(vals)) if vals else float("nan")

                    ipi_s = _mean(ipi_means_by_speed.get("slow", []))
                    ipi_n = _mean(ipi_means_by_speed.get("normal", []))
                    ipi_f = _mean(ipi_means_by_speed.get("fast", []))
                    ipi_ok = bool(np.isfinite(ipi_s) and np.isfinite(ipi_n) and np.isfinite(ipi_f) and (ipi_s > ipi_n > ipi_f))

                    row = EvalResult(
                        method=method_name,
                        anchor=anchor,
                        target=str(args.target),
                        params=dict(preset),
                        condition=cond,
                        min_sep_sec=float(args.min_sep_sec),
                        corr_mean=corr_mean,
                        corr_slow_normal=float(corrs.get("slow-normal", float("nan"))),
                        corr_slow_fast=float(corrs.get("slow-fast", float("nan"))),
                        corr_normal_fast=float(corrs.get("normal-fast", float("nan"))),
                        peak_time_std_sec=peak_time_std,
                        peak_time_slow_sec=float(peak_times.get("slow", float("nan"))),
                        peak_time_normal_sec=float(peak_times.get("normal", float("nan"))),
                        peak_time_fast_sec=float(peak_times.get("fast", float("nan"))),
                        template_rms_mean=rms_mean,
                        ipi_slow_mean=ipi_s,
                        ipi_normal_mean=ipi_n,
                        ipi_fast_mean=ipi_f,
                        ipi_monotonic_ok=ipi_ok,
                        peaks_slow=int(peak_counts.get("slow", 0)),
                        peaks_normal=int(peak_counts.get("normal", 0)),
                        peaks_fast=int(peak_counts.get("fast", 0)),
                    )
                    candidate_rows.append(row)

                # progress log per preset
                progress_path.open("a", encoding="utf-8").write(
                    json.dumps(
                        {
                            "method": method_name,
                            "anchor": anchor,
                            "preset_index": preset_idx,
                            "preset": preset,
                            "status": "done",
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                )

            # save all rows
            def _row_to_dict(r: EvalResult) -> Dict[str, object]:
                return {
                    "method": r.method,
                    "anchor": r.anchor,
                    "target": r.target,
                    "params": r.params,
                    "condition": r.condition,
                    "min_sep_sec": r.min_sep_sec,
                    "corr_mean": r.corr_mean,
                    "corr_slow_normal": r.corr_slow_normal,
                    "corr_slow_fast": r.corr_slow_fast,
                    "corr_normal_fast": r.corr_normal_fast,
                    "peak_time_std_sec": r.peak_time_std_sec,
                    "peak_time_slow_sec": r.peak_time_slow_sec,
                    "peak_time_normal_sec": r.peak_time_normal_sec,
                    "peak_time_fast_sec": r.peak_time_fast_sec,
                    "template_rms_mean": r.template_rms_mean,
                    "ipi_slow_mean": r.ipi_slow_mean,
                    "ipi_normal_mean": r.ipi_normal_mean,
                    "ipi_fast_mean": r.ipi_fast_mean,
                    "ipi_monotonic_ok": r.ipi_monotonic_ok,
                    "peaks_slow": r.peaks_slow,
                    "peaks_normal": r.peaks_normal,
                    "peaks_fast": r.peaks_fast,
                }

            rows_dict = [_row_to_dict(r) for r in candidate_rows]
            (method_dir / "all_results.json").write_text(json.dumps(rows_dict, ensure_ascii=True, indent=2), encoding="utf-8")
            all_results.extend(rows_dict)

            # select best preset based on real + controls
            best_score = -1e18
            best_pack: Optional[Dict[str, object]] = None
            # group by params (preset) using json string key
            keys = sorted({json.dumps(r.params, sort_keys=True) for r in candidate_rows})
            for key in keys:
                def _pick(cond: str) -> Optional[EvalResult]:
                    return next((r for r in candidate_rows if json.dumps(r.params, sort_keys=True) == key and r.condition == cond), None)

                real = _pick("real")
                if not real:
                    continue
                control_rows: List[EvalResult] = []
                for cond in conditions:
                    if cond == "real":
                        continue
                    r = _pick(cond)
                    if r:
                        control_rows.append(r)
                if not control_rows:
                    continue

                # Back-compat handles: keep these if available.
                anc = _pick("shuffled_anchor")
                tgt = _pick("shuffled_target")

                ctrl_corr_abs = max((abs(float(r.corr_mean)) for r in control_rows if np.isfinite(r.corr_mean)), default=float("nan"))
                ctrl_rms = float(np.nanmean([float(r.template_rms_mean) for r in control_rows]))

                s = _score_candidate(
                    corr_mean=real.corr_mean,
                    peak_time_std=real.peak_time_std_sec,
                    ipi_monotonic_ok=real.ipi_monotonic_ok,
                    corr_anchor_ctrl=ctrl_corr_abs,
                    corr_target_ctrl=ctrl_corr_abs,
                    rms_real=real.template_rms_mean,
                    rms_ctrl=ctrl_rms,
                )
                if s > best_score:
                    best_score = s
                    controls_dict: Dict[str, object] = {}
                    for r in control_rows:
                        controls_dict[r.condition] = _row_to_dict(r)
                    best_pack = {
                        "method": method_name,
                        "anchor": anchor,
                        "target": str(args.target),
                        "best_params": json.loads(key),
                        "score": float(s),
                        "real": _row_to_dict(real),
                        "controls": controls_dict,
                    }
                    if anc:
                        best_pack["shuffled_anchor"] = _row_to_dict(anc)
                    if tgt:
                        best_pack["shuffled_target"] = _row_to_dict(tgt)
            if best_pack is None:
                best_pack = {
                    "method": method_name,
                    "anchor": anchor,
                    "target": str(args.target),
                    "best_params": None,
                    "score": float("nan"),
                    "real": None,
                    "shuffled_anchor": None,
                    "shuffled_target": None,
                    "controls": {},
                }
            (method_dir / "best_result.json").write_text(json.dumps(best_pack, ensure_ascii=True, indent=2), encoding="utf-8")
            best_results.append(best_pack)

    (out_root / "all_results.json").write_text(json.dumps(all_results, ensure_ascii=True, indent=2), encoding="utf-8")
    (out_root / "best_results.json").write_text(json.dumps(best_results, ensure_ascii=True, indent=2), encoding="utf-8")

    # markdown summary
    lines = [
        "# Phase2D Event-Proxy Benchmark Summary",
        "",
        f"- anchors: {', '.join(args.anchors)}",
        f"- target: {args.target}",
        f"- min_sep_sec (post-filter): {args.min_sep_sec:.2f}",
        f"- template window: +/-{args.window_sec:.2f}s",
        "",
        "Each method/anchor stores `all_results.json` and `best_result.json` under its folder.",
        "",
        "| method | anchor | score | corr_mean(real) | ipi_monotonic_ok | corr_mean(shuf_anchor) | corr_mean(shuf_target) | template_rms_mean(real) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in best_results:
        real = item.get("real") or {}
        anc = item.get("shuffled_anchor") or {}
        tgt = item.get("shuffled_target") or {}
        lines.append(
            "| {method} | {anchor} | {score:.3f} | {corr_mean:.3f} | {ipi_ok} | {ca:.3f} | {ct:.3f} | {rms:.6f} |".format(
                method=item.get("method"),
                anchor=item.get("anchor"),
                score=float(item.get("score") if item.get("score") is not None else float("nan")),
                corr_mean=float(real.get("corr_mean", float("nan"))),
                ipi_ok=str(bool(real.get("ipi_monotonic_ok", False))),
                ca=float(anc.get("corr_mean", float("nan"))),
                ct=float(tgt.get("corr_mean", float("nan"))),
                rms=float(real.get("template_rms_mean", float("nan"))),
            )
        )
    (out_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
