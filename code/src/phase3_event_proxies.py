from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt, find_peaks, hilbert, stft, welch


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
class Candidate2CandidateScore:
    hypothesis_name: str
    hypothesis_freq_hz: float
    imf_index: int
    imf_freq_hz: float
    event_count: int
    cadence_hz: float
    median_ipi_sec: float
    variation: float
    cadence_ok: bool
    score: Tuple[float, float, float, float]
    chosen: bool = False


@dataclass(frozen=True)
class Candidate2Selection:
    bandpassed: np.ndarray
    f_target_hz: float
    f_step_hz: float
    imfs: List[np.ndarray]
    imf_freqs_hz: List[float]
    candidate_indices: List[int]
    selected_index: int
    selected_imf: np.ndarray
    selected_freq_hz: float
    selected_variation: float
    selection_mode: str
    candidate_scores: List[Candidate2CandidateScore]


def _dominant_freq_hz_windowed(
    x: np.ndarray,
    fs: float,
    band: Tuple[float, float],
    *,
    window_sec: float = 4.0,
) -> float:
    nperseg = min(len(x), max(8, int(round(float(window_sec) * float(fs)))))
    f, pxx = welch(x.astype(float), fs=fs, nperseg=nperseg)
    lo, hi = band
    mask = (f >= lo) & (f <= hi)
    if not np.any(mask):
        return float("nan")
    ff = f[mask]
    pp = pxx[mask]
    if pp.size == 0 or float(np.max(pp)) <= 0:
        return float("nan")
    return float(ff[int(np.argmax(pp))])


def _extract_candidate2_imfs(
    t: np.ndarray,
    x: np.ndarray,
    fs: float,
    *,
    band: Tuple[float, float],
    target_window_sec: float = 4.0,
    max_imfs: int = 6,
    sifts: int = 8,
    gap_ratio_thresh: float = 0.25,
) -> List[np.ndarray]:
    residual = x.astype(float)
    imfs: List[np.ndarray] = []
    freqs: List[float] = []
    for _ in range(int(max_imfs)):
        h = residual.copy()
        for _ in range(int(sifts)):
            h = _emd_sift_once(h, t)
        imfs.append(h)
        freqs.append(_dominant_freq_hz_windowed(h, fs, band=band, window_sec=target_window_sec))
        residual = residual - h
        if len(freqs) >= 4:
            prev = freqs[-2]
            prev2 = freqs[-3]
            cur = freqs[-1]
            if np.isfinite(prev2) and np.isfinite(prev) and np.isfinite(cur) and prev2 > 0 and prev > 0:
                gap_prev = abs(prev - prev2) / prev2
                gap_cur = abs(cur - prev) / prev
                if gap_prev <= float(gap_ratio_thresh) and gap_cur <= float(gap_ratio_thresh):
                    break
    return imfs


def _upward_zero_crossing_times(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    zc = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    times = [_interp_crossing_time(t, s, int(i), int(i + 1), y0=0.0) for i in zc]
    return np.asarray(times, dtype=float)


def _event_interval_variation(times: np.ndarray) -> float:
    if len(times) < 3:
        return float("nan")
    intervals = np.diff(times.astype(float))
    mean = float(np.mean(intervals))
    if not np.isfinite(mean) or mean <= 0:
        return float("nan")
    return float(np.std(intervals) / mean)


def _median_ipi_sec(times: np.ndarray) -> float:
    if len(times) < 2:
        return float("nan")
    return float(np.median(np.diff(times.astype(float))))


def _cadence_hz_from_times(times: np.ndarray) -> float:
    med_ipi = _median_ipi_sec(times)
    if not np.isfinite(med_ipi) or med_ipi <= 0:
        return float("nan")
    return float(1.0 / med_ipi)


def select_candidate2_imf(
    t: np.ndarray,
    sig: np.ndarray,
    fs: float,
    *,
    bandpass_hz: Tuple[float, float] = (0.6, 3.0),
    max_imfs: int = 6,
    sifts: int = 8,
    target_window_sec: float = 4.0,
    gap_ratio_thresh: float = 0.25,
    candidate_ratio: float = 0.25,
    min_event_count: int = 3,
    cadence_tolerance_ratio: float = 0.35,
) -> Candidate2Selection:
    low, high = bandpass_hz
    x = bandpass(demean_and_scale(sig), fs, float(low), float(high))
    imfs = _extract_candidate2_imfs(
        t,
        x,
        fs,
        band=(float(low), float(high)),
        target_window_sec=target_window_sec,
        max_imfs=max_imfs,
        sifts=sifts,
        gap_ratio_thresh=gap_ratio_thresh,
    )
    f_target = _dominant_freq_hz_windowed(x, fs, band=(float(low), float(high)), window_sec=target_window_sec)
    if not np.isfinite(f_target):
        f_target = _dominant_freq_hz(x, fs, band=(float(low), float(high)))
    if not np.isfinite(f_target):
        f_target = 0.5 * (float(low) + float(high))
    f_step = float(2.0 * f_target)
    step_enabled = bool(float(low) <= f_step <= float(high))

    freqs = [
        _dominant_freq_hz_windowed(imf, fs, band=(float(low), float(high)), window_sec=target_window_sec)
        for imf in imfs
    ]
    hypotheses: List[Tuple[str, float]] = [("base", float(f_target))]
    if step_enabled:
        hypotheses.append(("step", float(f_step)))

    candidate_indices_set = set()
    candidate_scores: List[Candidate2CandidateScore] = []
    for hyp_name, hyp_freq in hypotheses:
        for idx, f0 in enumerate(freqs):
            if not np.isfinite(f0):
                continue
            if abs(float(f0) - float(hyp_freq)) > float(candidate_ratio) * float(hyp_freq):
                continue
            candidate_indices_set.add(idx)
            times = _upward_zero_crossing_times(t, imfs[idx])
            variation = _event_interval_variation(times)
            med_ipi = _median_ipi_sec(times)
            cadence_hz = _cadence_hz_from_times(times)
            cadence_ok = bool(
                np.isfinite(cadence_hz)
                and np.isfinite(hyp_freq)
                and abs(float(cadence_hz) - float(hyp_freq)) <= float(cadence_tolerance_ratio) * float(hyp_freq)
            )
            score = (
                0.0 if cadence_ok else 1.0,
                abs(float(cadence_hz) - float(hyp_freq)) if np.isfinite(cadence_hz) else float("inf"),
                abs(float(f0) - float(hyp_freq)),
                variation if np.isfinite(variation) and len(times) >= int(min_event_count) else float("inf"),
            )
            candidate_scores.append(
                Candidate2CandidateScore(
                    hypothesis_name=hyp_name,
                    hypothesis_freq_hz=float(hyp_freq),
                    imf_index=int(idx),
                    imf_freq_hz=float(f0),
                    event_count=int(len(times)),
                    cadence_hz=float(cadence_hz) if np.isfinite(cadence_hz) else float("nan"),
                    median_ipi_sec=float(med_ipi) if np.isfinite(med_ipi) else float("nan"),
                    variation=float(variation) if np.isfinite(variation) else float("nan"),
                    cadence_ok=cadence_ok,
                    score=score,
                )
            )

    candidate_indices = sorted(candidate_indices_set)
    valid_scores = [
        c for c in candidate_scores if c.event_count >= int(min_event_count) and np.isfinite(c.variation)
    ]

    if valid_scores:
        chosen = min(valid_scores, key=lambda c: c.score)
        selected_index = int(chosen.imf_index)
        selection_mode = f"dual_hypothesis_{chosen.hypothesis_name}"
        selected_variation = float(chosen.variation)
    else:
        finite = [i for i, f0 in enumerate(freqs) if np.isfinite(f0)]
        if finite:
            hyp_ref = float(f_step) if step_enabled else float(f_target)
            selected_index = min(
                finite,
                key=lambda idx: min(abs(float(freqs[idx]) - float(f_target)), abs(float(freqs[idx]) - hyp_ref)),
            )
            selected_variation = float("nan")
        else:
            selected_index = 0
            selected_variation = float("nan")
        selection_mode = "fallback_closest_freq"

    chosen_scores: List[Candidate2CandidateScore] = []
    for c in candidate_scores:
        chosen_scores.append(
            Candidate2CandidateScore(
                hypothesis_name=c.hypothesis_name,
                hypothesis_freq_hz=c.hypothesis_freq_hz,
                imf_index=c.imf_index,
                imf_freq_hz=c.imf_freq_hz,
                event_count=c.event_count,
                cadence_hz=c.cadence_hz,
                median_ipi_sec=c.median_ipi_sec,
                variation=c.variation,
                cadence_ok=c.cadence_ok,
                score=c.score,
                chosen=bool(c.imf_index == selected_index and selection_mode.startswith("dual_hypothesis")),
            )
        )

    return Candidate2Selection(
        bandpassed=x,
        f_target_hz=float(f_target),
        f_step_hz=float(f_step) if step_enabled else float("nan"),
        imfs=imfs,
        imf_freqs_hz=[float(v) if np.isfinite(v) else float("nan") for v in freqs],
        candidate_indices=[int(v) for v in candidate_indices],
        selected_index=int(selected_index),
        selected_imf=imfs[selected_index],
        selected_freq_hz=float(freqs[selected_index]) if np.isfinite(freqs[selected_index]) else float("nan"),
        selected_variation=float(selected_variation),
        selection_mode=selection_mode,
        candidate_scores=chosen_scores,
    )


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
    max_imfs: int = 6,
    sifts: int = 8,
    min_sep_sec: float = 0.20,
    imf_select: str = "v2",
) -> np.ndarray:
    sel = str(imf_select).strip().lower()
    if sel not in {"v2", "dominant", "center"}:
        sel = "v2"
    if sel == "v2":
        selected = select_candidate2_imf(
            t,
            sig,
            fs,
            bandpass_hz=bandpass_hz,
            max_imfs=max_imfs,
            sifts=sifts,
        )
        times = _upward_zero_crossing_times(t, selected.selected_imf)
    else:
        low, high = bandpass_hz
        x = bandpass(demean_and_scale(sig), fs, float(low), float(high))
        imfs = _emd_extract_imfs(t, x, max_imfs=max_imfs, sifts=sifts)
        best_imf = imfs[0]
        best_score = -1.0
        f_target = _dominant_freq_hz(x, fs, band=(float(low), float(high))) if sel == "dominant" else float("nan")
        if not np.isfinite(f_target):
            f_target = 0.5 * (float(low) + float(high))
        for imf in imfs:
            f0 = _dominant_freq_hz(imf, fs, band=(float(low), float(high)))
            if np.isfinite(f0):
                score = -abs(f0 - float(f_target))
                if score > best_score:
                    best_score = score
                    best_imf = imf
        times = _upward_zero_crossing_times(t, best_imf)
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


def proxy_energy_ratio_events(
    t: np.ndarray,
    sig: np.ndarray,
    fs: float,
    *,
    low_band_hz: Tuple[float, float] = (0.6, 2.0),
    high_band_hz: Tuple[float, float] = (2.0, 6.0),
    min_sep_sec: float = 0.40,
) -> np.ndarray:
    x = demean_and_scale(sig)
    a = bandpass(x, fs, float(low_band_hz[0]), float(low_band_hz[1]))
    b = bandpass(x, fs, float(high_band_hz[0]), float(high_band_hz[1]))
    ea = np.abs(hilbert(a))
    eb = np.abs(hilbert(b))
    ratio = ea / (eb + 1e-9)
    ratio = ratio - float(np.mean(ratio))
    distance = max(1, int(round(float(min_sep_sec) * float(fs))))
    peaks, _ = find_peaks(ratio, distance=distance)
    idxs = np.asarray(peaks, dtype=int)
    return enforce_min_sep_indices(idxs, fs=fs, min_sep_sec=min_sep_sec)


def proxy_highband_energy_peaks_events(
    t: np.ndarray,
    sig: np.ndarray,
    fs: float,
    *,
    high_band_hz: Tuple[float, float] = (2.0, 6.0),
    min_sep_sec: float = 0.40,
) -> np.ndarray:
    x = demean_and_scale(sig)
    b = bandpass(x, fs, float(high_band_hz[0]), float(high_band_hz[1]))
    eb = np.abs(hilbert(b))
    eb = eb - float(np.mean(eb))
    distance = max(1, int(round(float(min_sep_sec) * float(fs))))
    peaks, _ = find_peaks(eb, distance=distance)
    idxs = np.asarray(peaks, dtype=int)
    return enforce_min_sep_indices(idxs, fs=fs, min_sep_sec=min_sep_sec)


def _spectral_entropy(pxx: np.ndarray, eps: float = 1e-12) -> float:
    p = pxx.astype(float)
    p = p / (float(np.sum(p)) + float(eps))
    return float(-np.sum(p * np.log(p + float(eps))))


def proxy_spectral_entropy_minima_events(
    t: np.ndarray,
    sig: np.ndarray,
    fs: float,
    *,
    bandpass_hz: Tuple[float, float] = (0.6, 6.0),
    window_sec: float = 1.0,
    hop_sec: float = 0.05,
    min_sep_sec: float = 0.40,
) -> np.ndarray:
    """
    Spectral-entropy minima proxy:
      - compute STFT on demeaned/scaled signal
      - compute entropy of band-limited power spectrum per time frame
      - detect minima (peaks of -entropy) as event times
    """
    low, high = bandpass_hz
    nperseg = max(16, int(round(float(window_sec) * float(fs))))
    noverlap = max(0, nperseg - int(round(float(hop_sec) * float(fs))))
    f, tt, Zxx = stft(demean_and_scale(sig), fs=float(fs), nperseg=nperseg, noverlap=noverlap)
    pxx = np.abs(Zxx) ** 2
    band = (f >= float(low)) & (f <= float(high))
    if not np.any(band):
        band = (f >= 0.0) & (f <= float(fs) / 2.0)
    ent = np.array([_spectral_entropy(pxx[band, i]) for i in range(pxx.shape[1])], dtype=float)
    distance = max(1, int(round(float(min_sep_sec) / max(float(hop_sec), 1e-6))))
    peaks, _ = find_peaks(-ent, distance=distance)
    if len(peaks) == 0:
        return np.array([], dtype=int)
    t0 = float(t[0]) if len(t) else 0.0
    times = t0 + tt[peaks].astype(float)
    idxs = np.searchsorted(t, times, side="left")
    idxs = np.clip(idxs, 0, len(t) - 1).astype(int)
    return enforce_min_sep_indices(idxs, fs=fs, min_sep_sec=min_sep_sec)


def proxy_masked_pca_recon_minima_events(
    t: np.ndarray,
    sig: np.ndarray,
    fs: float,
    *,
    window_sec: float = 1.0,
    hop_sec: float = 0.05,
    rank: int = 6,
    mask_frac: float = 0.30,
    min_sep_sec: float = 0.40,
    seed: int = 0,
) -> np.ndarray:
    """
    Masked PCA reconstruction-error minima proxy (band-agnostic):
      - slice signal into overlapping windows
      - learn low-rank basis via SVD
      - randomly mask a fraction of samples, reconstruct from basis, compute RMS error
      - interpret minima (peaks of -error) as "most predictable rhythm moments"
    """
    x = demean_and_scale(sig)
    win = max(16, int(round(float(window_sec) * float(fs))))
    hop = max(1, int(round(float(hop_sec) * float(fs))))
    windows: List[np.ndarray] = []
    centers: List[float] = []
    for start in range(0, len(x) - win, hop):
        end = start + win
        w = x[start:end].copy()
        w = w - float(np.mean(w))
        windows.append(w)
        centers.append(float(t[start + win // 2]))
    if len(windows) < max(10, int(rank) + 2):
        return np.array([], dtype=int)
    W = np.vstack(windows)  # (n, win)
    _, _, Vt = np.linalg.svd(W, full_matrices=False)
    r = int(max(1, min(int(rank), Vt.shape[0])))
    B = Vt[:r].T  # (win, r)
    rng = np.random.default_rng(int(seed))
    errs: List[float] = []
    for i in range(W.shape[0]):
        w = W[i].copy()
        mask = rng.random(win) < float(mask_frac)
        obs = w.copy()
        obs[mask] = 0.0
        if np.all(mask) or np.all(~mask):
            errs.append(float("inf"))
            continue
        coef, *_ = np.linalg.lstsq(B[~mask], obs[~mask], rcond=None)
        recon = B @ coef
        err = w - recon
        errs.append(float(np.sqrt(float(np.mean(err**2)))))
    e = np.asarray(errs, dtype=float)
    distance = max(1, int(round(float(min_sep_sec) / max(float(hop_sec), 1e-6))))
    peaks, _ = find_peaks(-e, distance=distance)
    if len(peaks) == 0:
        return np.array([], dtype=int)
    times = np.asarray([centers[int(i)] for i in peaks], dtype=float)
    idxs = np.searchsorted(t, times, side="left")
    idxs = np.clip(idxs, 0, len(t) - 1).astype(int)
    return enforce_min_sep_indices(idxs, fs=fs, min_sep_sec=min_sep_sec)
