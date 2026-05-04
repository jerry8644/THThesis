#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences, welch


def _resolve_repo_root() -> Path:
    here = Path(__file__).resolve()
    for cand in [here.parents[2], here.parents[1]]:
        if (cand / "data" / "raw").exists():
            return cand
    return here.parents[1]


REPO_ROOT = _resolve_repo_root()
CODE_ROOT = REPO_ROOT / "code"
for p in [REPO_ROOT, CODE_ROOT]:
    sp = str(p)
    if p.exists() and sp not in sys.path:
        sys.path.insert(0, sp)

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])

from src.phase2_axis_stability import _load_signal, _sampling_rate, _speed_from_dataset  # noqa: E402
from src.phase3_eval_utils import assess_time_series_quality, resample_uniform_time_series  # noqa: E402
from scripts._dataset_selection import dataset_keys_to_csv_paths, select_datasets  # noqa: E402


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-z))


def _window_matrix(sig: np.ndarray, half: int) -> np.ndarray:
    n = len(sig)
    w = 2 * half + 1
    X = np.zeros((n, w), dtype=float)
    for i in range(w):
        shift = i - half
        if shift < 0:
            X[-shift:, i] = sig[: n + shift]
        elif shift > 0:
            X[: n - shift, i] = sig[shift:]
        else:
            X[:, i] = sig
    return X


def _load_scaler(model_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    p = model_dir / "scaler.npz"
    if not p.exists():
        raise FileNotFoundError(f"Missing scaler.npz in {model_dir}")
    d = np.load(p)
    mu = np.asarray(d["mu"], dtype=float)
    sd = np.asarray(d["sd"], dtype=float)
    sd[sd == 0] = 1.0
    return mu, sd


def _load_weights(model_dir: Path) -> Tuple[np.ndarray, float]:
    w = np.load(model_dir / "weights.npy").astype(float)
    b = float((model_dir / "bias.txt").read_text(encoding="utf-8").strip())
    return w, b


def _events_from_probs(t: np.ndarray, p: np.ndarray, fs: float, min_sep_sec: float) -> np.ndarray:
    if len(p) == 0:
        return np.array([], dtype=int)
    distance = max(1, int(round(float(min_sep_sec) * float(fs))))
    # simple local maxima
    peaks = np.where((p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]))[0] + 1
    if len(peaks) == 0:
        return np.array([], dtype=int)
    # greedily keep peaks with min separation
    peaks = peaks[np.argsort(p[peaks])[::-1]]
    kept: List[int] = []
    for idx in peaks:
        if not kept:
            kept.append(int(idx))
            continue
        if min(abs(int(idx) - int(j)) for j in kept) >= distance:
            kept.append(int(idx))
    kept = sorted(kept)
    return np.asarray(kept, dtype=int)


def _dominant_freq_hz(x: np.ndarray, fs: float, band_hz: Tuple[float, float], window_sec: float) -> float:
    if len(x) < 8 or not np.isfinite(fs) or fs <= 0:
        return float("nan")
    nperseg = min(len(x), max(8, int(round(float(window_sec) * float(fs)))))
    ff, pxx = welch(x.astype(float), fs=float(fs), nperseg=nperseg)
    lo, hi = float(band_hz[0]), float(band_hz[1])
    mask = (ff >= lo) & (ff <= hi)
    if not np.any(mask):
        return float("nan")
    ff = ff[mask]
    pxx = pxx[mask]
    if pxx.size == 0 or float(np.max(pxx)) <= 0:
        return float("nan")
    return float(ff[int(np.argmax(pxx))])


def _local_cadence_track(
    t: np.ndarray,
    sig: np.ndarray,
    fs: float,
    *,
    window_sec: float,
    hop_sec: float,
    band_hz: Tuple[float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(sig)
    if n < 8:
        return np.array([], dtype=float), np.array([], dtype=float)
    win = max(8, int(round(float(window_sec) * float(fs))))
    hop = max(1, int(round(float(hop_sec) * float(fs))))
    centers: List[float] = []
    hz_vals: List[float] = []
    for start in range(0, max(1, n - win + 1), hop):
        end = min(n, start + win)
        if end - start < 8:
            continue
        cur = sig[start:end].astype(float)
        hz = _dominant_freq_hz(cur, fs, band_hz=band_hz, window_sec=window_sec)
        centers.append(float(t[start:end][len(cur) // 2]))
        hz_vals.append(hz)
    hz_arr = np.asarray(hz_vals, dtype=float)
    centers_arr = np.asarray(centers, dtype=float)
    finite = np.isfinite(hz_arr) & (hz_arr > 0)
    if np.any(finite):
        return centers_arr[finite], hz_arr[finite]
    return np.array([], dtype=float), np.array([], dtype=float)


def _interp_local_hz(query_t: np.ndarray, cadence_t: np.ndarray, cadence_hz: np.ndarray, fallback_hz: float) -> np.ndarray:
    if cadence_t.size == 0 or cadence_hz.size == 0:
        return np.full_like(query_t, float(fallback_hz), dtype=float)
    if cadence_t.size == 1:
        return np.full_like(query_t, float(cadence_hz[0]), dtype=float)
    return np.interp(query_t, cadence_t, cadence_hz, left=float(cadence_hz[0]), right=float(cadence_hz[-1])).astype(float)


def _segment_boundaries(local_t: np.ndarray, n: int, fs: float, t0: float) -> List[Tuple[int, int]]:
    if local_t.size == 0:
        return [(0, n)]
    mids = [(float(local_t[i]) + float(local_t[i + 1])) * 0.5 for i in range(local_t.size - 1)]
    idxs = [0]
    idxs.extend([max(0, min(n, int(round((m - float(t0)) * float(fs))))) for m in mids])
    idxs.append(n)
    out: List[Tuple[int, int]] = []
    for a, b in zip(idxs[:-1], idxs[1:], strict=False):
        if b > a:
            out.append((int(a), int(b)))
    return out or [(0, n)]


def _adaptive_smooth_probs(
    t: np.ndarray,
    p: np.ndarray,
    fs: float,
    local_t: np.ndarray,
    local_hz: np.ndarray,
    *,
    smooth_ratio: float,
    smooth_bounds_sec: Tuple[float, float],
) -> np.ndarray:
    if len(p) == 0:
        return p.astype(float)
    if local_t.size == 0 or local_hz.size == 0:
        return p.astype(float)
    out = np.zeros_like(p, dtype=float)
    bounds = _segment_boundaries(local_t, len(p), fs, float(t[0]))
    for seg_idx, (a, b) in enumerate(bounds):
        hz = float(local_hz[min(seg_idx, len(local_hz) - 1)])
        period = 1.0 / hz if np.isfinite(hz) and hz > 0 else float(np.median(np.diff(t))) * 10.0
        smooth_sec = float(np.clip(float(smooth_ratio) * period, float(smooth_bounds_sec[0]), float(smooth_bounds_sec[1])))
        k = max(1, int(round(float(smooth_sec) * float(fs))))
        seg_smoothed = _smooth_moving_average(p, k=k)
        out[a:b] = seg_smoothed[a:b]
    return out


def _adaptive_event_pick(
    t: np.ndarray,
    p: np.ndarray,
    fs: float,
    local_t: np.ndarray,
    local_hz: np.ndarray,
    *,
    fallback_min_sep_sec: float,
    prominence_quantile: float,
    min_sep_ratio: float,
    min_sep_bounds_sec: Tuple[float, float],
    cadence_tol_ratio: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    peaks, _ = find_peaks(p.astype(float))
    if peaks.size == 0:
        return np.array([], dtype=int), {"candidate_count": 0.0, "kept_count": 0.0, "prominence_threshold": float("nan")}
    prominences = peak_prominences(p.astype(float), peaks)[0].astype(float)
    prom_thr = float(np.quantile(prominences, float(prominence_quantile))) if prominences.size else float("nan")
    local_hz_at_peak = _interp_local_hz(t[peaks].astype(float), local_t, local_hz, fallback_hz=1.0 / max(float(fallback_min_sep_sec), 1e-6))
    order = np.argsort(prominences)[::-1]
    kept: List[int] = []
    kept_prom: Dict[int, float] = {}
    for order_idx in order:
        peak_idx = int(peaks[order_idx])
        prom = float(prominences[order_idx])
        if np.isfinite(prom_thr) and prom < prom_thr:
            continue
        hz = float(local_hz_at_peak[order_idx])
        period = 1.0 / hz if np.isfinite(hz) and hz > 0 else float(fallback_min_sep_sec)
        min_sep = float(np.clip(float(min_sep_ratio) * period, float(min_sep_bounds_sec[0]), float(min_sep_bounds_sec[1])))
        if kept:
            too_close = False
            for old in kept:
                old_hz = float(_interp_local_hz(np.asarray([t[old]], dtype=float), local_t, local_hz, fallback_hz=hz)[0])
                old_period = 1.0 / old_hz if np.isfinite(old_hz) and old_hz > 0 else float(fallback_min_sep_sec)
                old_min_sep = float(np.clip(float(min_sep_ratio) * old_period, float(min_sep_bounds_sec[0]), float(min_sep_bounds_sec[1])))
                if abs(float(t[peak_idx]) - float(t[old])) < max(min_sep, old_min_sep):
                    too_close = True
                    break
            if too_close:
                continue
        kept.append(peak_idx)
        kept_prom[peak_idx] = prom
    kept = sorted(set(int(x) for x in kept))
    changed = True
    while changed and len(kept) >= 2:
        changed = False
        for i in range(len(kept) - 1):
            left = int(kept[i])
            right = int(kept[i + 1])
            interval = float(t[right] - t[left])
            mid_hz = float(_interp_local_hz(np.asarray([(float(t[left]) + float(t[right])) * 0.5], dtype=float), local_t, local_hz, fallback_hz=1.0 / max(float(fallback_min_sep_sec), 1e-6))[0])
            if not np.isfinite(mid_hz) or mid_hz <= 0:
                continue
            target = 1.0 / mid_hz
            if interval < (1.0 - float(cadence_tol_ratio)) * target:
                drop = left if kept_prom.get(left, 0.0) < kept_prom.get(right, 0.0) else right
                kept.remove(drop)
                changed = True
                break
    return np.asarray(kept, dtype=int), {
        "candidate_count": float(len(peaks)),
        "kept_count": float(len(kept)),
        "prominence_threshold": prom_thr,
    }


def _smooth_moving_average(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) == 0:
        return x.astype(float)
    k = int(k)
    if k % 2 == 0:
        k += 1
    w = np.ones(k, dtype=float) / float(k)
    # pad edges to avoid shrink
    pad = k // 2
    xp = np.pad(x.astype(float), (pad, pad), mode="edge")
    y = np.convolve(xp, w, mode="valid")
    return y.astype(float)


def _events_from_probs_thresholded(t: np.ndarray, p: np.ndarray, fs: float, min_sep_sec: float, thr: float) -> np.ndarray:
    if len(p) == 0:
        return np.array([], dtype=int)
    thr = float(thr)
    peaks = _events_from_probs(t, p, fs=fs, min_sep_sec=min_sep_sec)
    if len(peaks) == 0:
        return peaks
    keep = p[peaks] >= thr
    return peaks[keep]


def _template_mean(
    t: np.ndarray,
    sig: np.ndarray,
    event_idxs: np.ndarray,
    fs: float,
    window_sec: float,
    template_len: int = 201,
) -> np.ndarray:
    half_len = int(round(float(window_sec) * float(fs)))
    if half_len < 2:
        return np.array([], dtype=float)
    segs: List[np.ndarray] = []
    for idx in event_idxs:
        start = int(idx) - half_len
        end = int(idx) + half_len + 1
        if start < 0 or end > len(sig):
            continue
        s = sig[start:end].astype(float)
        s = s - float(np.mean(s))
        x = np.linspace(0.0, 1.0, len(s))
        x_new = np.linspace(0.0, 1.0, template_len)
        segs.append(np.interp(x_new, x, s))
    if not segs:
        return np.array([], dtype=float)
    return np.mean(np.vstack(segs), axis=0)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) != len(b) or len(a) == 0:
        return float("nan")
    if float(np.std(a)) == 0 or float(np.std(b)) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Apply a trained Phase3 logreg model to produce refined event predictions.")
    p.add_argument("--model-dir", required=True, help="Output dir from phase3_learnability_logreg.py")
    p.add_argument("--signal", default="magnitude", choices=["axis:x", "axis:y", "axis:z", "magnitude"])
    p.add_argument(
        "--manifest",
        default="",
        help=(
            "Path to a datasets manifest CSV (with dataset_key column). "
            "If provided, ONLY those datasets are processed. "
            "Fail-fast if no dataset selection is given."
        ),
    )
    p.add_argument(
        "--dataset-glob",
        action="append",
        default=[],
        help=(
            "Optional dataset selection (repeatable). "
            "If pattern contains '/', it matches full dataset_key like 'iphone_walk_switch_*/Data 1'. "
            "Otherwise it matches the dataset folder name like 'iphone_walk_switch_*'."
        ),
    )
    p.add_argument(
        "--dataset-prefix",
        action="append",
        default=[],
        help=(
            "Optional: only run on datasets whose key starts with this prefix (repeatable). "
            "Example: --dataset-prefix iphone_walk_handheld_"
        ),
    )
    p.add_argument("--half-window-sec", type=float, default=0.30)
    p.add_argument("--min-sep-sec", type=float, default=0.30)
    p.add_argument("--smooth-sec", type=float, default=0.0, help="Moving-average smoothing on p(t) before peak picking.")
    p.add_argument("--threshold", type=float, default=float("nan"), help="Optional peak score threshold on p(t).")
    p.add_argument("--template-window-sec", type=float, default=0.30)
    p.add_argument("--refinement-mode", choices=["fixed", "adaptive"], default="fixed")
    p.add_argument("--cadence-window-sec", type=float, default=4.0)
    p.add_argument("--cadence-hop-sec", type=float, default=1.0)
    p.add_argument("--cadence-band-low", type=float, default=0.6)
    p.add_argument("--cadence-band-high", type=float, default=3.0)
    p.add_argument("--adaptive-smooth-ratio", type=float, default=0.10)
    p.add_argument("--adaptive-smooth-min-sec", type=float, default=0.04)
    p.add_argument("--adaptive-smooth-max-sec", type=float, default=0.10)
    p.add_argument("--adaptive-min-sep-ratio", type=float, default=0.65)
    p.add_argument("--adaptive-min-sep-min-sec", type=float, default=0.30)
    p.add_argument("--adaptive-min-sep-max-sec", type=float, default=0.60)
    p.add_argument("--adaptive-prominence-quantile", type=float, default=0.25)
    p.add_argument("--adaptive-cadence-tol-ratio", type=float, default=0.35)
    p.add_argument("--qa-min-duration-sec", type=float, default=10.0)
    p.add_argument("--qa-max-missing-ratio", type=float, default=0.02)
    p.add_argument("--qa-max-gap-sec", type=float, default=0.50)
    p.add_argument("--qa-resample-sampling-cv", type=float, default=0.05)
    p.add_argument("--qa-max-sampling-cv", type=float, default=0.10)
    p.add_argument("--qa-max-abnormal-ratio", type=float, default=0.02)
    p.add_argument("--output-dir", default="", help="Default: results/phase3/phase3_refined_<tag>")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    model_dir = Path(args.model_dir).expanduser().resolve()
    out_root = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "results" / f"phase3_refined_{_now_tag()}")
    out_root.mkdir(parents=True, exist_ok=True)

    mu, sd = _load_scaler(model_dir)
    w, b = _load_weights(model_dir)

    data_root = REPO_ROOT / "data" / "raw"
    sel = select_datasets(
        data_root=data_root,
        manifest=str(args.manifest),
        dataset_globs=list(args.dataset_glob or []),
        dataset_prefixes=list(args.dataset_prefix or []),
    )
    csvs = dataset_keys_to_csv_paths(REPO_ROOT, sel.dataset_keys)
    pd.DataFrame({"dataset_key": sel.dataset_keys}).to_csv(out_root / "datasets_used.csv", index=False)

    per_ds_rows: List[Dict[str, Any]] = []
    qa_rows: List[Dict[str, Any]] = []
    templates_by_speed: Dict[str, List[np.ndarray]] = {"slow": [], "normal": [], "fast": [], "unknown": []}

    for csv_path in csvs:
        dataset = str(csv_path.parent.relative_to(data_root))
        speed = _speed_from_dataset(dataset)
        t, sig = _load_signal(csv_path, str(args.signal))
        qa = assess_time_series_quality(
            t,
            sig,
            min_duration_sec=float(args.qa_min_duration_sec),
            max_missing_ratio=float(args.qa_max_missing_ratio),
            max_gap_sec=float(args.qa_max_gap_sec),
            resample_sampling_cv=float(args.qa_resample_sampling_cv),
            max_sampling_cv=float(args.qa_max_sampling_cv),
            max_abnormal_ratio=float(args.qa_max_abnormal_ratio),
        )
        qa_row = {
            "dataset": dataset,
            "speed": speed,
            "qa_status": qa.status,
            "qa_reason": qa.reason,
            "qa_resampled": bool(qa.resampled),
            "qa_missing_ratio": qa.missing_ratio,
            "qa_duration_sec": qa.duration_sec,
            "qa_sampling_rate_hz": qa.sampling_rate_hz,
            "qa_sampling_cv": qa.sampling_cv,
            "qa_max_gap_sec": qa.max_gap_sec,
            "qa_abnormal_ratio": qa.abnormal_ratio,
        }
        if qa.status != "pass":
            qa_rows.append(qa_row)
            per_ds_rows.append(
                {
                    "dataset": dataset,
                    "speed": speed,
                    "n_samples": int(len(t)),
                    "event_count": 0,
                    "ipi_mean": float("nan"),
                    "ipi_cv": float("nan"),
                    **qa_row,
                }
            )
            continue
        if qa.resampled:
            t, sig = resample_uniform_time_series(t, sig)
        qa_rows.append(qa_row)
        fs = _sampling_rate(t)
        half = int(round(float(args.half_window_sec) * float(fs)))
        X = _window_matrix(sig.astype(float), half=half)
        if half > 0 and len(t) > 2 * half:
            sl = slice(half, len(t) - half)
            X = X[sl]
            t_use = t[sl]
            sig_use = sig[sl]
        else:
            continue
        out_ds = out_root / "per_dataset" / dataset.replace("/", "__")
        out_ds.mkdir(parents=True, exist_ok=True)
        X = (X - mu) / sd
        p = _sigmoid(X @ w + b)
        refinement_meta: Dict[str, float] = {}
        p_used = p.astype(float)
        if str(args.refinement_mode) == "adaptive":
            local_t, local_hz = _local_cadence_track(
                t_use,
                sig_use.astype(float),
                fs=fs,
                window_sec=float(args.cadence_window_sec),
                hop_sec=float(args.cadence_hop_sec),
                band_hz=(float(args.cadence_band_low), float(args.cadence_band_high)),
            )
            fallback_hz = _dominant_freq_hz(
                sig_use.astype(float),
                fs,
                band_hz=(float(args.cadence_band_low), float(args.cadence_band_high)),
                window_sec=float(args.cadence_window_sec),
            )
            if not np.isfinite(fallback_hz) or fallback_hz <= 0:
                fallback_hz = 1.0 / max(float(args.min_sep_sec), 1e-6)
            if local_t.size == 0:
                local_t = np.asarray([float(t_use[len(t_use) // 2])], dtype=float)
                local_hz = np.asarray([float(fallback_hz)], dtype=float)
            p_used = _adaptive_smooth_probs(
                t_use,
                p_used,
                fs,
                local_t,
                local_hz,
                smooth_ratio=float(args.adaptive_smooth_ratio),
                smooth_bounds_sec=(float(args.adaptive_smooth_min_sec), float(args.adaptive_smooth_max_sec)),
            )
            ev_idxs, refinement_meta = _adaptive_event_pick(
                t_use,
                p_used,
                fs,
                local_t,
                local_hz,
                fallback_min_sep_sec=float(args.min_sep_sec),
                prominence_quantile=float(args.adaptive_prominence_quantile),
                min_sep_ratio=float(args.adaptive_min_sep_ratio),
                min_sep_bounds_sec=(float(args.adaptive_min_sep_min_sec), float(args.adaptive_min_sep_max_sec)),
                cadence_tol_ratio=float(args.adaptive_cadence_tol_ratio),
            )
            pd.DataFrame({"t_sec": local_t.astype(float), "local_cadence_hz": local_hz.astype(float)}).to_csv(
                out_ds / "local_cadence.csv",
                index=False,
            )
            refinement_meta.update(
                {
                    "local_cadence_hz_median": float(np.median(local_hz)) if local_hz.size else float("nan"),
                    "local_cadence_hz_iqr": float(np.quantile(local_hz, 0.75) - np.quantile(local_hz, 0.25)) if local_hz.size else float("nan"),
                }
            )
        else:
            smooth_sec = float(args.smooth_sec)
            if smooth_sec > 0:
                k = int(round(smooth_sec * float(fs)))
                p_used = _smooth_moving_average(p_used, k=max(1, k))
            if np.isfinite(float(args.threshold)):
                ev_idxs = _events_from_probs_thresholded(
                    t_use,
                    p_used,
                    fs=fs,
                    min_sep_sec=float(args.min_sep_sec),
                    thr=float(args.threshold),
                )
            else:
                ev_idxs = _events_from_probs(t_use, p_used, fs=fs, min_sep_sec=float(args.min_sep_sec))
        tmpl = _template_mean(t_use, sig_use.astype(float), ev_idxs, fs=fs, window_sec=float(args.template_window_sec))
        if tmpl.size:
            templates_by_speed.setdefault(speed, []).append(tmpl)

        pd.DataFrame({"t_sec": t_use.astype(float), "p_event": p.astype(float), "p_refined": p_used.astype(float)}).to_csv(
            out_ds / "prob.csv",
            index=False,
        )
        pd.DataFrame({"event_index": ev_idxs.astype(int), "event_time_sec": t_use[ev_idxs].astype(float)}).to_csv(
            out_ds / "events.csv", index=False
        )
        (out_ds / "refinement_meta.json").write_text(json.dumps(refinement_meta, indent=2), encoding="utf-8")

        ipi = np.diff(t_use[ev_idxs].astype(float)) if len(ev_idxs) >= 2 else np.array([], dtype=float)
        per_ds_rows.append(
            {
                "dataset": dataset,
                "speed": speed,
                "n_samples": int(len(t_use)),
                "event_count": int(len(ev_idxs)),
                "ipi_mean": float(np.mean(ipi)) if ipi.size else float("nan"),
                "ipi_cv": float(np.std(ipi) / np.mean(ipi)) if ipi.size and float(np.mean(ipi)) > 0 else float("nan"),
                **qa_row,
                **refinement_meta,
            }
        )

    df = pd.DataFrame(per_ds_rows).sort_values(["speed", "dataset"]).reset_index(drop=True)
    df.to_csv(out_root / "refined_events_summary.csv", index=False)
    pd.DataFrame(qa_rows).sort_values(["speed", "dataset"]).reset_index(drop=True).to_csv(out_root / "qa_summary.csv", index=False)

    # speed templates
    speed_templates: Dict[str, np.ndarray] = {}
    for speed, tmpls in templates_by_speed.items():
        if tmpls:
            speed_templates[speed] = np.mean(np.vstack(tmpls), axis=0)

    corr_rows: List[Dict[str, Any]] = []
    speeds = ["slow", "normal", "fast"]
    for i in range(len(speeds)):
        for j in range(i + 1, len(speeds)):
            a = speed_templates.get(speeds[i], np.array([], dtype=float))
            b2 = speed_templates.get(speeds[j], np.array([], dtype=float))
            corr_rows.append({"a": speeds[i], "b": speeds[j], "corr": _corr(a, b2)})
    pd.DataFrame(corr_rows).to_csv(out_root / "template_corr_by_speed.csv", index=False)

    md = [
        "# Phase3 Refined Events (LogReg student)",
        "",
        f"- model_dir: `{model_dir}`",
        f"- signal: `{args.signal}`",
        f"- half_window_sec: {float(args.half_window_sec):.2f}",
        f"- min_sep_sec: {float(args.min_sep_sec):.2f}",
        f"- smooth_sec: {float(args.smooth_sec):.2f}",
        f"- threshold: {str(args.threshold)}",
        f"- template_window_sec: {float(args.template_window_sec):.2f}",
        f"- refinement_mode: `{args.refinement_mode}`",
        "",
        "## Artifacts",
        f"- `{out_root / 'refined_events_summary.csv'}`",
        f"- `{out_root / 'qa_summary.csv'}`",
        f"- `{out_root / 'template_corr_by_speed.csv'}`",
        f"- per-dataset outputs: `{out_root / 'per_dataset'}`",
        "",
        "## Notes",
        "- `template_corr_by_speed.csv` reports cross-speed template correlation using the student-predicted event peaks.",
        "- `qa_summary.csv` reports Layer 0 QA retention and whether a recording was resampled before refinement.",
        "- `adaptive` refinement uses local cadence estimation to set smoothing and pruning behavior per segment.",
    ]
    (out_root / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
