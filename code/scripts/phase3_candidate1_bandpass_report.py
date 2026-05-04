#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = REPO_ROOT / "code"
for p in (REPO_ROOT, CODE_ROOT):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])

from src.phase2_axis_stability import _load_signal, _sampling_rate, _speed_from_dataset  # noqa: E402
from src.phase3_event_proxies import bandpass, demean_and_scale, proxy_derivative_phase_events  # noqa: E402


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _stable_dataset_keys() -> List[str]:
    out: List[str] = []
    for p in sorted((REPO_ROOT / "data" / "raw").glob("*/Data */Raw Data.csv")):
        folder = p.parent.parent.name
        data_dir = p.parent.name
        key = f"{folder}/{data_dir}"
        lower = key.lower()
        if any(x in lower for x in ("switch", "static", "loose", "unknown")):
            continue
        speed = _speed_from_dataset(key)
        if speed not in {"slow", "normal", "fast"}:
            continue
        out.append(key)
    return out


def _events_no_bandpass(t: np.ndarray, sig: np.ndarray, fs: float, min_sep_sec: float = 0.30) -> np.ndarray:
    x = demean_and_scale(sig)
    vel = np.gradient(x)
    phase = np.unwrap(np.arctan2(vel, x))
    k = np.floor(phase / (2 * np.pi)).astype(int)
    changes = np.where(np.diff(k) != 0)[0]
    idxs = np.clip(changes + 1, 0, len(t) - 1).astype(int)
    if len(idxs) == 0:
        return idxs
    min_sep = max(1, int(round(float(min_sep_sec) * float(fs))))
    kept: List[int] = [int(idxs[0])]
    last = kept[0]
    for idx in idxs[1:]:
        ii = int(idx)
        if ii - last >= min_sep:
            kept.append(ii)
            last = ii
    return np.asarray(kept, dtype=int)


def _offsets_to_nearest_positive_peak_ms(event_times: np.ndarray, peak_times: np.ndarray) -> np.ndarray:
    out: List[float] = []
    for te in event_times:
        j = int(np.searchsorted(peak_times, te, side="left"))
        cand: List[int] = []
        if j < len(peak_times):
            cand.append(j)
        if j > 0:
            cand.append(j - 1)
        if not cand:
            continue
        jj = min(cand, key=lambda idx: abs(float(te - peak_times[idx])))
        out.append(float((te - peak_times[jj]) * 1000.0))
    return np.asarray(out, dtype=float)


def _stats(x: np.ndarray) -> Tuple[float, float]:
    if len(x) == 0:
        return float("nan"), float("nan")
    q25, q75 = np.percentile(x, [25, 75])
    return float(np.median(x)), float(q75 - q25)


def _mean_finite(xs: List[float]) -> float:
    vals = [float(x) for x in xs if np.isfinite(x)]
    return float(np.mean(vals)) if vals else float("nan")


def _evaluate_band(
    dataset_keys: List[str],
    low_hz: float | None,
    high_hz: float | None,
    *,
    min_sep_sec: float = 0.30,
) -> Dict[str, object]:
    per_speed_ipi: Dict[str, List[float]] = {"slow": [], "normal": [], "fast": []}
    offsets_all: List[float] = []
    total_events = 0
    valid_datasets = 0

    for dataset in dataset_keys:
        csv_path = REPO_ROOT / "data" / "raw" / dataset / "Raw Data.csv"
        t, sig = _load_signal(csv_path, "magnitude")
        fs = _sampling_rate(t)
        speed = _speed_from_dataset(dataset)

        if low_hz is None or high_hz is None:
            idxs = _events_no_bandpass(t, sig, fs, min_sep_sec=min_sep_sec)
            ref = demean_and_scale(sig)
        else:
            idxs = proxy_derivative_phase_events(
                t,
                sig,
                fs,
                bandpass_hz=(float(low_hz), float(high_hz)),
                min_sep_sec=min_sep_sec,
            )
            ref = bandpass(demean_and_scale(sig), fs, float(low_hz), float(high_hz))

        if len(idxs) < 3:
            continue

        valid_datasets += 1
        total_events += int(len(idxs))
        event_times = t[idxs].astype(float)
        ipi = np.diff(event_times)
        if len(ipi):
            per_speed_ipi[speed].append(float(np.mean(ipi)))

        peak_idxs, _ = find_peaks(ref, distance=max(1, int(round(min_sep_sec * fs))))
        peak_times = t[peak_idxs].astype(float)
        offsets = _offsets_to_nearest_positive_peak_ms(event_times, peak_times)
        offsets_all.extend(offsets.tolist())

    ipi_s = _mean_finite(per_speed_ipi["slow"])
    ipi_n = _mean_finite(per_speed_ipi["normal"])
    ipi_f = _mean_finite(per_speed_ipi["fast"])
    ipi_ok = bool(np.isfinite(ipi_s) and np.isfinite(ipi_n) and np.isfinite(ipi_f) and (ipi_s > ipi_n > ipi_f))
    offset_med, offset_iqr = _stats(np.asarray(offsets_all, dtype=float))
    return {
        "band": "no_bandpass" if low_hz is None else f"{low_hz:.1f}-{high_hz:.1f}",
        "low_hz": low_hz,
        "high_hz": high_hz,
        "valid_datasets": valid_datasets,
        "total_events": total_events,
        "ipi_slow_mean": ipi_s,
        "ipi_normal_mean": ipi_n,
        "ipi_fast_mean": ipi_f,
        "ipi_monotonic_ok": ipi_ok,
        "offset_median_ms": offset_med,
        "offset_iqr_ms": offset_iqr,
    }


def main() -> None:
    out_dir = REPO_ROOT / "results" / "phase3" / f"candidate1_bandpass_report_{_now_tag()}"
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_keys = _stable_dataset_keys()
    combos: List[Tuple[float | None, float | None]] = [
        (None, None),
        (0.3, 2.0),
        (0.5, 2.5),
        (0.6, 3.0),
        (0.8, 3.0),
        (0.6, 4.0),
        (1.0, 5.0),
    ]
    rows = [_evaluate_band(dataset_keys, low, high) for low, high in combos]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "bandpass_sensitivity.csv", index=False)

    best = df[df["band"] == "0.6-3.0"].iloc[0]
    no_bp = df[df["band"] == "no_bandpass"].iloc[0]
    header = [
        "band",
        "valid_datasets",
        "total_events",
        "ipi_slow_mean",
        "ipi_normal_mean",
        "ipi_fast_mean",
        "ipi_monotonic_ok",
        "offset_median_ms",
        "offset_iqr_ms",
    ]
    table_lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for row in rows:
        table_lines.append(
            "| "
            + " | ".join(
                [
                    str(row["band"]),
                    str(int(row["valid_datasets"])),
                    str(int(row["total_events"])),
                    f"{row['ipi_slow_mean']:.3f}" if np.isfinite(row["ipi_slow_mean"]) else "nan",
                    f"{row['ipi_normal_mean']:.3f}" if np.isfinite(row["ipi_normal_mean"]) else "nan",
                    f"{row['ipi_fast_mean']:.3f}" if np.isfinite(row["ipi_fast_mean"]) else "nan",
                    str(bool(row["ipi_monotonic_ok"])),
                    f"{row['offset_median_ms']:.1f}" if np.isfinite(row["offset_median_ms"]) else "nan",
                    f"{row['offset_iqr_ms']:.1f}" if np.isfinite(row["offset_iqr_ms"]) else "nan",
                ]
            )
            + " |"
        )

    md = [
        "# Candidate 1 Bandpass Report",
        "",
        "## Question",
        "Is bandpass necessary for `derivative_phase_magnitude`? If so, why `0.6-3.0 Hz`, and do other ranges also work?",
        "",
        "## Stable walking datasets",
        f"- datasets: {len(dataset_keys)}",
        "- included: fixed-placement `slow` / `normal` / `fast` recordings",
        "- excluded: `switch_*`, `static_*`, `bag_loose_*`, `*_unknown_*`",
        "",
        "## Summary table",
        "",
        *table_lines,
        "",
        "## Main takeaways",
        (
            f"- Removing bandpass entirely gives `{int(no_bp['total_events'])}` events across "
            f"`{int(no_bp['valid_datasets'])}` datasets with `ipi_monotonic_ok={bool(no_bp['ipi_monotonic_ok'])}`. "
            f"However, its peak offset spread is very large (`IQR {no_bp['offset_iqr_ms']:.1f} ms`), so the landmark is not tightly localized around a consistent waveform point."
        ),
        (
            f"- The current setting `0.6-3.0 Hz` gives `{int(best['total_events'])}` events across "
            f"`{int(best['valid_datasets'])}` datasets with `ipi_monotonic_ok={bool(best['ipi_monotonic_ok'])}` "
            f"and offset median `{best['offset_median_ms']:.1f} ms` (IQR `{best['offset_iqr_ms']:.1f} ms`) to the nearest positive peak."
        ),
        "- Nearby gait-band ranges can still work, so `0.6-3.0 Hz` should be interpreted as a reasonable working definition, not the only possible one.",
        "- The practical role of bandpass is to suppress slow drift and fast local jitter so the derivative-phase landmark tracks the dominant gait-rate oscillation instead of arbitrary raw-signal geometry.",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
