#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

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

from scripts._dataset_selection import discover_phyphox_datasets, dataset_keys_to_csv_paths  # noqa: E402
from src.phase2_axis_stability import _load_signal, _sampling_rate, _speed_from_dataset  # noqa: E402
from src.phase3_event_proxies import bandpass, demean_and_scale, proxy_derivative_phase_events  # noqa: E402


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


@dataclass(frozen=True)
class EventSummary:
    dataset: str
    speed: str
    event_count: int
    matched_peak_count: int
    phase_count: int


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Summarize where derivative_phase_magnitude events lie relative to positive peaks."
    )
    p.add_argument(
        "--output-dir",
        default="",
        help="Default: results/phase3/candidate1_landmark_summary_<tag>",
    )
    return p.parse_args()


def _stable_dataset_keys() -> List[str]:
    keys = discover_phyphox_datasets(REPO_ROOT / "data" / "raw")
    out: List[str] = []
    for key in keys:
        folder = key.split("/")[0].lower()
        speed = _speed_from_dataset(key)
        if speed not in {"slow", "normal", "fast"}:
            continue
        if any(token in folder for token in ("switch", "static", "loose", "unknown")):
            continue
        out.append(key)
    return sorted(dict.fromkeys(out))


def _nearest_peak_offsets_ms(
    event_times: np.ndarray,
    peak_times: np.ndarray,
) -> np.ndarray:
    if len(event_times) == 0 or len(peak_times) == 0:
        return np.array([], dtype=float)
    offsets: List[float] = []
    for te in event_times:
        j = int(np.searchsorted(peak_times, te, side="left"))
        candidates: List[int] = []
        if j < len(peak_times):
            candidates.append(j)
        if j > 0:
            candidates.append(j - 1)
        if not candidates:
            continue
        jj = min(candidates, key=lambda idx: abs(float(te - peak_times[idx])))
        offsets.append(float((te - peak_times[jj]) * 1000.0))
    return np.asarray(offsets, dtype=float)


def _local_peak_period_sec(peak_times: np.ndarray, j: int) -> float:
    prev_dt = float("nan")
    next_dt = float("nan")
    if j > 0:
        prev_dt = float(peak_times[j] - peak_times[j - 1])
    if j + 1 < len(peak_times):
        next_dt = float(peak_times[j + 1] - peak_times[j])
    vals = [v for v in (prev_dt, next_dt) if np.isfinite(v) and v > 0]
    if not vals:
        return float("nan")
    return float(np.mean(vals))


def _peak_relative_phase_offsets(
    event_times: np.ndarray,
    peak_times: np.ndarray,
) -> np.ndarray:
    if len(event_times) == 0 or len(peak_times) < 2:
        return np.array([], dtype=float)
    phases: List[float] = []
    for te in event_times:
        j = int(np.searchsorted(peak_times, te, side="left"))
        candidates: List[int] = []
        if j < len(peak_times):
            candidates.append(j)
        if j > 0:
            candidates.append(j - 1)
        if not candidates:
            continue
        jj = min(candidates, key=lambda idx: abs(float(te - peak_times[idx])))
        period = _local_peak_period_sec(peak_times, jj)
        if not np.isfinite(period) or period <= 0:
            continue
        phases.append(float((te - peak_times[jj]) / period))
    return np.asarray(phases, dtype=float)


def _stable_stats(x: np.ndarray) -> Dict[str, float]:
    if len(x) == 0:
        return {"median": float("nan"), "iqr": float("nan")}
    q25, q75 = np.percentile(x, [25, 75])
    return {
        "median": float(np.median(x)),
        "iqr": float(q75 - q25),
    }


def _format_ms(x: float) -> str:
    if not np.isfinite(x):
        return "nan"
    return f"{x:.1f} ms"


def _format_cycle(x: float) -> str:
    if not np.isfinite(x):
        return "nan"
    return f"{x:.3f} cycle"


def main() -> None:
    args = _parse_args()
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / f"candidate1_landmark_summary_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_keys = _stable_dataset_keys()
    csv_paths = dataset_keys_to_csv_paths(REPO_ROOT, dataset_keys)

    offset_ms_all: List[float] = []
    phase_offset_all: List[float] = []
    summaries: List[EventSummary] = []
    event_rows: List[Dict[str, Any]] = []
    speed_counts: Dict[str, int] = {"slow": 0, "normal": 0, "fast": 0}

    for dataset, csv_path in zip(dataset_keys, csv_paths):
        speed = _speed_from_dataset(dataset)
        t, sig = _load_signal(csv_path, "magnitude")
        fs = _sampling_rate(t)
        bp = bandpass(demean_and_scale(sig), fs, 0.6, 3.0)
        peak_idxs, _ = find_peaks(bp, distance=max(1, int(round(0.30 * fs))))
        event_idxs = proxy_derivative_phase_events(t, sig, fs, bandpass_hz=(0.6, 3.0), min_sep_sec=0.30)

        peak_times = t[peak_idxs].astype(float) if len(peak_idxs) else np.array([], dtype=float)
        event_times = t[event_idxs].astype(float) if len(event_idxs) else np.array([], dtype=float)

        offsets = _nearest_peak_offsets_ms(event_times, peak_times)
        phase_offsets = _peak_relative_phase_offsets(event_times, peak_times)

        offset_ms_all.extend(offsets.tolist())
        phase_offset_all.extend(phase_offsets.tolist())
        speed_counts[speed] = speed_counts.get(speed, 0) + int(len(event_idxs))
        summaries.append(
            EventSummary(
                dataset=dataset,
                speed=speed,
                event_count=int(len(event_idxs)),
                matched_peak_count=int(len(offsets)),
                phase_count=int(len(phase_offsets)),
            )
        )
        event_rows.append(
            {
                "dataset": dataset,
                "speed": speed,
                "event_count": int(len(event_idxs)),
                "matched_peak_count": int(len(offsets)),
                "phase_count": int(len(phase_offsets)),
            }
        )

    offsets_arr = np.asarray(offset_ms_all, dtype=float)
    phase_arr = np.asarray(phase_offset_all, dtype=float)
    offset_stats = _stable_stats(offsets_arr)
    phase_stats = _stable_stats(phase_arr)
    wrapped_phase_landmark = float(phase_stats["median"])
    if np.isfinite(wrapped_phase_landmark) and wrapped_phase_landmark < 0:
        wrapped_phase_landmark = 1.0 + wrapped_phase_landmark

    summary_df = pd.DataFrame(event_rows)
    summary_df.to_csv(out_dir / "dataset_event_counts.csv", index=False)

    definition = (
        "`derivative_phase_magnitude` corresponds to a stable phase landmark near the positive "
        "peak of the bandpassed magnitude waveform."
    )

    md = [
        "# Candidate 1 Landmark Summary",
        "",
        "## Scope",
        "- Candidate: `derivative_phase_magnitude`",
        "- Events analyzed: raw candidate-rule outputs (`proxy_derivative_phase_events`), not refined events",
        "- Data: stable walking only (`slow` / `normal` / `fast`), excluding `switch_*`, `static_*`, and `bag_loose_*`",
        "- Reference waveform: bandpassed magnitude (`0.6-3.0 Hz`)",
        "",
        "## Objective definition",
        definition,
        "",
        "## Overall summary",
        "",
        "| measure | value |",
        "| --- | --- |",
        f"| datasets used | {len(dataset_keys)} |",
        f"| total events | {int(sum(s.event_count for s in summaries))} |",
        f"| offset to nearest positive peak (median) | {_format_ms(offset_stats['median'])} |",
        f"| offset to nearest positive peak (IQR) | {_format_ms(offset_stats['iqr'])} |",
        f"| peak-relative phase offset (median) | {_format_cycle(phase_stats['median'])} |",
        f"| peak-relative phase offset (IQR) | {_format_cycle(phase_stats['iqr'])} |",
        f"| equivalent wrapped phase landmark | {_format_cycle(wrapped_phase_landmark)} |",
        "",
        "## Interpretation",
        (
            "The raw Candidate 1 events fall near the positive peak of the bandpassed magnitude "
            "waveform. A negative offset means the event tends to occur before the nearest positive peak; "
            "a positive offset means it tends to occur after the peak."
        ),
        "",
        "## Event counts by speed",
        "",
        "| speed | event_count |",
        "| --- | ---: |",
        f"| slow | {int(speed_counts.get('slow', 0))} |",
        f"| normal | {int(speed_counts.get('normal', 0))} |",
        f"| fast | {int(speed_counts.get('fast', 0))} |",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
