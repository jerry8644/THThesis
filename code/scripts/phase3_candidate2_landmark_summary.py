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
from src.phase3_event_proxies import (  # noqa: E402
    _interp_crossing_time,
    bandpass,
    demean_and_scale,
    proxy_emd_zero_cross_events,
    select_candidate2_imf,
)


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


@dataclass(frozen=True)
class EventSummary:
    dataset: str
    speed: str
    event_count: int
    matched_upzc_count: int
    phase_count: int


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Summarize where emd_zero_crossing_magnitude events lie relative to selected-IMF landmarks."
    )
    p.add_argument(
        "--output-dir",
        default="",
        help="Default: results/phase3/candidate2_landmark_summary_<tag>",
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


def _nearest_offsets_ms(event_times: np.ndarray, landmark_times: np.ndarray) -> np.ndarray:
    if len(event_times) == 0 or len(landmark_times) == 0:
        return np.array([], dtype=float)
    offsets: List[float] = []
    for te in event_times:
        j = int(np.searchsorted(landmark_times, te, side="left"))
        candidates: List[int] = []
        if j < len(landmark_times):
            candidates.append(j)
        if j > 0:
            candidates.append(j - 1)
        if not candidates:
            continue
        jj = min(candidates, key=lambda idx: abs(float(te - landmark_times[idx])))
        offsets.append(float((te - landmark_times[jj]) * 1000.0))
    return np.asarray(offsets, dtype=float)


def _local_period_sec(landmark_times: np.ndarray, j: int) -> float:
    prev_dt = float("nan")
    next_dt = float("nan")
    if j > 0:
        prev_dt = float(landmark_times[j] - landmark_times[j - 1])
    if j + 1 < len(landmark_times):
        next_dt = float(landmark_times[j + 1] - landmark_times[j])
    vals = [v for v in (prev_dt, next_dt) if np.isfinite(v) and v > 0]
    if not vals:
        return float("nan")
    return float(np.mean(vals))


def _nearest_phase_offsets(event_times: np.ndarray, landmark_times: np.ndarray) -> np.ndarray:
    if len(event_times) == 0 or len(landmark_times) < 2:
        return np.array([], dtype=float)
    phases: List[float] = []
    for te in event_times:
        j = int(np.searchsorted(landmark_times, te, side="left"))
        candidates: List[int] = []
        if j < len(landmark_times):
            candidates.append(j)
        if j > 0:
            candidates.append(j - 1)
        if not candidates:
            continue
        jj = min(candidates, key=lambda idx: abs(float(te - landmark_times[idx])))
        period = _local_period_sec(landmark_times, jj)
        if not np.isfinite(period) or period <= 0:
            continue
        phases.append(float((te - landmark_times[jj]) / period))
    return np.asarray(phases, dtype=float)


def _stable_stats(x: np.ndarray) -> Dict[str, float]:
    if len(x) == 0:
        return {"median": float("nan"), "iqr": float("nan")}
    q25, q75 = np.percentile(x, [25, 75])
    return {"median": float(np.median(x)), "iqr": float(q75 - q25)}


def _format_ms(x: float) -> str:
    if not np.isfinite(x):
        return "nan"
    return f"{x:.1f} ms"


def _format_cycle(x: float) -> str:
    if not np.isfinite(x):
        return "nan"
    return f"{x:.3f} cycle"


def _upward_zero_crossing_times(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    zc = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    times = [_interp_crossing_time(t, s, int(i), int(i + 1), y0=0.0) for i in zc]
    return np.asarray(times, dtype=float)


def _downward_zero_crossing_times(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    zc = np.where((s[:-1] > 0) & (s[1:] <= 0))[0]
    times = [_interp_crossing_time(t, s, int(i), int(i + 1), y0=0.0) for i in zc]
    return np.asarray(times, dtype=float)


def main() -> None:
    args = _parse_args()
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / f"candidate2_landmark_summary_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_keys = _stable_dataset_keys()
    csv_paths = dataset_keys_to_csv_paths(REPO_ROOT, dataset_keys)

    upzc_offsets_all: List[float] = []
    upzc_phase_all: List[float] = []
    pospeak_offsets_all: List[float] = []
    negpeak_offsets_all: List[float] = []
    summaries: List[EventSummary] = []
    event_rows: List[Dict[str, Any]] = []
    speed_counts: Dict[str, int] = {"slow": 0, "normal": 0, "fast": 0}
    selection_rows: List[Dict[str, Any]] = []
    candidate_rows: List[Dict[str, Any]] = []

    for dataset, csv_path in zip(dataset_keys, csv_paths):
        speed = _speed_from_dataset(dataset)
        t, sig = _load_signal(csv_path, "magnitude")
        fs = _sampling_rate(t)
        selection = select_candidate2_imf(t, sig, fs, bandpass_hz=(0.6, 3.0), max_imfs=6, sifts=8)
        s = selection.selected_imf

        upzc_times = _upward_zero_crossing_times(t, s)
        downzc_times = _downward_zero_crossing_times(t, s)
        pospeak_idxs, _ = find_peaks(s, distance=max(1, int(round(0.20 * fs))))
        negpeak_idxs, _ = find_peaks(-s, distance=max(1, int(round(0.20 * fs))))
        pospeak_times = t[pospeak_idxs].astype(float) if len(pospeak_idxs) else np.array([], dtype=float)
        negpeak_times = t[negpeak_idxs].astype(float) if len(negpeak_idxs) else np.array([], dtype=float)

        event_idxs = proxy_emd_zero_cross_events(
            t,
            sig,
            fs,
            bandpass_hz=(0.6, 3.0),
            max_imfs=6,
            sifts=8,
            min_sep_sec=0.20,
            imf_select="v2",
        )
        event_times = t[event_idxs].astype(float) if len(event_idxs) else np.array([], dtype=float)

        upzc_offsets = _nearest_offsets_ms(event_times, upzc_times)
        upzc_phases = _nearest_phase_offsets(event_times, upzc_times)
        pospeak_offsets = _nearest_offsets_ms(event_times, pospeak_times)
        negpeak_offsets = _nearest_offsets_ms(event_times, negpeak_times)

        upzc_offsets_all.extend(upzc_offsets.tolist())
        upzc_phase_all.extend(upzc_phases.tolist())
        pospeak_offsets_all.extend(pospeak_offsets.tolist())
        negpeak_offsets_all.extend(negpeak_offsets.tolist())
        speed_counts[speed] = speed_counts.get(speed, 0) + int(len(event_idxs))
        summaries.append(
            EventSummary(
                dataset=dataset,
                speed=speed,
                event_count=int(len(event_idxs)),
                matched_upzc_count=int(len(upzc_offsets)),
                phase_count=int(len(upzc_phases)),
            )
        )
        event_rows.append(
            {
                "dataset": dataset,
                "speed": speed,
                "event_count": int(len(event_idxs)),
                "matched_upzc_count": int(len(upzc_offsets)),
                "phase_count": int(len(upzc_phases)),
            }
        )
        selection_rows.append(
            {
                "dataset": dataset,
                "speed": speed,
                "f_target_hz": float(selection.f_target_hz),
                "f_step_hz": float(selection.f_step_hz),
                "imf_freqs_hz": ",".join(
                    "nan" if not np.isfinite(v) else f"{float(v):.6f}" for v in selection.imf_freqs_hz
                ),
                "candidate_indices": ",".join(str(int(v)) for v in selection.candidate_indices),
                "selected_index": int(selection.selected_index),
                "selected_freq_hz": float(selection.selected_freq_hz),
                "selected_variation": float(selection.selected_variation),
                "selection_mode": selection.selection_mode,
            }
        )
        for score in selection.candidate_scores:
            candidate_rows.append(
                {
                    "dataset": dataset,
                    "speed": speed,
                    "hypothesis_name": score.hypothesis_name,
                    "hypothesis_freq_hz": float(score.hypothesis_freq_hz),
                    "imf_index": int(score.imf_index),
                    "imf_freq_hz": float(score.imf_freq_hz),
                    "event_count": int(score.event_count),
                    "cadence_hz": float(score.cadence_hz),
                    "median_ipi_sec": float(score.median_ipi_sec),
                    "variation": float(score.variation),
                    "cadence_ok": bool(score.cadence_ok),
                    "score_rank_1_cadence_ok": float(score.score[0]),
                    "score_rank_2_cadence_err_hz": float(score.score[1]),
                    "score_rank_3_freq_err_hz": float(score.score[2]),
                    "score_rank_4_variation": float(score.score[3]),
                    "chosen": bool(score.chosen),
                }
            )

    upzc_offset_arr = np.asarray(upzc_offsets_all, dtype=float)
    upzc_phase_arr = np.asarray(upzc_phase_all, dtype=float)
    pospeak_offset_arr = np.asarray(pospeak_offsets_all, dtype=float)
    negpeak_offset_arr = np.asarray(negpeak_offsets_all, dtype=float)

    upzc_offset_stats = _stable_stats(upzc_offset_arr)
    upzc_phase_stats = _stable_stats(upzc_phase_arr)
    pospeak_offset_stats = _stable_stats(pospeak_offset_arr)
    negpeak_offset_stats = _stable_stats(negpeak_offset_arr)
    wrapped_phase_landmark = float(upzc_phase_stats["median"])
    if np.isfinite(wrapped_phase_landmark) and wrapped_phase_landmark < 0:
        wrapped_phase_landmark = 1.0 + wrapped_phase_landmark

    pd.DataFrame(event_rows).to_csv(out_dir / "dataset_event_counts.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(out_dir / "selection_diagnostics.csv", index=False)
    pd.DataFrame(candidate_rows).to_csv(out_dir / "selection_candidates.csv", index=False)

    md = [
        "# Candidate 2 Landmark Summary",
        "",
        "## Scope",
        "- Candidate: `emd_zero_crossing_magnitude`",
        "- Events analyzed: raw candidate-rule outputs (`proxy_emd_zero_cross_events`), not refined events",
        "- Data: stable walking only (`slow` / `normal` / `fast`), excluding `switch_*`, `static_*`, and `bag_loose_*`",
        "- Reference waveform: selected IMF extracted with Candidate 2 v2 IMF-selection rule (`0.6-3.0 Hz`, `max_imfs<=6`, `sifts=8`, `f_target` from 4 s window, candidate window ±25%)",
        "",
        "## Objective definition",
        (
            "`emd_zero_crossing_magnitude` corresponds to the upward zero crossing of the v2-selected IMF, "
            "then snapped to the nearest sample index."
        ),
        "",
        "## Overall summary",
        "",
        "| measure | value |",
        "| --- | --- |",
        f"| datasets used | {len(dataset_keys)} |",
        f"| total events | {int(sum(s.event_count for s in summaries))} |",
        f"| offset to nearest selected-IMF upward zero crossing (median) | {_format_ms(upzc_offset_stats['median'])} |",
        f"| offset to nearest selected-IMF upward zero crossing (IQR) | {_format_ms(upzc_offset_stats['iqr'])} |",
        f"| upward-zero-crossing-relative phase offset (median) | {_format_cycle(upzc_phase_stats['median'])} |",
        f"| upward-zero-crossing-relative phase offset (IQR) | {_format_cycle(upzc_phase_stats['iqr'])} |",
        f"| equivalent wrapped phase landmark | {_format_cycle(wrapped_phase_landmark)} |",
        f"| offset to nearest selected-IMF positive peak (median) | {_format_ms(pospeak_offset_stats['median'])} |",
        f"| offset to nearest selected-IMF positive peak (IQR) | {_format_ms(pospeak_offset_stats['iqr'])} |",
        f"| offset to nearest selected-IMF negative peak (median) | {_format_ms(negpeak_offset_stats['median'])} |",
        f"| offset to nearest selected-IMF negative peak (IQR) | {_format_ms(negpeak_offset_stats['iqr'])} |",
        "",
        "## Interpretation",
        (
            "The raw Candidate 2 events are best described as the selected-IMF upward zero crossing. "
            "The small nonzero offset reflects the final sample-index snapping step, not a different waveform landmark."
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
        "## Diagnostics",
        "- Dataset-level selection diagnostics: `selection_diagnostics.csv`",
        "- Per-hypothesis candidate scoring: `selection_candidates.csv`",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
