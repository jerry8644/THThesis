#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _default_results_dir() -> Path:
    return REPO_ROOT / "results" / "phase3"


def _extract_markdown_metric(text: str, name: str) -> float:
    pattern = rf"\|\s*{re.escape(name)}\s*\|\s*([^\|]+)\|"
    m = re.search(pattern, text)
    if not m:
        raise ValueError(f"Could not find markdown metric: {name}")
    raw = m.group(1).strip()
    raw = raw.replace("ms", "").replace("cycle", "").strip()
    return float(raw)


@dataclass(frozen=True)
class LandmarkSummary:
    peak_offset_ms: float
    peak_offset_iqr_ms: float
    peak_phase_median: float
    peak_phase_iqr: float
    wrapped_phase_landmark: float


def _load_landmark_summary(path: Path) -> LandmarkSummary:
    text = path.read_text(encoding="utf-8")
    return LandmarkSummary(
        peak_offset_ms=_extract_markdown_metric(text, "offset to nearest positive peak (median)"),
        peak_offset_iqr_ms=_extract_markdown_metric(text, "offset to nearest positive peak (IQR)"),
        peak_phase_median=_extract_markdown_metric(text, "peak-relative phase offset (median)"),
        peak_phase_iqr=_extract_markdown_metric(text, "peak-relative phase offset (IQR)"),
        wrapped_phase_landmark=_extract_markdown_metric(text, "equivalent wrapped phase landmark"),
    )


def _load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _subject_distribution_label(subject_means: pd.Series) -> str:
    rng = float(subject_means.max() - subject_means.min())
    iqr = float(subject_means.quantile(0.75) - subject_means.quantile(0.25))
    if rng <= 0.20 and iqr <= 0.10:
        return "concentrated"
    if rng <= 0.40 and iqr <= 0.20:
        return "moderately concentrated"
    return "distributed / grouped"


def _claim_class(
    landmark: LandmarkSummary,
    gold: Dict,
    new_event: Dict,
) -> Tuple[str, str]:
    closer_to_to = (
        float(gold["to_f1_mean"]) > float(gold["hs_f1_mean"])
        and float(gold["to_median_ae_sec_mean"]) < float(gold["hs_median_ae_sec_mean"])
    )
    waveform_stable = abs(float(landmark.peak_offset_iqr_ms)) <= 15.0 and float(landmark.peak_phase_iqr) <= 0.05
    in_to_hs = str(new_event["dominant_interval"]) == "TO->HS" and float(new_event["dominant_interval_share"]) >= 0.60
    speed_drift = float(new_event["speed_mean_range"]) > 0.15
    cycle_stable = float(new_event["dominant_phase_iqr"]) <= 0.20 and float(new_event["subject_std_median"]) <= 0.12

    if waveform_stable and closer_to_to and in_to_hs and not speed_drift and cycle_stable:
        return (
            "TO-adjacent trunk timing landmark",
            "The point is waveform-stable, consistently closer to TO than HS, and sufficiently stable across cycle position, subjects, and speed bins.",
        )
    if waveform_stable and closer_to_to and in_to_hs and speed_drift:
        return (
            "speed-dependent TO-adjacent trunk timing landmark",
            "The point is waveform-stable and TO-adjacent, but its cycle-relative location drifts systematically across speed bins.",
        )
    if waveform_stable:
        return (
            "trunk timing landmark",
            "The point is waveform-stable, but current public evidence is not strong enough to assign a more specific TO-adjacent trunk timing class.",
        )
    return (
        "inconclusive",
        "Current evidence is insufficient to define a stable trunk timing landmark class.",
    )


def build_report(
    landmark_dir: Path,
    gold_dir: Path,
    new_event_dir: Path,
    out_dir: Path,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    landmark = _load_landmark_summary(landmark_dir / "summary.md")
    gold = _load_json(gold_dir / "aggregate_results.json")
    new_event = _load_json(new_event_dir / "aggregate_results.json")
    subject_df = pd.read_csv(new_event_dir / "per_subject_phase_summary.csv")
    speed_df = pd.read_csv(new_event_dir / "per_speedbin_phase_summary.csv")
    sensitivity_df = pd.read_csv(new_event_dir / "phase_sensitivity.csv")

    subject_mean_range = float(subject_df["mean"].max() - subject_df["mean"].min())
    subject_mean_iqr = float(subject_df["mean"].quantile(0.75) - subject_df["mean"].quantile(0.25))
    subject_distribution = _subject_distribution_label(subject_df["mean"])
    speed_rows = [
        f"- {row.speed_bin}: mean `{row.mean:.3f}`, std `{row.std:.3f}`, median `{row.median:.3f}`"
        for row in speed_df.itertuples(index=False)
    ]
    sensitivity_rows = [
        f"- tol={row.tol_sec:.2f}: interval=`{row.dominant_interval}`, phase median=`{row.dominant_phase_median:.3f}`, "
        f"IQR=`{row.dominant_phase_iqr:.3f}`, speed mean range=`{row.speed_mean_range:.3f}`"
        for row in sensitivity_df.itertuples(index=False)
    ]

    claim_class, rationale = _claim_class(landmark, gold, new_event)

    aggregate = {
        "class": claim_class,
        "class_rationale": rationale,
        "waveform_local": {
            "peak_offset_ms": landmark.peak_offset_ms,
            "peak_offset_iqr_ms": landmark.peak_offset_iqr_ms,
            "peak_phase_median": landmark.peak_phase_median,
            "peak_phase_iqr": landmark.peak_phase_iqr,
            "wrapped_phase_landmark": landmark.wrapped_phase_landmark,
        },
        "event_relative": {
            "to_f1_mean": float(gold["to_f1_mean"]),
            "hs_f1_mean": float(gold["hs_f1_mean"]),
            "to_median_ae_ms": 1000.0 * float(gold["to_median_ae_sec_mean"]),
            "hs_median_ae_ms": 1000.0 * float(gold["hs_median_ae_sec_mean"]),
            "to_signed_offset_ms": 1000.0 * float(gold["to_median_signed_sec_mean"]),
            "hs_signed_offset_ms": 1000.0 * float(gold["hs_median_signed_sec_mean"]),
        },
        "cycle_relative": {
            "dominant_interval": new_event["dominant_interval"],
            "dominant_interval_share": float(new_event["dominant_interval_share"]),
            "dominant_phase_median": float(new_event["dominant_phase_median"]),
            "dominant_phase_iqr": float(new_event["dominant_phase_iqr"]),
            "subject_std_median": float(new_event["subject_std_median"]),
            "speed_mean_range": float(new_event["speed_mean_range"]),
            "subject_mean_range": subject_mean_range,
            "subject_mean_iqr": subject_mean_iqr,
            "subject_distribution": subject_distribution,
        },
    }
    (out_dir / "aggregate_results.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")

    summary = f"""# Candidate 1 Trunk Landmark Characterization

- candidate: `derivative_phase_magnitude` (raw)
- data scope: `healthy lower-back public data only`
- waveform summary source: `{landmark_dir}`
- gold timing source: `{gold_dir}`
- cycle-position source: `{new_event_dir}`

## Final trunk timing class

- `{claim_class}`
- rationale: {rationale}

## What this point is

- A waveform-local landmark near the positive peak of the bandpassed magnitude waveform.
- peak offset: `{landmark.peak_offset_ms:.1f} ms`
- peak offset IQR: `{landmark.peak_offset_iqr_ms:.1f} ms`
- wrapped landmark phase: `{landmark.wrapped_phase_landmark:.3f}`
- Relative to gold events, it is closer to `TO` than `HS`:
  - TO F1 `{gold["to_f1_mean"]:.3f}` vs HS `{gold["hs_f1_mean"]:.3f}`
  - TO median AE `{1000.0 * float(gold["to_median_ae_sec_mean"]):.1f} ms` vs HS `{1000.0 * float(gold["hs_median_ae_sec_mean"]):.1f} ms`
  - TO signed offset `{1000.0 * float(gold["to_median_signed_sec_mean"]):.1f} ms`
  - HS signed offset `{1000.0 * float(gold["hs_median_signed_sec_mean"]):.1f} ms`
- In cycle-relative analysis, it lies predominantly in `TO->HS`:
  - dominant interval share `{new_event["dominant_interval_share"]:.3f}`
  - dominant phase median `{new_event["dominant_phase_median"]:.3f}`

## What this point is not

- It is **not** supported as canonical `HS`.
- It is **not** supported as canonical `TO`.
- It is **not** supported as a speed-invariant distinct new gait event timing on current evidence.
- Reason:
  - dominant phase IQR `{new_event["dominant_phase_iqr"]:.3f}` is too wide for a sharply fixed cycle event
  - subject std median `{new_event["subject_std_median"]:.3f}` shows cross-subject dispersion
  - speed mean range `{new_event["speed_mean_range"]:.3f}` shows systematic drift across speed bins

## What remains unknown

- Whether this point can be tied to a specific trunk dynamic mechanism
  - propulsion-response timing
  - weight-transfer-related trunk response
  - COM / pelvis oscillation phase landmark
- Whether the same trunk timing class remains stable in real smartphone data, beyond public healthy lower-back data
- Whether subject-specific subgrouping explains part of the broad phase spread

## Stability decomposition

### Waveform-local stability

- Stable.
- peak-relative phase IQR `{landmark.peak_phase_iqr:.3f}`
- This means the point is tightly locked to a local waveform landmark.

### Cycle-relative stability

- Not stable enough for a distinct new event claim.
- dominant interval: `{new_event["dominant_interval"]}`
- dominant phase IQR: `{new_event["dominant_phase_iqr"]:.3f}`
- subject mean range: `{subject_mean_range:.3f}`
- subject mean IQR: `{subject_mean_iqr:.3f}`
- subject pattern: `{subject_distribution}`

### Speed-bin drift

{chr(10).join(speed_rows)}

## Tolerance sensitivity

{chr(10).join(sensitivity_rows)}

## Interpretation

Candidate 1 is best described as a trunk-side timing landmark that is tightly locked to the bandpassed magnitude waveform and systematically aligned closer to `TO` than `HS`. However, because its cycle-relative location still drifts across speed bins and varies across subjects, the current evidence supports a `{claim_class}` claim rather than a distinct new gait event claim.
"""
    (out_dir / "summary.md").write_text(summary, encoding="utf-8")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--landmark-dir",
        type=Path,
        default=_default_results_dir() / "candidate1_landmark_summary_20260313_121250",
    )
    parser.add_argument(
        "--gold-dir",
        type=Path,
        default=_default_results_dir() / "phase3_candidate1_gold_timing_eval_20260331_232924",
    )
    parser.add_argument(
        "--new-event-dir",
        type=Path,
        default=_default_results_dir() / "phase3_candidate1_new_event_validation_20260401_001108",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_default_results_dir() / f"phase3_candidate1_trunk_landmark_report_{_now_tag()}",
    )
    args = parser.parse_args()
    out_dir = build_report(args.landmark_dir, args.gold_dir, args.new_event_dir, args.out_dir)
    print(out_dir)


if __name__ == "__main__":
    main()
