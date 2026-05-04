#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _extract_number(text: str, label: str) -> float:
    pat = re.escape(label) + r"[^\n]*?([-+]?\d+(?:\.\d+)?)"
    m = re.search(pat, text)
    if not m:
        raise ValueError(f"Could not parse label '{label}'")
    return float(m.group(1))


def _parse_landmark_summary(path: Path) -> Dict[str, float]:
    text = _read_text(path)
    return {
        "offset_peak_median_ms": _extract_number(text, "offset to nearest positive peak (median)"),
        "offset_peak_iqr_ms": _extract_number(text, "offset to nearest positive peak (IQR)"),
        "phase_peak_median_cycle": _extract_number(text, "peak-relative phase offset (median)"),
        "phase_peak_iqr_cycle": _extract_number(text, "peak-relative phase offset (IQR)"),
        "wrapped_phase_landmark": _extract_number(text, "equivalent wrapped phase landmark"),
    }


def _classify_claim(
    waveform_local_stable: bool,
    to_adjacent: bool,
    speed_mean_range: float,
    dominant_phase_iqr: float,
    subject_std_median: float,
) -> Tuple[str, str]:
    cycle_stable = (
        dominant_phase_iqr <= 0.20
        and subject_std_median <= 0.12
        and speed_mean_range <= 0.10
    )
    if waveform_local_stable and to_adjacent and cycle_stable:
        return (
            "TO-adjacent trunk timing landmark",
            "Waveform-local timing is stable, the point is consistently closer to TO than HS, and cycle-relative drift remains small.",
        )
    if waveform_local_stable and to_adjacent and speed_mean_range > 0.10:
        return (
            "speed-dependent TO-adjacent trunk timing landmark",
            "The point is stably locked to the trunk waveform and systematically closer to TO, but its cycle-relative position drifts across speed bins.",
        )
    if waveform_local_stable:
        return (
            "peak-locked trunk landmark",
            "The point is stably locked to the local trunk waveform but does not yet support a stronger TO-adjacent interpretation.",
        )
    return (
        "inconclusive",
        "The point does not yet support a stable trunk-timing interpretation under the current criteria.",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--landmark-summary",
        type=Path,
        default=REPO_ROOT / "results/phase3/candidate1_landmark_summary_20260313_121250/summary.md",
    )
    ap.add_argument(
        "--gold-aggregate",
        type=Path,
        default=REPO_ROOT / "results/phase3/phase3_candidate1_gold_timing_eval_20260331_232924/aggregate_results.json",
    )
    ap.add_argument(
        "--new-event-aggregate",
        type=Path,
        default=REPO_ROOT / "results/phase3/phase3_candidate1_new_event_validation_20260401_001108/aggregate_results.json",
    )
    ap.add_argument(
        "--subject-phase-summary",
        type=Path,
        default=REPO_ROOT / "results/phase3/phase3_candidate1_new_event_validation_20260401_001108/per_subject_phase_summary.csv",
    )
    ap.add_argument(
        "--speedbin-phase-summary",
        type=Path,
        default=REPO_ROOT / "results/phase3/phase3_candidate1_new_event_validation_20260401_001108/per_speedbin_phase_summary.csv",
    )
    ap.add_argument(
        "--out-root",
        type=Path,
        default=REPO_ROOT / "results/phase3",
    )
    args = ap.parse_args()

    out_dir = args.out_root / f"phase3_candidate1_trunk_characterization_{_now_tag()}"
    out_dir.mkdir(parents=True, exist_ok=True)

    landmark = _parse_landmark_summary(args.landmark_summary)
    gold = json.loads(args.gold_aggregate.read_text(encoding="utf-8"))
    new_event = json.loads(args.new_event_aggregate.read_text(encoding="utf-8"))
    subj = pd.read_csv(args.subject_phase_summary)
    speed = pd.read_csv(args.speedbin_phase_summary)

    waveform_local_stable = (
        abs(landmark["offset_peak_iqr_ms"]) <= 20.0
        and abs(landmark["phase_peak_iqr_cycle"]) <= 0.05
    )
    to_adjacent = (
        gold["to_f1_mean"] > gold["hs_f1_mean"]
        and gold["to_median_ae_sec_mean"] < gold["hs_median_ae_sec_mean"]
        and new_event["dominant_interval"] == "TO->HS"
        and new_event["dominant_interval_share"] >= 0.60
    )
    claim_tier, rationale = _classify_claim(
        waveform_local_stable=waveform_local_stable,
        to_adjacent=to_adjacent,
        speed_mean_range=float(new_event["speed_mean_range"]),
        dominant_phase_iqr=float(new_event["dominant_phase_iqr"]),
        subject_std_median=float(new_event["subject_std_median"]),
    )

    subject_summary = {
        "subject_mean_min": float(subj["mean"].min()),
        "subject_mean_q25": float(subj["mean"].quantile(0.25)),
        "subject_mean_median": float(subj["mean"].median()),
        "subject_mean_q75": float(subj["mean"].quantile(0.75)),
        "subject_mean_max": float(subj["mean"].max()),
        "subject_std_median": float(subj["std"].median()),
        "subject_std_q75": float(subj["std"].quantile(0.75)),
        "subject_std_max": float(subj["std"].max()),
    }

    speed_rows = speed.to_dict(orient="records")
    aggregate = {
        "waveform_local": landmark,
        "event_relative": {
            "hs_f1_mean": float(gold["hs_f1_mean"]),
            "to_f1_mean": float(gold["to_f1_mean"]),
            "hs_median_ae_ms": float(gold["hs_median_ae_sec_mean"] * 1000.0),
            "to_median_ae_ms": float(gold["to_median_ae_sec_mean"] * 1000.0),
            "hs_median_signed_ms": float(gold["hs_median_signed_sec_mean"] * 1000.0),
            "to_median_signed_ms": float(gold["to_median_signed_sec_mean"] * 1000.0),
            "within_hs_share": float(gold["hs_share_within_mean"]),
            "within_to_share": float(gold["to_share_within_mean"]),
        },
        "cycle_relative": {
            "dominant_interval": new_event["dominant_interval"],
            "dominant_interval_share": float(new_event["dominant_interval_share"]),
            "dominant_phase_median": float(new_event["dominant_phase_median"]),
            "dominant_phase_iqr": float(new_event["dominant_phase_iqr"]),
            "speed_mean_range": float(new_event["speed_mean_range"]),
        },
        "subject_summary": subject_summary,
        "speed_bins": speed_rows,
        "waveform_local_stable": waveform_local_stable,
        "to_adjacent": to_adjacent,
        "claim_tier": claim_tier,
        "claim_rationale": rationale,
    }
    (out_dir / "aggregate_results.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")

    md = f"""# Candidate 1 Trunk Characterization

- candidate: `derivative_phase_magnitude` (raw)
- data scope: `healthy lower-back public data only`
- waveform-local reference: `bandpassed magnitude (0.6-3.0 Hz)`
- gold references retained: `HS` and `TO`

## Trunk timing class

- claim tier: `{claim_tier}`
- rationale: {rationale}

## What this point is

- A stable **waveform-local** trunk landmark near the positive peak of the bandpassed magnitude waveform
- Nearest positive peak offset median: `{landmark["offset_peak_median_ms"]:.1f} ms`
- Nearest positive peak offset IQR: `{landmark["offset_peak_iqr_ms"]:.1f} ms`
- Peak-relative phase median: `{landmark["phase_peak_median_cycle"]:.3f} cycle`
- Peak-relative phase IQR: `{landmark["phase_peak_iqr_cycle"]:.3f} cycle`
- Wrapped phase landmark: `{landmark["wrapped_phase_landmark"]:.3f} cycle`

## Event-relative interpretation

- TO F1 mean: `{gold["to_f1_mean"]:.3f}` vs HS `{gold["hs_f1_mean"]:.3f}`
- TO median AE: `{gold["to_median_ae_sec_mean"]*1000.0:.1f} ms` vs HS `{gold["hs_median_ae_sec_mean"]*1000.0:.1f} ms`
- TO median signed offset: `{gold["to_median_signed_sec_mean"]*1000.0:.1f} ms`
- HS median signed offset: `{gold["hs_median_signed_sec_mean"]*1000.0:.1f} ms`
- Within-tolerance TO share: `{gold["to_share_within_mean"]:.3f}` vs HS `{gold["hs_share_within_mean"]:.3f}`

## Cycle-relative interpretation

- Dominant gait-cycle interval: `{new_event["dominant_interval"]}`
- Dominant interval share: `{new_event["dominant_interval_share"]:.3f}`
- Dominant phase median: `{new_event["dominant_phase_median"]:.3f}`
- Dominant phase IQR: `{new_event["dominant_phase_iqr"]:.3f}`

## Stability

### Waveform-local stability

- Verdict: `stable`
- Reason: the point remains tightly locked to the local positive peak (`IQR = {landmark["offset_peak_iqr_ms"]:.1f} ms`, peak-relative phase IQR `{landmark["phase_peak_iqr_cycle"]:.3f}`)

### Cycle-relative stability

- Verdict: `not stable enough for a new event-timing claim`
- Subject mean phase range: `{subject_summary["subject_mean_min"]:.3f}` to `{subject_summary["subject_mean_max"]:.3f}`
- Subject mean phase IQR-like spread (q25 to q75): `{subject_summary["subject_mean_q25"]:.3f}` to `{subject_summary["subject_mean_q75"]:.3f}`
- Subject std median: `{subject_summary["subject_std_median"]:.3f}`
- Speed-bin mean range: `{new_event["speed_mean_range"]:.3f}`

### Speed bins

| speed_bin | mean phase | std | median |
| --- | ---: | ---: | ---: |
"""
    for row in speed_rows:
        md += f"| {row['speed_bin']} | {row['mean']:.3f} | {row['std']:.3f} | {row['median']:.3f} |\n"

    md += f"""

## What this point is not

- It is **not** supported as canonical HS
- It is **not** supported as canonical TO
- It is **not yet** supported as a distinct new gait event timing with fixed cycle position across subject and speed

## What remains unknown

- Whether the point reflects a specific trunk dynamic mechanism, such as propulsion response, weight transfer, or COM/pelvis oscillation timing
- Whether the same trunk-timing interpretation holds in smartphone sparse-gold data
- Whether the speed dependence is intrinsic to the trunk dynamic or an artifact of the current sensing / candidate definition
"""

    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(out_dir)


if __name__ == "__main__":
    main()
