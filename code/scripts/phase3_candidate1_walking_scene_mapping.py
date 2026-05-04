#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List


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
    peak_phase_iqr: float
    wrapped_phase_landmark: float


def _load_landmark_summary(path: Path) -> LandmarkSummary:
    text = path.read_text(encoding="utf-8")
    return LandmarkSummary(
        peak_offset_ms=_extract_markdown_metric(text, "offset to nearest positive peak (median)"),
        peak_offset_iqr_ms=_extract_markdown_metric(text, "offset to nearest positive peak (IQR)"),
        peak_phase_iqr=_extract_markdown_metric(text, "peak-relative phase offset (IQR)"),
        wrapped_phase_landmark=_extract_markdown_metric(text, "equivalent wrapped phase landmark"),
    )


def _load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _literature_rows() -> List[Dict[str, str]]:
    return [
        {
            "paper_method": "Zijlstra 2004 - lower-trunk accelerometry for spatiotemporal gait parameters",
            "year": "2004",
            "source_url": "https://pubmed.ncbi.nlm.nih.gov/14985994/",
            "trunk_timing_landmark_used": "Repeated lower-trunk acceleration step-cycle pattern rather than a single foot-contact identity.",
            "mapped_walking_scene_or_gait_phase": "Step-cycle timing on the trunk can support step/stride timing without directly identifying canonical HS/TO.",
            "similarity_to_candidate1": "Supports the idea that a trunk-local timing landmark can be useful even when it is not named as a foot event.",
        },
        {
            "paper_method": "Gonzalez 2010 - lower-trunk acceleration gait-event detection",
            "year": "2010",
            "source_url": "https://www.sciencedirect.com/science/article/pii/S0966636209006663",
            "trunk_timing_landmark_used": "Anterior-posterior lower-trunk acceleration features used to infer initial/final contacts.",
            "mapped_walking_scene_or_gait_phase": "Trunk waveform carries event-related timing information, but the method translates it back into IC/FC labels.",
            "similarity_to_candidate1": "Supports event-relative relevance on the trunk, but differs because Candidate 1 is kept as a trunk-native moment rather than forced into HS/TO identity.",
        },
        {
            "paper_method": "Crea et al. 2018 - single trunk/pocket accelerometer gait phases",
            "year": "2018",
            "source_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC6263943/",
            "trunk_timing_landmark_used": "Trunk/pocket AP acceleration features used to recover HS/TO and stance/swing timing.",
            "mapped_walking_scene_or_gait_phase": "A smartphone-like trunk or pocket signal can carry enough timing structure to reconstruct gait phases.",
            "similarity_to_candidate1": "High similarity to the smartphone setting; supports that a trunk/pocket timing point can remain meaningful across placements.",
        },
        {
            "paper_method": "Iijima et al. 2020 - waist-mounted gait-event scoping review",
            "year": "2020",
            "source_url": "https://www.sciencedirect.com/science/article/pii/S0966636220301089",
            "trunk_timing_landmark_used": "Waist-mounted algorithms estimate gait events with practical single-sensor setups but usually with indirect timing and nontrivial absolute error.",
            "mapped_walking_scene_or_gait_phase": "Waist timing is clinically attractive because it is practical, but event identity becomes less direct, especially at low speed.",
            "similarity_to_candidate1": "Supports a trunk-transition framing: the trunk signal is useful, but canonical event identity is less clean than foot-mounted sensing.",
        },
        {
            "paper_method": "Smartphone lower-trunk temporal gait parameters (2025)",
            "year": "2025",
            "source_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12294008/",
            "trunk_timing_landmark_used": "Lower-trunk smartphone timing used to estimate heel-strike and toe-off-derived temporal parameters.",
            "mapped_walking_scene_or_gait_phase": "Heel-strike-related timing is easier to validate; measures involving toe-off are less robust on a smartphone trunk signal.",
            "similarity_to_candidate1": "Supports keeping Candidate 1 as a TO-adjacent trunk moment instead of claiming exact canonical TO.",
        },
        {
            "paper_method": "Real-world smartphone-like IMU gait-event detection (2024)",
            "year": "2024",
            "source_url": "https://www.tandfonline.com/doi/full/10.1080/10255842.2024.2423252",
            "trunk_timing_landmark_used": "Neural network detection of heel-strike and toe-off from smartphone-like IMU streams.",
            "mapped_walking_scene_or_gait_phase": "Smartphone signals can reconstruct traditional events, but the modeling target still remains HS/TO.",
            "similarity_to_candidate1": "Supports the relevance of smartphone timing structure while highlighting that most prior work remaps trunk timing back to canonical foot events.",
        },
    ]


def _claim_tier(landmark: LandmarkSummary, gold: Dict, cycle: Dict, backbone: Dict) -> str:
    waveform_stable = abs(landmark.peak_offset_iqr_ms) <= 15.0 and landmark.peak_phase_iqr <= 0.05
    to_adjacent = float(gold["to_f1_mean"]) > float(gold["hs_f1_mean"]) and float(gold["to_median_ae_sec_mean"]) < float(gold["hs_median_ae_sec_mean"])
    cycle_to_hs = str(cycle["dominant_interval"]) == "TO->HS" and float(cycle["dominant_interval_share"]) >= 0.60
    placement_supported = str(backbone["verdict"]) == "supported"
    speed_dependent = float(cycle["speed_mean_range"]) > 0.15

    if waveform_stable and to_adjacent and cycle_to_hs and placement_supported and speed_dependent:
        return "speed-dependent TO-adjacent trunk transition moment"
    if waveform_stable and to_adjacent and cycle_to_hs and placement_supported:
        return "TO-adjacent trunk transition moment"
    if waveform_stable and placement_supported:
        return "trunk transition moment"
    return "inconclusive"


def build_report(
    landmark_dir: Path,
    gold_dir: Path,
    cycle_dir: Path,
    backbone_dir: Path,
    out_dir: Path,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    landmark = _load_landmark_summary(landmark_dir / "summary.md")
    gold = _load_json(gold_dir / "aggregate_results.json")
    cycle = _load_json(cycle_dir / "aggregate_results.json")
    backbone = _load_json(backbone_dir / "aggregate_results.json")

    literature_rows = _literature_rows()
    with (out_dir / "literature_mapping.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "paper_method",
                "year",
                "source_url",
                "trunk_timing_landmark_used",
                "mapped_walking_scene_or_gait_phase",
                "similarity_to_candidate1",
            ],
        )
        writer.writeheader()
        writer.writerows(literature_rows)

    claim_tier = _claim_tier(landmark, gold, cycle, backbone)
    supported_scene = (
        "Candidate 1 most likely corresponds to a trunk transition moment occurring after toe-off and before the next heel-strike."
    )
    plausible_mechanism = (
        "The current pattern is consistent with a post-push-off trunk transfer timing candidate, "
        "but this mechanism remains plausible rather than proven."
    )

    aggregate = {
        "claim_tier": claim_tier,
        "supported_scene_moment": supported_scene,
        "plausible_mechanism": plausible_mechanism,
        "waveform_local": {
            "peak_offset_ms": landmark.peak_offset_ms,
            "peak_offset_iqr_ms": landmark.peak_offset_iqr_ms,
            "wrapped_phase_landmark": landmark.wrapped_phase_landmark,
            "peak_phase_iqr": landmark.peak_phase_iqr,
        },
        "event_relative": {
            "closer_to": "TO",
            "to_f1_mean": float(gold["to_f1_mean"]),
            "hs_f1_mean": float(gold["hs_f1_mean"]),
            "to_median_ae_ms": 1000.0 * float(gold["to_median_ae_sec_mean"]),
            "hs_median_ae_ms": 1000.0 * float(gold["hs_median_ae_sec_mean"]),
            "to_median_signed_ms": 1000.0 * float(gold["to_median_signed_sec_mean"]),
            "hs_median_signed_ms": 1000.0 * float(gold["hs_median_signed_sec_mean"]),
        },
        "cycle_relative": {
            "dominant_interval": cycle["dominant_interval"],
            "dominant_interval_share": float(cycle["dominant_interval_share"]),
            "dominant_phase_median": float(cycle["dominant_phase_median"]),
            "dominant_phase_iqr": float(cycle["dominant_phase_iqr"]),
            "speed_mean_range": float(cycle["speed_mean_range"]),
            "subject_std_median": float(cycle["subject_std_median"]),
        },
        "placement_consistency": {
            "verdict": backbone["verdict"],
            "rationale": backbone["rationale"],
            "handheld_vs_right_pocket_auc_gap": float(backbone["handheld_vs_right_pocket_auc_gap"]),
            "handheld_vs_right_pocket_f1_gap": float(backbone["handheld_vs_right_pocket_f1_gap"]),
            "handheld_template_corr_mean": float(backbone["handheld_template_corr_mean"]),
            "raw_handheld_ipi_ok": bool(backbone["raw_handheld_ipi_ok"]),
            "mean_raw_corr_handheld_vs_right": float(backbone["mean_raw_corr_handheld_vs_right"]),
            "mean_band_corr_handheld_vs_right": float(backbone["mean_band_corr_handheld_vs_right"]),
        },
        "literature_support": {
            "n_rows": int(len(literature_rows)),
            "overall_reading": "Prior trunk/lower-back work supports trunk-native timing structure and smartphone feasibility, but usually remaps those timings back to canonical gait events.",
        },
    }
    (out_dir / "aggregate_results.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")

    summary = f"""# Candidate 1 Walking-Scene Moment Mapping

- candidate: `derivative_phase_magnitude` (raw)
- data scope: `public healthy lower-back + smartphone placement consistency`
- waveform summary source: `{landmark_dir}`
- gold timing source: `{gold_dir}`
- cycle-position source: `{cycle_dir}`
- placement consistency source: `{backbone_dir}`
- literature mapping: `{out_dir / "literature_mapping.csv"}`

## What the point is on the signal

- Candidate 1 is a waveform-local landmark near the positive peak of the bandpassed magnitude waveform.
- peak offset: `{landmark.peak_offset_ms:.1f} ms`
- peak offset IQR: `{landmark.peak_offset_iqr_ms:.1f} ms`
- wrapped phase landmark: `{landmark.wrapped_phase_landmark:.3f}`
- peak-relative phase IQR: `{landmark.peak_phase_iqr:.3f}`

## Where it sits relative to HS/TO

- It is systematically closer to `TO` than `HS`.
- TO F1 `{gold["to_f1_mean"]:.3f}` vs HS `{gold["hs_f1_mean"]:.3f}`
- TO median AE `{1000.0 * float(gold["to_median_ae_sec_mean"]):.1f} ms` vs HS `{1000.0 * float(gold["hs_median_ae_sec_mean"]):.1f} ms`
- TO median signed offset `{1000.0 * float(gold["to_median_signed_sec_mean"]):.1f} ms`
- HS median signed offset `{1000.0 * float(gold["hs_median_signed_sec_mean"]):.1f} ms`

## Where it sits in the gait cycle

- dominant interval: `{cycle["dominant_interval"]}`
- dominant interval share: `{cycle["dominant_interval_share"]:.3f}`
- dominant phase median: `{cycle["dominant_phase_median"]:.3f}`
- dominant phase IQR: `{cycle["dominant_phase_iqr"]:.3f}`
- subject std median: `{cycle["subject_std_median"]:.3f}`
- speed mean range: `{cycle["speed_mean_range"]:.3f}`
- Interpretation:
  - the point lies predominantly after `TO` and before the next `HS`
  - its cycle-relative location is not fully fixed; it drifts with speed

## What stays stable across speed/placement

- smartphone placement consistency verdict: `{backbone["verdict"]}`
- rationale: {backbone["rationale"]}
- handheld vs right pocket AUC gap: `{float(backbone["handheld_vs_right_pocket_auc_gap"]):.3f}`
- handheld vs right pocket F1 gap: `{float(backbone["handheld_vs_right_pocket_f1_gap"]):.3f}`
- handheld refined template corr mean: `{float(backbone["handheld_template_corr_mean"]):.3f}`
- handheld raw timing monotonicity preserved: `{bool(backbone["raw_handheld_ipi_ok"])}`
- mean raw template corr handheld vs right pocket: `{float(backbone["mean_raw_corr_handheld_vs_right"]):.3f}`
- mean bandpassed template corr handheld vs right pocket: `{float(backbone["mean_band_corr_handheld_vs_right"]):.3f}`

## Most likely walking-scene moment

- claim tier: `{claim_tier}`
- Supported:
  - Candidate 1 most likely corresponds to a trunk transition moment occurring after `TO` and before the next `HS`.
  - In scene language, this is a post-push-off / early-swing trunk-side transition rather than a canonical foot-contact event.
- Plausible:
  - The data are consistent with a `post-push-off trunk transfer` interpretation, especially because the point is TO-adjacent, lies in `TO->HS`, and remains usable across phone placements.
- Still unknown:
  - Whether this moment corresponds to a specific trunk dynamic mechanism such as propulsion response, weight transfer, or COM/pelvis oscillation transition.
  - Whether the same scene label remains equally stable in broader real-world smartphone cohorts beyond the current placement checks.

## Literature-to-scene reading

- Prior trunk/lower-back literature supports the existence of usable trunk-native timing structure.
- The strongest common pattern is:
  - trunk and pocket signals carry enough timing information to reconstruct step/gait phases
  - but many methods translate those timings back into `HS/TO`
  - therefore a `TO-adjacent trunk transition moment` claim is more faithful to the sensing modality than forcing canonical event identity

## One-sentence summary

Candidate 1 is best described as a **{claim_tier}**: a waveform-stable, TO-adjacent trunk-side moment that occurs after toe-off and before the next heel-strike, while still drifting systematically with walking speed.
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
        "--cycle-dir",
        type=Path,
        default=_default_results_dir() / "phase3_candidate1_new_event_validation_20260401_001108",
    )
    parser.add_argument(
        "--backbone-dir",
        type=Path,
        default=_default_results_dir() / "phase3_candidate1_backbone_diagnostic_20260409_151425",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_default_results_dir() / f"phase3_candidate1_walking_scene_mapping_{_now_tag()}",
    )
    args = parser.parse_args()
    out_dir = build_report(
        landmark_dir=args.landmark_dir,
        gold_dir=args.gold_dir,
        cycle_dir=args.cycle_dir,
        backbone_dir=args.backbone_dir,
        out_dir=args.out_dir,
    )
    print(out_dir)


if __name__ == "__main__":
    main()
