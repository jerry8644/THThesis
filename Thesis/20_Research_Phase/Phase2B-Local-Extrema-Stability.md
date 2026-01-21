# Phase 2-B — Local-Extrema Candidate Stability (Label-Free)

## Goal
Evaluate the local-extrema candidate definition using minimal parameters and sensitivity checks, then aggregate a Go/Kill decision using label-free stability metrics only.

## Experimental Setup
- **Datasets:** iphone walking slow/normal/fast (3 datasets per run).
- **Modes (event polarity):** `both`, `positive`, `negative`.
- **Sensitivity checks:** `event_min_separation_sec` ∈ {0.10, 0.15, 0.20}.
- **Representations:** `magnitude`, `axis:x`, `axis:y`, `axis:z`.
- **Metrics (label-free):**
  - Temporal regularity: `m1_cv`, `m1_iqr_over_median`.
  - Within-record consistency: `m2_within_record_l1`.
  - Cross-speed consistency: **cross-speed CV** computed from per-speed means (std/mean across slow/normal/fast).

All run summaries are aggregated in `results/phase2B_local_extrema/phase2B_local_extrema_summary.csv` and deltas versus magnitude are in `results/phase2B_local_extrema/phase2B_local_extrema_deltas.csv`.

## Aggregate Findings
### Mean deltas vs magnitude (negative = better)
Across all polarity + min-separation combinations (9 runs):
- **Axis X:**
  - `Δ m1_cv` = **-0.0362**
  - `Δ m1_iqr_over_median` = **-0.1140**
  - `Δ m2_within_record_l1` = **-0.0260**
- **Axis Y:**
  - `Δ m1_cv` = **-0.0007**
  - `Δ m1_iqr_over_median` = **-0.0255**
  - `Δ m2_within_record_l1` = **+0.0088**
- **Axis Z:**
  - `Δ m1_cv` = **-0.0132**
  - `Δ m1_iqr_over_median` = **-0.0571**
  - `Δ m2_within_record_l1` = **+0.0083**

Axis X is the only representation that is **consistently better than magnitude on average across all three core metrics**. Axis Y/Z show mixed or negative results on within-record consistency.

### Robustness across sensitivity checks
- **Axis X** achieves **all-3-metric wins in 5 / 9 runs** (notably for `minsep0p15` and `minsep0p20` in both/positive modes). In the remaining runs it still improves 2/3 metrics.
- **Axis Y/Z** improvements are inconsistent and often degrade `m2_within_record_l1`.

### Cross-speed stability (CV across speed means)
- **Axis X** shows improved cross-speed CV for `m1_cv` and `m2_within_record_l1`, but slightly worse cross-speed CV for `m1_iqr_over_median`.
- **Axis Y/Z** show no consistent cross-speed gains and often degrade `m2_within_record_l1` CV.

## Go/Kill Decision
**Decision: GO (conditional).**

**Rationale:**
- Axis X demonstrates a **systematic, parameter-robust improvement** over magnitude on all primary label-free metrics, with wins across most polarity/min-separation settings.
- Axis Y/Z do not show stable gains and should not be advanced without stronger evidence.

**Conditions / Next Steps:**
- Proceed using **axis X** as the primary candidate representation for subsequent phases.
- Keep **min separation at 0.15** as a stable baseline (best overall trade-off across modes).
- Continue to monitor cross-speed regularity (`m1_iqr_over_median`) since the cross-speed CV is less consistently improved.
