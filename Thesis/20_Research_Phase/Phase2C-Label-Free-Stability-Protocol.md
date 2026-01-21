# Phase 2-C: Label-Free Stability Protocol

## Purpose
Define the Phase 2-C experiment protocol for evaluating candidate stability **without labels**, using metrics that stay consistent with Phase 1 assumptions (minimal assumptions, no physiological event claims, and no manual annotations).

## Alignment with Phase 1 Assumptions
- **No labels / no event definitions:** outputs are candidate structures only.
- **Minimal assumptions:** avoid additional physiological priors; only apply the minimal assumptions already accepted in Phase 2 (if any).
- **Same preprocessing baseline as Phase 1** unless explicitly stated:
  - No band limitation unless pre-registered.
  - No steady-segment filtering unless pre-registered.
  - Full walking recordings including turning.

## Data Scope
- **Pilot walking data only** (slow/normal/fast conditions).
- Use the same recording sessions as Phase 1 for comparability.
- Do **not** reuse pilot data for any final evaluation beyond Phase 2 protocol validation.

## Experimental Setup
1. **Candidate generation pipeline**
   - Use the Phase 2 candidate-generation approach under test (must be minimal-assumption and pre-registered).
   - Keep peak/event proxy definition fixed across conditions.
2. **Windowing**
   - Split each recording into equal-length windows (e.g., 10–30 s); keep windowing fixed across all comparisons.
3. **Conditions**
   - Compare across **walking speeds** (slow/normal/fast).
   - Compare within **single recording** (window-to-window stability).

## Label-Free Stability Metrics
Report all metrics for each condition, each axis/representation, and each recording.

### 1) Temporal Regularity (within-window)
- Inter-event interval distribution (Δt) for each window.
- **Metrics:** coefficient of variation (CV), IQR/median, and median Δt.

### 2) Within-Record Structural Consistency (across windows)
- Divergence between window-level Δt distributions.
- **Metrics:** Jensen–Shannon divergence (JSD) or Earth Mover’s Distance (EMD).
- **Reporting:** median and upper quartile divergence across all window pairs.

### 3) Cross-Speed Stability
- Compare Δt distribution summaries across slow/normal/fast.
- **Metrics:**
  - Between-speed variance vs within-speed variance (ratio).
  - Cross-speed JSD/EMD between aggregated Δt distributions.

### 4) Autocorrelation Stability (optional, label-free)
- Compute autocorrelation of each window and compare peak-lag locations.
- **Metrics:** lag variance of first prominent autocorrelation peak; inter-window variance.

## Negative Controls (Required)
These must be run to confirm that improvements are not artifacts.

1. **Phase 1 baseline representation**
   - Use magnitude-only representation with Phase 1 preprocessing.
   - Expectation: should **not** show strong stability improvements.
2. **Time-shuffled surrogate**
   - Shuffle each recording within windows (preserve amplitude distribution, destroy temporal structure).
   - Expectation: Δt regularity and inter-window consistency should degrade.
3. **Peak-density matched null**
   - Randomize event times while preserving event count per window.
   - Expectation: divergence metrics should worsen relative to true ordering.

## Success Criteria (Go)
Phase 2-C is **successful** if, relative to Phase 1 baseline and negative controls:
- **Temporal regularity** improves consistently (lower CV/IQR/median spread) across all speeds.
- **Within-record consistency** improves (lower median JSD/EMD) without window-specific tuning.
- **Cross-speed stability** improves (lower between-speed variance ratio) while within-speed stability remains acceptable.
- Improvements are **parameter-insensitive** within reasonable ranges.

## Kill Criteria (Stop)
Phase 2-C should be **abandoned** if any of the following hold:
- No systematic improvement over Phase 1 baseline.
- Improvements appear only at a single walking speed.
- Stability gains appear only after aggressive parameter tuning or manual window selection.
- Negative controls show comparable “improvements,” indicating metric artifacts.

## Reporting Checklist
- [ ] Confirm preprocessing and assumptions (explicitly list deviations from Phase 1).
- [ ] Document candidate-generation parameters and window lengths.
- [ ] Report all metrics (CV, IQR/median, JSD/EMD, variance ratios) per condition.
- [ ] Include negative control results side-by-side with primary results.
- [ ] Provide per-record plots (Δt histograms, divergence matrices) and summary tables.
- [ ] Explicitly state whether success criteria are met; if not, cite which kill criteria triggered.

## Notes
- Phase 2-C does **not** claim physiological validity or event identity.
- Phase 2-C is strictly a **stability** protocol; any downstream modeling remains Phase 3.
