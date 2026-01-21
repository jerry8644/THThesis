# Phase 2-A template-to-event rules: small-scope validation plan

## Goal
Validate the Phase 2-A template-to-event rules using **existing data only**, with the smallest defensible sample while checking (1) template similarity across speeds and (2) event-rate alignment to gait-band expectations.

## Minimal sample selection (existing data only)
- **Records**: 1 subject × 3 speeds (slow, normal, fast) from the existing full-walk recordings already used in Phase 2-A.
- **Segments**: per speed, select **two non-overlapping 30 s windows** with steady walking (no start/stop and no prolonged turns), for **6 windows total**.
- **Rationale**: this yields cross-speed coverage with minimal data handling while still allowing within-speed repeatability checks.

## Event proxy settings (fixed for validation)
- **Axis**: z (Linear Acceleration z).
- **Event type**: local extrema, **negative polarity only** (local minima).
- **min_sep**: **0.40 s** (within the 0.4-0.5 s trusted range).

## Metrics & acceptance thresholds
### 1) Template similarity across speeds
- **Template definition**: for each speed, build the median template from detected events (same event proxy and segmentation rules as Phase 2-A).
- **Similarity metric**: normalized cross-correlation (NCC) or cosine similarity on z-scored templates.
- **Threshold**:
  - **Across speeds**: median pairwise similarity ≥ **0.70** (slow↔normal, normal↔fast, slow↔fast).
  - **Within-speed repeatability**: similarity between the two windows at the same speed ≥ **0.80**.

### 2) Event-rate alignment to gait-band
- **Event-rate**: compute events per second in each window.
- **Gait-band expectation**: 0.5–3.0 Hz.
- **Threshold**:
  - **Per-window**: event-rate within **[0.5, 3.0] Hz**.
  - **Across speeds ordering**: median rate should be **monotonic** (slow < normal < fast) with at least **0.15 Hz** separation between adjacent speeds.

## Pass/fail reporting
- **Pass** if all criteria are met:
  1. All three pairwise cross-speed template similarities ≥ 0.70.
  2. All three within-speed repeatability similarities ≥ 0.80.
  3. All six windows’ event-rates in [0.5, 3.0] Hz.
  4. Median event-rate is strictly increasing from slow → normal → fast with ≥ 0.15 Hz separation.
- **Fail** if any criterion is not met.
- **Report format**: one-page table with per-window rates, per-speed template similarity (within and cross-speed), and a final **PASS/FAIL** banner.
