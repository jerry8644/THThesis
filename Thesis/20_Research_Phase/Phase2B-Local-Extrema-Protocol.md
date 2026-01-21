# Phase 2-B Protocol: Local-Extrema Candidate Definition (Minimal Parameters + Sensitivity)

## Purpose
Define a Phase 2-B experiment that introduces a **minimal, defensible assumption**—using local extrema as candidate events—then evaluates stability with **label-free** metrics only, consistent with Phase 1 constraints.

## Alignment with Phase 1 Assumptions
- **No ground truth alignment or accuracy metrics.**
- **No predefined physiological event definition.** Local extrema are treated as *candidate points only*.
- **Evaluate each assumption independently** against a fixed baseline.
- **Use label-free stability criteria** (temporal regularity, within-record consistency, cross-condition consistency).

## Assumption Under Test (Phase 2-B)
> **Assumption A2-B:** Candidate events can be represented as local extrema in a single selected signal (e.g., axis or magnitude), without further physiological labeling.

This is strictly weaker than defining heel-strike/toe-off; it only asserts that *some* extrema may reflect stable structure.

## Candidate Definition (Minimal Parameters)
**Signal:** one chosen channel (e.g., acceleration magnitude or a single axis), consistent with Phase 2-A findings if available.

**Local-extrema rule (parameter-minimal):**
1. A sample at index *i* is a **local maximum** if `x[i-1] < x[i] > x[i+1]`.
2. A sample at index *i* is a **local minimum** if `x[i-1] > x[i] < x[i+1]`.

**Minimal parameters (baseline):**
- **Extrema type:** maxima-only *or* minima-only (choose one for baseline; the other is sensitivity).
- **Minimum separation (Δt_min):** derived from the data itself via quantile-based filtering of inter-extrema intervals (Phase 1-compatible) rather than a fixed physiological threshold.

**No amplitude threshold** is applied in the baseline.

## Baseline Condition
Use the **raw local extrema** (as defined above) without additional filtering, then apply the **self-derived Δt_min filter** using the within-record interval distribution:
- Compute all inter-extrema intervals.
- Set Δt_min to a low quantile (e.g., 5–10th percentile) of the interval distribution for that record.
- Remove extrema separated by less than Δt_min (keep earlier or higher-magnitude point, define rule once and keep fixed).

This preserves the Phase 1 principle of avoiding external timing assumptions.

## Sensitivity Check (Minimal, Structured)
Evaluate robustness by varying **only one factor at a time**, keeping baseline otherwise fixed.

1. **Extrema type sensitivity**
   - Compare maxima-only vs minima-only.

2. **Δt_min quantile sensitivity**
   - Compare q = 0.05 vs q = 0.10 vs q = 0.20.

3. **Optional smoothing sensitivity (if needed)**
   - Apply a minimal moving average (e.g., 3–5 samples) *only as a sensitivity check*, not baseline.
   - Report whether smoothing materially changes stability metrics.

No other parameters are introduced.

## Evaluation Metrics (Label-Free)
Use the Phase 2 allowed criteria:
- **Temporal regularity:** coefficient of variation (CV) of inter-extrema intervals.
- **Within-record consistency:** similarity of interval distributions across fixed-length segments (e.g., Jensen–Shannon divergence or Wasserstein distance).
- **Cross-condition consistency:** relative variability of CV across slow/normal/fast conditions.

## Procedure (Execution Plan)
1. **Select datasets** used in Phase 1 (slow/normal/fast walking; static as null).
2. **Extract candidate extrema** using baseline definition.
3. **Apply Δt_min filtering** (quantile-based per record).
4. **Compute stability metrics** for each record and condition.
5. **Run sensitivity checks** (extrema type, Δt_min quantile, optional smoothing).
6. **Compare against Phase 1 baseline** (Phase 1 event-proxy metrics) to determine whether this minimal assumption improves stability without introducing ground truth.

## Outputs / Artifacts
For each dataset + condition + variant:
- Interval distribution plot.
- Interval time series plot.
- Summary table of metrics (CV, segment divergence, cross-condition variability).

Store under: `THThesis/results/phase2b_local_extrema/...`

## Success / Stop Criteria
- **Proceed** if stability metrics improve relative to Phase 1 baseline *and* improvements are robust to sensitivity checks.
- **Stop** if improvements are inconsistent across conditions or highly sensitive to small parameter changes.

## Risk Notes
- Local extrema may overfit noise without smoothing; this is why smoothing is *optional* and only used for sensitivity.
- Quantile-based Δt_min could mask true multimodality; report full interval distributions alongside summary metrics.
