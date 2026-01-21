# Phase 2-A Experiment Protocol: Directional Information vs Magnitude

## Purpose
Phase 2-A evaluates whether a single minimal assumption—preserving directional information via single-axis acceleration—improves label-free structural stability compared to acceleration magnitude. This protocol operationalizes the Phase 2 governance constraints and the Phase 1 baseline assumptions, ensuring the comparison remains label-free and event-definition-free.

## Alignment with Phase 1 Assumptions
Phase 2-A inherits Phase 1 preprocessing and data usage with no additional filtering or restrictions:
- **No ground truth, no event definition.** Only label-free, quantitative stability metrics are permitted.
- **No band limitation, no steady-segment filtering.** Full walking recordings are used, including turning segments.
- **Fixed, minimal peak proxy only.** Any peak-finding used for Δt computation must be identical across all representations and remain parameter-insensitive.
- **Baseline representation is acceleration magnitude.** All comparisons are performed against this fixed baseline.

## Representations
### 1) Magnitude (Baseline)
- **Definition:** \(a_{mag}(t) = \sqrt{a_x(t)^2 + a_y(t)^2 + a_z(t)^2}\)
- **Usage:** Serves as the fixed baseline for all evaluation criteria.

### 2) Single-Axis
- **Definition:** Use each raw axis independently (\(a_x\), \(a_y\), \(a_z\)).
- **Normalization:** None beyond Phase 1 preprocessing. No reorientation or projection is allowed.
- **Sign handling:** Retain signed signal; do not take absolute value. Peaks are detected on the signed signal using the same minimal proxy as the magnitude baseline.

## Axis Selection Policy
Axis choice must remain **data-agnostic** and **condition-agnostic**.

### Required reporting
- **Report all three axes** (\(a_x\), \(a_y\), \(a_z\)) in parallel with the magnitude baseline.
- **No post-hoc cherry-picking.** The experiment is only considered successful if at least one axis shows consistent improvement under all criteria **and** no axis shows contradictory or unstable behavior that would undermine the assumption’s generality.

### Optional axis summary (allowed)
If a single-axis summary is needed for narrative simplicity:
- Use a **predeclared rule**, such as “select the axis with the lowest median Δt variability averaged across all conditions.”
- The selection rule must be defined **before** viewing results and applied uniformly to every subject/session.
- If the rule selects different axes across conditions or sessions, the result must be reported as **unstable** and treated as a negative outcome.

## Controls
### Control 1: Parameter invariance
- The peak proxy and any segmentation must remain fixed across magnitude and all axes.
- No axis-specific tuning or threshold adjustments are permitted.

### Control 2: Condition invariance
- Apply the same pipeline to slow, normal, and fast walking.
- Improvements must be observed across **all** conditions to count as success.

### Control 3: Segment invariance
- Segment recordings using the same fixed windowing scheme used in Phase 1 (e.g., equal-length windows).
- No steady-state selection or removal of turns is allowed.

### Control 4: Representation-only manipulation
- The only experimental manipulation is the representation (magnitude vs single-axis).
- All other pipeline steps are identical to Phase 1.

## Evaluation Criteria (Label-Free)
1. **Temporal regularity**
   - Compute inter-peak intervals (Δt) using the fixed minimal peak proxy.
   - Compare variability (e.g., CV or IQR/median) between single-axis and magnitude.
2. **Within-record consistency**
   - Compare Δt distributions or autocorrelation summaries across equal-length segments.
   - Single-axis should exhibit lower inter-segment divergence than magnitude.
3. **Cross-speed consistency**
   - Compare variability between slow/normal/fast relative to within-speed variability.
   - Single-axis should show reduced between-speed dispersion relative to magnitude.

## Success vs Failure Conditions
**Success** requires consistent, parameter-insensitive improvement of at least one axis across all three criteria and all walking conditions.

**Failure (kill) conditions:**
- No axis improves over magnitude across all criteria.
- Improvements occur only in a single speed condition.
- Improvement depends on parameter tuning or selective segmentation.
- Axis selection is unstable across sessions/conditions.

## Latest completeness run summary (axis sweep)
Using `results/phase2A_axis_multimetric_sweep/phase2A_multimetric_summary.json`:
- **Average deltas vs magnitude (axis − magnitude across sep/segment settings):**
  - Axis X: Δm1_cv **+0.008**, Δm1_iqr/median **-0.073**, Δm2_within_record_l1 **+0.0168**.
  - Axis Y: Δm1_cv **-0.026**, Δm1_iqr/median **-0.039**, Δm2_within_record_l1 **+0.0046**.
  - Axis Z: Δm1_cv **+0.020**, Δm1_iqr/median **+0.018**, Δm2_within_record_l1 **+0.0051**.
- **Interpretation:** Axis Y improves temporal regularity (m1_cv, m1_iqr/median) on average but slightly worsens within-record consistency (m2). Axis X improves m1_iqr/median but degrades m1_cv and m2. Axis Z is neutral-to-worse on most metrics. No single axis currently improves all core criteria simultaneously, so Phase 2-A remains **inconclusive** pending stricter selection criteria or additional runs.

## Outputs
- A structured comparison table/summary across axes and magnitude for each criterion.
- Plots for Δt distributions and consistency metrics with identical formatting across representations.
- A brief decision statement: **Go** (directional information justified) or **Kill** (insufficient evidence).
