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

## Phase 2-A execution narrative (Phase 2-A integration)
This section documents the Phase 2-A run that was executed, the rationale for the parameter sweep, and what the observed metrics say about directional information under the Phase 2 governance rules. It is a working note and therefore intentionally descriptive rather than concise.

### What was run (data + pipeline)
- **Data usage:** The same walking recordings used in Phase 1 (slow, normal, fast) were processed end-to-end with no removal of turns, no steady-state filtering, and no band-limiting or axis reorientation. The only manipulation was representation (magnitude vs single-axis).
- **Representations:** Baseline magnitude vs raw \(a_x\), \(a_y\), \(a_z\) (signed).
- **Parameter sweep:** A small grid over the **minimal peak separation** proxy (sep0.10, sep0.15, sep0.20) and **fixed segment count** (seg8, seg10, seg12) was used to ensure parameter invariance conclusions do not hinge on a single segmentation choice.
- **Metrics captured:**
  - Temporal regularity of Δt (m1_cv_mean, m1_iqr_over_median_mean).
  - Within-record consistency (m2_within_record_l1_mean, m2_jsd_mean).
  - Cross-speed stability (m1_cv_std_across_speeds).
  - Proxy stability checks (peak_rate_cv_mean).

### Why this sweep (bandpass + template context from Phase 1)
Phase 1 showed that (1) **band-pass filtering (0.5-3 Hz) revealed walking energy but no single dominant peak**, and (2) **local shape recurrence yielded no separable repeating templates** across 0.1-1.0 s windows. Those outcomes implied that neither frequency alignment nor window-shape templates could stabilize event proxies without additional assumptions. Phase 2-A therefore tests the minimal directional assumption: if true gait-related oscillations are directionally coherent (e.g., a dominant axis tied to sagittal or vertical oscillations), then keeping signed single-axis signals should tighten Δt regularity and segment consistency relative to magnitude, even though the bandpass view did not show a clean dominant peak and templates did not separate.

### Key outcomes (numbers + comparisons)
**Aggregate deltas (axis - magnitude, averaged over all sep/segment settings):**
- **Axis X:** m1_cv_mean **+0.0080**, m1_iqr/median **-0.0728**, m2_l1 **+0.0168**, m2_jsd **+0.00469**, peak_rate_cv **+0.00336**, m1_cv_std_across_speeds **-0.00415**.
- **Axis Y:** m1_cv_mean **-0.0263**, m1_iqr/median **-0.0389**, m2_l1 **+0.00456**, m2_jsd **+0.00152**, peak_rate_cv **+0.00244**, m1_cv_std_across_speeds **-0.00807**.
- **Axis Z:** m1_cv_mean **+0.0200**, m1_iqr/median **+0.0175**, m2_l1 **+0.00511**, m2_jsd **+0.000866**, peak_rate_cv **+0.00108**, m1_cv_std_across_speeds **-0.00816**.

**Example setting (sep0.10_seg10) vs magnitude:**
- **Axis X:** m1_cv **+0.0235** (worse), m1_iqr/median **-0.0820** (better), m2_l1 **+0.0349** (worse), m2_jsd **+0.00380** (worse).
- **Axis Y:** m1_cv **-0.0567** (better), m1_iqr/median **-0.1490** (better), m2_l1 **+0.00218** (slightly worse), m2_jsd **+0.00214** (worse).
- **Axis Z:** m1_cv **+0.0200** (worse), m1_iqr/median **+0.00970** (worse), m2_l1 **+0.00238** (worse), m2_jsd **+0.00107** (worse).

**Win-rate summaries across all settings (fraction of subject/condition wins vs magnitude):**
- **Axis Y** wins on m1_cv **~0.67** of cases, but only **~0.44** for m2_l1 and **~0.40** for m2_jsd.
- **Axis Z** is the strongest for within-record similarity (m2_l1 win rate **~0.47**, m2_jsd **~0.46**), but underperforms on temporal regularity (m1_cv win rate **~0.26**).
- **Axis X** is inconsistent across all criteria (m1_cv win rate **~0.37**, m2_l1 **~0.32**, m2_jsd **~0.26**).

### Biomechanical interpretation (directional alignment vs magnitude)
- **Directional hypothesis:** If gait oscillations are directionally coherent, a single axis should reduce destructive interference that magnitude introduces (phase cancellation between axes), yielding more regular Δt and more stable segment distributions. This is the minimal assumption consistent with Phase 1's negative template and bandpass findings.
- **Observed pattern:** Axis Y shows the **clearest Δt regularity improvement** (m1_cv_mean decrease of ~0.026 and m1_iqr/median decrease of ~0.039 on average), which is consistent with one axis capturing a more phase-consistent oscillatory component. However, **within-record consistency does not improve** for Axis Y (m2_l1 and m2_jsd are slightly worse on average), indicating that the directional signal is not stable across segments or conditions.
- **Magnitude vs axis tradeoff:** The magnitude baseline seems to maintain cross-segment stability while sacrificing some Δt regularity (especially when an axis aligns with gait direction), suggesting that magnitude retains mixed-direction energy that dampens oscillatory variability but also masks directional regularity.
- **Template/bandpass implication:** The fact that axis-only representation improves temporal regularity without producing consistent within-record stability aligns with Phase 1's lack of separable templates and absence of a dominant bandpass peak: there is oscillatory energy but not a single stable waveform or frequency lock across conditions. Directional information provides partial structure, but not enough to yield stable templates or cross-condition regularity under label-free constraints.

## Latest completeness run summary (axis sweep)
Using `/Users/jerry/Desktop/THThesis/results/phase2/phase2A_axis_multimetric_sweep/phase2A_multimetric_summary.json`:
- **Average deltas vs magnitude (axis − magnitude across sep/segment settings):**
  - Axis X: Δm1_cv **+0.008**, Δm1_iqr/median **-0.073**, Δm2_within_record_l1 **+0.0168**.
  - Axis Y: Δm1_cv **-0.026**, Δm1_iqr/median **-0.039**, Δm2_within_record_l1 **+0.0046**.
  - Axis Z: Δm1_cv **+0.020**, Δm1_iqr/median **+0.018**, Δm2_within_record_l1 **+0.0051**.
- **Interpretation:** Axis Y improves temporal regularity (m1_cv, m1_iqr/median) on average but slightly worsens within-record consistency (m2). Axis X improves m1_iqr/median but degrades m1_cv and m2. Axis Z is neutral-to-worse on most metrics. No single axis currently improves all core criteria simultaneously, so Phase 2-A remains **inconclusive** pending stricter selection criteria or additional runs.

## Biomechanical plausibility validation (gait-band alignment)
Source: `/Users/jerry/Desktop/THThesis/results/phase2/phase2A_biomech_validation/phase2A_biomech_summary.md`.
- **Peak timing alignment:** Best event separation shifts to **0.4-0.5 s**; smaller `min_sep` values over-count events (rates exceed gait-band frequencies).
- **Speed monotonicity:** Axis Z shows the most consistent slow->fast dominant frequency increase (strongest monotonic trend), while magnitude/axis X are non-monotonic due to the fast condition dropping in frequency.
- **Signal energy:** Axis X has the highest gait-band energy ratio but weaker speed monotonicity; axis Z has lower energy but more gait-consistent timing.
- **Implication:** If we interpret the dominant gait-band as the stride cycle, the detected extrema at `min_sep` about 0.4-0.5 s align to ~2x that frequency (step-level events). Axis Z is the most timing-consistent candidate under this check, but energy strength and axis semantics remain ambiguous without orientation calibration.

### Extension: bandpass alignment and peak templates
Additional outputs:
- Bandpass alignment summary: `/Users/jerry/Desktop/THThesis/results/phase2/phase2A_biomech_validation/phase2A_biomech_bandpass_summary.json`
- Peak templates: `/Users/jerry/Desktop/THThesis/results/phase2/phase2A_biomech_validation/templates`

Observed patterns (0.5-3 Hz band):
- **Raw vs bandpass alignment:** Magnitude and axis X show the highest match ratios, but raw peak rates still run higher than bandpass (raw/bandpass ratio >1.1).
- **Axis Z consistency:** Axis Z has the closest raw-to-bandpass rate ratio (near 1.0) with a moderate match ratio, indicating timing closer to the gait-band envelope even if energy is lower.
- **Axis Y divergence:** Axis Y shows the weakest alignment (lower match ratio, larger median diff), suggesting more off-band activity in that axis.

## Outputs
- A structured comparison table/summary across axes and magnitude for each criterion.
- Plots for Δt distributions and consistency metrics with identical formatting across representations.
- A brief decision statement: **Go** (directional information justified) or **Kill** (insufficient evidence).
