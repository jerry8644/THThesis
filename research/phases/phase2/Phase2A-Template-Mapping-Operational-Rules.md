# Phase 2-A Operational Mapping Rules (Hypothesis Only)

## Purpose and scope
This note defines operational (hypothesis-only) rules for mapping signal template shapes to gait events (heel-strike / toe-off) based on Phase 2-A directional findings. These rules are not ground truth, not validated, and are strictly used to keep any mapping assumptions explicit and testable. The mapping is optional and should only be used as a working hypothesis when a downstream step requires event-type labels.

## Phase 2-A context (minimal directional assumption)
Phase 2-A showed that single-axis representations can improve temporal regularity without consistent within-record stability, and that different axes contribute different strengths (timing vs energy vs stability). This suggests an operational division of axis roles:
- Timing axis: best delta-t regularity (lowest m1_cv / m1_iqr/median). Often aligns with the axis that shows the clearest periodicity.
- Intensity axis: highest gait-band energy ratio (relative power in 0.5-3 Hz or similar gait band).
- Posture/offset axis: axis with strongest low-frequency drift or baseline shifts (reflecting orientation or postural changes).

These roles are hypotheses, derived from Phase 2-A stability patterns, and must be reported as such.

---

## Axis role assignment (operational rule)
Goal: assign each axis a role (timing, intensity, posture) without using labels.

1. Timing axis
   - Choose the axis with the lowest median delta-t variability (m1_cv or m1_iqr/median) across conditions.
   - If multiple axes tie, keep all as candidates and mark mapping as ambiguous.

2. Intensity axis
   - Choose the axis with the highest gait-band energy ratio (band energy / total energy).
   - If energy peaks differ across speeds or sessions, report unstable intensity axis and avoid hard mapping.

3. Posture axis
   - Choose the axis with the largest low-frequency drift or baseline variance (below gait band).
   - Use this axis only to flag non-steady segments and exclude them from mapping.

Critical constraint: These role assignments must be defined before inspecting event-type outcomes and must not be tuned to match expected heel-strike or toe-off timing.

---

## Template families (shape + slope + energy) - hypothesis only
Templates are short windows centered on local extrema of the timing axis (or candidate extrema from Phase 2-B).

### T1: Impact-like template (hypothesized heel-strike)
- Shape: sharp, high-curvature peak or trough (impulsive shape).
- Slope: large absolute slope around the extremum; rapid sign change in slope.
- Energy distribution: higher proportion of high-frequency energy (above gait band).
- Cross-axis corroboration: coincident burst in intensity axis within +/- 50 ms.
- Operational mapping: label as heel-strike candidate if criteria above hold and the event occurs near the start of a step interval.

### T2: Push-off-like template (hypothesized toe-off)
- Shape: broader, smoother peak or trough; longer duration than T1.
- Slope: moderate absolute slope; slower rise and fall.
- Energy distribution: concentrated in gait band with limited high-frequency content.
- Cross-axis corroboration: gradual increase or decrease in intensity axis; no sharp burst.
- Operational mapping: label as toe-off candidate if criteria above hold and the event occurs later within the same step interval.

### T3: Ambiguous or oscillatory template (no event mapping)
- Shape: multi-peak oscillations or low-contrast shapes.
- Slope/energy: no clear separation of band-specific energy.
- Operational mapping: do not assign heel-strike or toe-off; keep as untyped candidate.

---

## Event-pairing constraints (timing logic only)
These rules enforce temporal logic without claiming physiology.

1. Pairing window
   - Within each step cycle (estimated from timing axis delta-t), allow one T1 and one T2.
   - If multiple candidates exist, select those with the strongest template fit; mark the rest as ambiguous.

2. Ordering constraint (hypothesis)
   - If both T1 and T2 occur within a step interval, T1 precedes T2.
   - If ordering flips, mark the step as uncertain and do not assert event identity.

3. Relative timing ratio (soft check)
   - T2 should fall roughly 30-70% of the step interval after T1 (broad tolerance).
   - If outside this range, drop the mapping to untyped.

---

## Using axis roles in mapping (operational guidance)
- Timing axis defines when events occur (candidate timing). It should drive delta-t segmentation and event pairing.
- Intensity axis informs how strong an event is (impact vs push-off), not which axis is "correct."
- Posture axis flags context changes (turns, drift). If posture axis variance spikes, suppress mapping in those windows.

---

## Output labeling (must be explicit)
All outputs must include:
- A mapping flag: hypothesis_only = true.
- A confidence tag per event: typed, ambiguous, or untyped.
- The axis roles used and their stability status (stable, unstable, or ambiguous).

---

## Non-claims (explicitly required)
- These mappings do not claim physiological correctness.
- These mappings do not imply ground-truth alignment.
- These mappings do not validate heel-strike or toe-off detection accuracy.

They are operational rules only, intended to keep assumptions explicit when moving beyond Phase 2-A exploratory results.
