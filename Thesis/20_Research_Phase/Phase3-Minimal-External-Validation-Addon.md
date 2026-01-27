# Phase 3: Minimal External Validation Add-on

## Goal
Add a lightweight, external validation that increases confidence in the IC/TC separation results without expanding the thesis scope. The add-on uses a tiny, independent ground-truth subset plus a biomechanical plausibility check to verify *directional* consistency, not identity.

## Rationale (Why this is minimal yet valuable)
- **Resource-light:** Uses a small, hand-verified subset (e.g., 10–20 trials) and a simple plausibility rule set instead of a full re-labeling campaign.
- **Externally anchored:** Incorporates a small amount of ground truth or expert-checked labels outside the main pipeline.
- **No overclaiming:** The acceptance criteria target *consistency* and *plausibility*, not one-to-one IC/TC identity claims.

## Experiment A: Tiny Ground-Truth Subset (External Check)

### Data
- Select **10–20 representative trials** across subjects and conditions (balanced across speed/grade/condition if applicable).
- For each trial, identify **two short time windows** (e.g., 2–3 strides each) where IC/TC events are clear.
- **External validation source (choose one):**
  - (Preferred) A second human rater independent of the pipeline, or
  - A simple, conservative rule-based detector (e.g., vertical GRF threshold crossing if available).

### Steps
1. **Pre-register the subset**: list trial IDs and window timestamps before running the main pipeline on them.
2. **Generate external labels**: have the external rater or rule-based detector mark IC/TC event timing (or event order) within each window.
3. **Run the thesis pipeline** on the same windows.
4. **Compare outputs** only on *event ordering and coarse timing*:
   - Order: IC occurs before TC in a stride.
   - Timing: absolute difference in event timing within a **coarse tolerance** (e.g., ±50 ms or ±5% gait cycle).

### Acceptance Criteria
- **Event order agreement ≥ 90%** across all checked windows.
- **Timing within tolerance ≥ 70%** of events (IC/TC separately). These thresholds are intentionally modest to avoid overclaiming.

## Experiment B: Biomechanical Plausibility Check (Internal-Consistency Gate)

### Data
- Use the full dataset (no extra labeling needed).

### Steps
1. For each predicted IC/TC pair, compute **simple plausibility metrics**:
   - **Stride phase ordering:** IC must precede TC within a stride.
   - **Stance duration bounds:** TC − IC should lie within a plausible range (e.g., 200–900 ms or 20–70% of gait cycle).
2. Flag predictions outside these bounds.

### Acceptance Criteria
- **Plausible ordering ≥ 98%** of strides.
- **Plausible stance duration ≥ 90%** of strides.

## How This Strengthens the Thesis Without Overclaiming
- The ground-truth subset provides **external anchoring** for *directional* correctness (order + coarse timing), not exact identity.
- The plausibility check shows that predictions obey **basic biomechanical constraints**, increasing trust that the IC/TC separation is not arbitrary.
- The acceptance criteria are **conservative** and framed as *consistency checks*, explicitly avoiding claims of full IC/TC identity or clinical-grade accuracy.

## Reporting (Suggested Thesis Text Snippet)
"We performed a minimal external validation using a tiny, pre-registered subset (10–20 trials) with independent IC/TC annotations (or conservative rule-based detections). We evaluated only event ordering and coarse timing (±50 ms or ±5% gait cycle), not exact identity. We additionally applied biomechanical plausibility checks (ordering and stance-duration bounds) to the full dataset. These checks provide conservative, external anchoring and internal-consistency evidence without implying clinical-grade or one-to-one IC/TC identity."
