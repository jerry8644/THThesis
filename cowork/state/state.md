# Project State

## Overall Status

Research topic: Gait Event Detection using Trunk-mounted IMU

Current focus: Phase 1 – Unsupervised gait event candidate generation

Status: Problem framing finalized; Phase 1 exploratory analyses completed; no final method adopted

Development stage: Phase 1 completed with negative findings; Phase 2 framing pending discussion

Implementation Status
Phase 1 – Unsupervised Candidate Generation

Status: Completed (exploratory analyses conducted; hypotheses evaluated and rejected)

Objective:

Examine whether, in the absence of any manual annotation,
IMU signal structure alone is sufficient to generate
plausible gait event candidates

Outcome:

Phase 1 analyses did not yield stable, event-level gait candidate structure
from trunk-mounted IMU signal structure alone under zero-to-minimal assumptions.

Notes:

Phase 1 analyses were conducted on walking data that included turning (no turn removal).

No final Phase 1 method was adopted due to insufficient structural evidence.

Phase 2 – Candidate Refinement and Stabilization

Status: To be discussed

Framing:

Phase 2 proceeds only if Phase 1 outcomes justify introducing explicit, minimal assumptions
to stabilize candidate generation.

Phase 2 does not alter Phase 1 conclusions and does not claim physiological correctness;
it focuses on identifying which minimal constraints are necessary for interpretability.

## Data Status

### Pilot / Development Data (Current)

- Purpose:
  - Explore signal characteristics
  - Examine structural properties of IMU signals
  - Support unsupervised feasibility analysis
- Static IMU data available
- Walking data available:
  - slow
  - normal
  - fast
- Notes:
  - These data are used for method exploration only
  - No quantitative evaluation or model training is conducted at this stage

### Formal Experimental Data (Planned)

- Status: Not collected
- Notes:
  - Formal data will be collected after Phase 1–2 methods are finalized
  - Pilot data will not be reused for final evaluation

## Implementation Status

### Phase 0 – Data Collection

- Status: Pilot data collection completed
- Completed:
  - IMU recording pipeline established
  - Sensor placement and recording protocol validated
  - Data format stabilized
- Notes:
  - This phase supports development and feasibility analysis only

### Phase 1 – Unsupervised Candidate Generation

- Status: Goal finalized, method not selected
- Objective:
  - Examine whether, in the absence of any manual annotation,
    IMU signal structure alone is sufficient to generate
    plausible gait event candidates
- Scope:
  - No use of ground-truth labels or supervised signals
  - Focus on structural properties of the signal
    (e.g., non-randomness, temporal consistency, recurrence)
- Notes:
  - Phase 1 does not aim to identify specific physiological gait events
  - Outputs are event candidates, not labels

### Phase 2 – Candidate Refinement and Stabilization

- Status: Not started
- Notes:
  - Phase 2 is contingent on Phase 1 demonstrating sufficient structure
  - Design space not yet committed

### Phase 3 – Learning-based Modeling

- Status: Not started
- Notes:
  - Dependent on the outcome of Phase 1 and Phase 2
  - No model task or training strategy defined

## Confidence Level

- Phase 1 framing: High confidence
- Phase 1 method: Not evaluated
- Phase 2–3: Not evaluated

## Next State (Tentative)

⚠️ This section is speculative and may be discarded.

Phase 2-A: Directional Information as a Minimal Assumption

Objective:
Following Phase 1 findings that magnitude-based representations suppress observable temporal structure, Phase 2-A evaluates whether introducing a single minimal assumption—preserving directional information via single-axis representations—leads to improved structural stability without defining events or using ground truth.

Baseline:
	•	Signal representation: acceleration magnitude
	•	Data usage: full walking recordings, including turning
	•	Preprocessing: identical to Phase 1 (no band limitation, no steady-segment filtering)
	•	No axis selection, no event definition

Evaluation criteria (label-free, quantitative):
	1.	Temporal regularity:
	•	Compute inter-peak intervals (Δt) using a fixed, minimal peak definition.
	•	Compare variability metrics (e.g., CV or IQR/median) between single-axis and magnitude representations.
	2.	Within-record consistency:
	•	Segment recordings into equal-length time windows.
	•	Compare structural summaries (e.g., Δt distributions or autocorrelation) across segments.
	•	Single-axis representations should show lower inter-segment divergence than magnitude.
	3.	Cross-speed consistency:
	•	Apply the same metrics to slow, normal, and fast walking conditions.
	•	Single-axis representations should exhibit lower between-speed variability relative to within-speed variability than magnitude.

Success condition:
Single-axis representations demonstrate consistent, parameter-insensitive improvements over magnitude across all three criteria.

Failure (kill) criteria:
	•	No systematic improvement relative to magnitude.
	•	Improvements occur only at a single walking speed.
	•	Apparent improvements require parameter tuning or segment selection.
	•	No axis exhibits behavior distinct from magnitude.

Interpretation:
If successful, directional information is justified as a necessary assumption for stabilizing candidate structure in Phase 2. If unsuccessful, directional information alone is insufficient as a stabilizing assumption and should not be carried forward.

Phase 2-B: Local-Extrema Candidate Definition (Minimal Parameters + Sensitivity Check)

Objective:
Define event candidates using a minimal, parameter-light local-extrema rule and evaluate whether candidate structure remains stable under small parameter perturbations, without introducing physiological definitions or ground truth.

Baseline (aligned to Phase 1 assumptions):
	•	Signal representation: acceleration magnitude (with optional parallel single-axis runs if Phase 2-A is active)
	•	Data usage: full walking recordings, including turning
	•	Preprocessing: identical to Phase 1 (no band limitation, no steady-segment filtering)
	•	No event labels, no physiological event mapping

Candidate definition (minimal parameters):
	•	Local extrema defined by sign changes in the first difference (strictly greater/less than immediate neighbors).
	•	Optional minimal smoothing: none by default; if needed, a single fixed-width moving average is applied uniformly.
	•	Single parameter: minimum separation (Δt_min) between consecutive extrema to avoid trivial oscillations.

Sensitivity check design:
	1.	Select a conservative baseline Δt_min (e.g., 0.2 s) with no additional thresholds.
	2.	Perturb Δt_min within a narrow band (e.g., ±0.05–0.10 s) and optionally toggle the minimal smoothing on/off.
	3.	Recompute candidate sets and stability metrics to verify that qualitative structure does not depend on a single tuned parameter.

Evaluation criteria (label-free, quantitative):
	1.	Temporal regularity:
	•	Compute inter-extrema intervals (Δt) and summarize variability (CV or IQR/median).
	2.	Within-record consistency:
	•	Compare Δt distributions or autocorrelation across equal-length segments.
	3.	Cross-speed consistency:
	•	Compare variability patterns across slow/normal/fast walking.
	4.	Sensitivity stability:
	•	Variability metrics should change smoothly with Δt_min perturbations; no sharp collapse in structure.

Success condition:
Candidate structure remains qualitatively stable across small Δt_min perturbations (and optional minimal smoothing toggle), with consistent improvements over Phase 1 baselines on at least two of the three stability criteria.

Failure (kill) criteria:
	•	Candidate structure changes drastically with small Δt_min perturbations.
	•	Apparent improvements appear only at a single tuned Δt_min.
	•	No improvement over Phase 1 baselines on any stability criterion.

Interpretation:
If stable under minimal parameter perturbations, local-extrema candidate definition is justified as a defensible minimal assumption for Phase 2. If not, local-extrema-based candidates are too parameter-sensitive to serve as a Phase 2 foundation.

Phase 1 paper-ready materials (figure captions, negative-result narratives, and literature positioning) have been completed and stored under Thesis/20_Research_Phase/. Phase 1 is considered fully archived at the documentation level.
