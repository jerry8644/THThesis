# Project State

## Overall Status

- Research topic: Gait Event Detection using Trunk-mounted IMU
- Current phase: Phase 1 – Unsupervised gait event candidate generation
- Status: Problem framing finalized; design space defined; method not selected
- Development stage: Problem framing finalized, method design pending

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
