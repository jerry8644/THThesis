## Phase 1 – Structural Evidence Exploration (Completed)

Objective:
Assess whether plausible gait event candidates can emerge from trunk-mounted IMU signal structure alone under zero-to-minimal assumptions, without any manual annotation or physiological alignment.

Explored directions:

- Local shape recurrence using windowed pattern similarity
- Event-based temporal regularity using local extrema as event proxies
- Frequency-domain structure using power spectrum analysis
- Minimal frequency-band sensitivity check (0.5–3 Hz)

Findings:

- Local shape recurrence did not yield stable or separable recurring templates and was insensitive to window scale (0.1–1.0 s).
- Event-based temporal regularity was dominated by event density/local oscillation; ordering-sensitive null models did not reveal sequential structure.
- Frequency-domain analysis showed band-limited walking energy but no single dominant peak, even under minimal band-pass assumptions.
- Overall, plausible gait event candidates did not automatically emerge from signal structure alone at the tested abstraction levels.

Outcome:
Phase 1 establishes that additional assumptions or constraints are required to stabilize candidate generation.

## Phase 2 – Minimal-Assumption Candidate Stabilization (To Be Discussed)

Objective:
Determine which minimal, defensible assumptions are necessary to enable stable and interpretable gait event candidate generation following Phase 1 findings.

Candidate directions for discussion:

- Band-limited preprocessing prior to event proxy extraction
- Axis selection sensitivity (e.g., magnitude vs single-axis)
- Steady-walking segment restriction
- Assumption-level sensitivity analysis across walking speeds

## Phase 3 – Learning-based Modeling (Deferred)

- Consider learning-based approaches only after
  Phase 1–2 outcomes are validated
- Model task definition is explicitly postponed

Phase 1 documentation and synthesis tasks are complete. Remaining work concerns Phase 2 discussion and assumption selection only; no further Phase 1 experiments or writeups are planned.
