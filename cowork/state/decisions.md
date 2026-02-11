# Decisions Log

## Data & Sensor Decisions

- Use trunk-mounted IMU (smartphone) instead of foot-mounted sensors
- Use acceleration signals without manual annotation
- Treat static recordings as optional exploratory reference, not ground truth

## Data Usage & Collection Strategy

### Confirmed Decisions

- Separate data usage into:
  - Pilot / development data for method exploration
  - Formal experimental data for final evaluation
- Do not reuse pilot data for quantitative evaluation
- Collect formal experimental data only after method finalization

### Phase 1 Outcome (Structural Evidence without Labels)

- Under a zero-to-minimal-assumption setting on trunk-mounted IMU acceleration (including turning) and without manual annotation, Phase 1 did not yield stable, event-level gait candidate structure from signal structure alone.

- Local shape recurrence analysis using windowed pattern distances showed no separable recurring templates and was scale-insensitive across window lengths from 0.1 to 1.0 seconds.

- Event-based temporal regularity analysis using local extrema as event proxies showed inter-event interval behavior dominated by event density and local oscillation characteristics; an ordering-sensitive null model (shuffle_intervals with reconstructed event times) did not produce qualitative changes in interval-over-time patterns, indicating insufficient sequential ordering structure at the proxy-event level.

- Frequency-domain analysis (Welch) revealed band-limited walking energy within plausible gait-related frequencies; however, no single dominant frequency peak emerged even after introducing a minimal band-pass assumption (0.5–3 Hz) and inspecting the 0–5 Hz range.

- These results jointly indicate that, under the tested abstraction levels, plausible gait event candidates do not automatically emerge from trunk IMU signal structure alone, and that additional assumptions or constraints are required if candidate generation is to proceed in Phase 2.

### Rationale

- Prevent data leakage and implicit overfitting
- Preserve validity of later experimental results

## Phase 1 Problem Framing

### Confirmed Decisions

- Phase 1 is framed as an unsupervised problem
- Gait event candidates are generated without any manual annotation
- The goal of Phase 1 is plausibility based on signal structure,
  not correctness with respect to ground truth

### Rationale

- Avoid premature reliance on labeling assumptions
- Ensure Phase 1 functions as a feasibility and sanity check
- Allow multiple interpretations of signal structure
  before committing to specific heuristics

### Explicitly Excluded at Phase 1

- No physiological event alignment
- No accuracy-based evaluation
- No supervised or weakly supervised learning
- No claim that candidates correspond to true gait events

- ### Evaluated and Rejected Structural Hypotheses (Phase 1)

- Local shape recurrence was investigated as a potential source of structural evidence for unsupervised gait event candidate generation.

  Rationale:
  Using trunk-mounted IMU walking data, a systematic window-length sweep from 0.1 to 1.0 seconds (step size 0.1 s) was conducted under the constraint of not relying on peak detection, event alignment, or rule-based assumptions. Across all tested window scales, the window shape distance distributions consistently exhibited smooth unimodal profiles without distinct low-distance clusters, and the qualitative behavior remained invariant to window length. This scale-insensitive outcome rules out inappropriate window selection as the cause of the negative observation.

  Status:
  Rejected for Phase 1 (negative result, scale-insensitive).

- Event-based temporal regularity (using local extrema as event proxies) was investigated as a potential source of structural evidence for unsupervised gait event candidate generation.

  Rationale:
  Local extrema were used as event proxies on trunk-mounted IMU walking data, and inter-event intervals (Δt) were analyzed via both an interval distribution and an interval-over-time visualization. A null model was constructed by shuffling inter-event intervals (shuffle_intervals) and reconstructing event times while preserving the same set of Δt values. The interval distribution is expected to remain similar under this null model; therefore the primary diagnostic is the interval-over-time behavior. In the observed results, the interval-over-time patterns remained qualitatively similar between ordered and shuffle_intervals, indicating that the observed interval structure is not sensitive to sequential ordering and is dominated by event density / local oscillation characteristics rather than a walk-specific temporal ordering structure.

  Status:
  Rejected for Phase 1 (negative result under ordering-sensitive null model).

## Design Philosophy

- Separate problem framing from method selection
- Promote only assumptions that can be explicitly defended
- Prefer structural evidence over task-specific tuning
