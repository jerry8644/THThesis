## Phase 2 Governance: Minimal-Assumption Evaluation

Phase 2 is defined as a structured evaluation of which minimal, defensible assumptions are necessary for stabilizing candidate generation, following Phase 1 results.

Phase 2 MUST adhere to the following constraints:
- No use of ground truth alignment, precision/recall, or event accuracy metrics.
- No predefined event definitions.
- Each assumption must be evaluated independently against a fixed baseline.
- Improvements must be assessed using label-free, quantitative stability criteria only.

Allowed evaluation criteria include:
- Temporal regularity measured via inter-peak interval variability.
- Within-record consistency measured via cross-segment structural similarity.
- Cross-condition (e.g., walking speed) consistency measured via relative variability.

Any Phase 2 investigation that violates these constraints is considered out of scope.
