# Use bidirectional ordered interventions for token/layer attribution

Status: Accepted.

The corpus-conditioned causal attribution study assigns the budget-512
all-layer next-token loss change to transformer layers with two intervention
paths. One path starts from the exact-activation model and adds Hermite layers
from input to output; the other adds them from output to input. The reported
layer/token attribution is the mean of the two path increments, and their
absolute disagreement is retained as an interaction diagnostic.

Both paths are circuit-faithful activation interventions and telescope exactly
to the all-layer token-loss delta. This gives every reported token and sample a
testable completeness identity while reducing dependence on one arbitrary
layer order.

Exact Shapley attribution is rejected because it requires evaluating an
intractable number of layer subsets for 12-layer GPT-2 and 32-layer LLaMA-2.
Independent single-layer ablations are also rejected as the primary estimand
because their effects do not add back to the observed all-layer result when
layers interact. The bidirectional average is still order-dependent and must
not be called an exact Shapley value; forward/reverse disagreement exposes that
limitation.
