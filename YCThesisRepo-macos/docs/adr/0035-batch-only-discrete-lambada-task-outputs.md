# Batch only discrete LAMBADA task outputs

The LAMBADA evaluator performs one right-truncated research evaluation and then repeats a left-truncated native forward plus three Hermite-arm forwards solely to record four exact-match booleans. The CPU-first kernel qualification projects close to the two-hour full-run target, so the four extra task forwards are a material remaining cost.

The LAMBADA task will execute its native row and three Hermite rows in one shared model batch. This exception is limited to the task's discrete exact-match outputs. Loss, KL divergence, logits diagnostics, boundary metrics, and per-layer metrics remain on their existing single-sample, single-arm forwards because changing the batch shape changes FP32 logits bits. Shared runtime is allocated evenly across the four execution-cost fields so their sum remains the measured task wall time.

## Consequences

The batched task is admissible only when all 1,000 LAMBADA exact-match outputs are exactly identical to the immutable Accepted Research Reference. Any mismatch fails the Formal Invariance Gate and rejects this optimization. The batching result cannot support a claim that batched and sequential logits are bit-exact, and it does not authorize batching any floating-point Research Result Data.
