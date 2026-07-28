# Isolate candidate formal results from the accepted reference

Every optimized Formal Evidence Run will write a Candidate Formal Result to a new versioned result directory. The Accepted Research Reference is read-only: candidate runs may compare against it but may never overwrite it, append checkpoints to it, or resume within its directory.

## Consequences

A failed or interrupted optimization run cannot corrupt the original thesis evidence. Promotion of a candidate remains an explicit research decision after the Formal Invariance Gate, rather than an automatic side effect of executing the evaluator.
