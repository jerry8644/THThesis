# Restrict resume to the same formal run identity

An interrupted Formal Evidence Run may resume only when its Formal Run Identity exactly matches the stored candidate metadata. A change to code, model, dataset, numerical or LUT configuration, diagnostic coverage, hardware, or concurrency requires a new Candidate Formal Result rather than combining outputs produced under different conditions.

## Consequences

Safe recovery from an ordinary interruption remains available, while mixed-version datasets, budgets, checkpoints, and timing records are rejected before evaluation continues.
