# Fix the formal worker count

Formal Evidence Runs on the canonical M4 Pro environment will use an explicit eight-worker Deterministic Exact-Kernel Optimization configuration and record it as part of the Formal Execution Configuration. Automatic worker selection is allowed for development feedback but not for formal cost measurement, because changing concurrency would make Execution Cost Data difficult to reproduce or compare even when Research Result Data remains invariant.

## Consequences

A formal run must reject a missing or implicit worker count. Results produced on different hardware or with different concurrency remain valid only as separately identified execution-cost runs and must not overwrite the canonical cost record.
