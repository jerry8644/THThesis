# Freeze the accepted research reference

The completed WikiText-2 and LAMBADA-1000 Research Result Data will become the first Accepted Research Reference for evaluation-performance work. A versioned manifest will retain its own integrity hash while excluding runtime, peak memory, and other Execution Cost Data; optimization commands and tests may compare against it but may never record or update it automatically.

## Consequences

Updating the reference requires an explicit research-protocol decision and a deliberately identified new version. An invariance failure cannot be resolved by accepting the optimized output as a new snapshot.
