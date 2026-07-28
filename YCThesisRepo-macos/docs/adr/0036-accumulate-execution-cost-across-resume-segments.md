# Accumulate execution cost across resume segments

Formal evaluation can resume a contiguous prefix of valid research records. A summary that measures only the final process segment would preserve Research Result Data but understate Execution Cost Data, allowing an interrupted run to appear to satisfy the two-hour target unfairly.

Each output directory will therefore maintain an execution checkpoint bound to the exact `formal_run_sha256`. It accumulates measured wall time and setup/warm-up time across process segments and retains the maximum RSS. The evaluator updates it after each durable sample record and when leaving the execution context, including an ordinary interrupt.

## Consequences

Resuming no longer resets the formal performance clock. A checkpoint with a different run identity or RSS unit fails closed. Abrupt process termination can lose at most the unfinished interval after the last durable record; a clean one-shot formal candidate remains the preferred acceptance evidence.
