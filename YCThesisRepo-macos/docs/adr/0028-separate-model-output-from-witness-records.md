# Separate model output from witness records

Model evaluation and witness generation will share one circuit-faithful fixed-point arithmetic core but expose distinct outputs: the model path receives only a Model Activation Value, while the witness path receives a complete Witness Evaluation Record. Distinct names and types prevent model-only output from being used as witness evidence, while avoiding the large cost of materializing integer outputs and remainders that full-model evaluation never consumes.

## Consequences

Witness generation retains its complete integer and remainder data without semantic change. The model-only path is eligible for formal use only after it passes Research Result Invariance; any divergence falls back to the existing complete evaluation path.
