# Optimize exact CPU kernels before MLX

The evaluation will first keep PyTorch/MPS for LLaMA execution and use Deterministic Exact-Kernel Optimization for the CPU `__int128` Hermite path. MLX or a custom Metal kernel will be reconsidered only if this lower-risk approach cannot meet the agreed turnaround targets, because the formal path requires exact fixed-point semantics that MLX does not directly express with a 128-bit integer dtype.

## Considered Options

- Deterministic CPU parallelism preserves the existing circuit-faithful arithmetic and has already shown bit-identical Hermite outputs with substantial measured speedup.
- An MLX or Metal implementation could reduce device-boundary overhead, but it would require new multi-precision arithmetic and a larger equivalence-validation surface.

## Consequences

The first optimization must preserve Research Result Invariance and may change only Execution Cost Data. GPU-specific activation kernels remain a later escalation rather than the initial implementation.
