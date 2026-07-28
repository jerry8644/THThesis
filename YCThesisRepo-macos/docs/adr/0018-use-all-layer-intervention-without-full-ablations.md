# Use all-layer intervention without full single-layer ablations

The formal comparison replaces exact SiLU with one Hermite-LUT configuration in all 32 LLaMA layers, matching YCRepo's model-level intervention, and records both local error and accumulated drift at each layer. We do not run 32 full-corpus single-layer ablations for each of three budgets because that would multiply the dominant LLaMA evaluation cost by roughly 32 without being required for the paired baseline-versus-patched question. Tiny-model tests still exercise selective layer patching.
