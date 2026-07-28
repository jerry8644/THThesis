# Preserve the YCRepo stability gate with statistical supplements

Each dataset-and-budget result retains YCRepo's primary inference-stability gate: absolute relative perplexity change must be no greater than 0.1%, and last-token Top-1 agreement must be at least 0.99. We additionally report paired bootstrap 95% confidence intervals and standard LAMBADA last-word accuracy, but these supplements do not replace the inherited pass criteria. This keeps the SiLU/SwiGLU results directly comparable with YCRepo while making uncertainty and task behavior more visible.
