# Evaluate three YCRepo-aligned LUT budgets

The model-level SiLU and SwiGLU evaluation compares one Native SwiGLU Baseline with Hermite-LUT configurations at 512, 8,192, and 32,768 intervals. The 512-point run aligns with YCRepo's principal GELU model comparison, 8,192 supplies an intermediate trade-off point, and 32,768 retains the existing high-precision canonical result. Evaluating all three costs additional inference and proof runs but distinguishes a useful budget from an unnecessarily expensive one.
