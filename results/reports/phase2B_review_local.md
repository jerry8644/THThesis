# Phase 2-B Review (Local)

## What is covered
- Polarity variants: positive / negative / both
- Sensitivity: min separation = 0.10 / 0.15 / 0.20
- Decision: overall kill (stable_under_sensitivity = false)

## Completeness gaps
- Cross-speed stability missing: `cross_speed_ratio` is NaN everywhere.
- Only magnitude representation is reported; no axis/plane variants.
- No window-length sensitivity (only min separation varied).
- No distribution-level divergence (JSD/EMD) beyond M2 L1.
- No negative controls (time-shuffle / random peaks) to rule out artifacts.
- No per-dataset dispersion or win-rate analysis; only means are reported.
- No plots linked (histogram overlays, per-speed comparisons).

## Credibility risks
- Results are parameter-sensitive without cross-speed checks.
- Magnitude-only reporting limits generalization to axis-specific signals.
- Lack of negative controls weakens causal interpretation.

## Recommended additions (local)
1) Compute cross-speed ratio (M3) for each setting.
2) Add JSD/EMD for within-record distribution stability.
3) Add peak-rate CV (event density stability) across windows.
4) Add window-length sweep (e.g., 8/10/12s) to test robustness.
5) Add negative controls (time shuffle + random peaks) for at least one baseline.
6) Provide per-dataset win-rate vs baseline (not just mean).
7) Link plots for quick visual inspection.
