# Phase 2-C Review (Local)

## What is covered
- Axis vs magnitude comparison (x/y/z vs magnitude).
- Negative controls: shuffled and random peaks (magnitude).
- Decision: kill (axis not consistently better than magnitude).

## Completeness gaps
- Cross-speed stability only uses M1 (no JSD/EMD cross-speed check).
- JSD/EMD within-record stability not reported.
- Autocorrelation stability (optional in protocol) not computed.
- Negative controls are not applied to axis representations.
- No sensitivity analysis for min separation or window length.
- No per-dataset win-rate or dispersion summaries.
- No plots linked for distributions or stability diagnostics.

## Credibility risks
- Without sensitivity, the kill decision might be parameter-specific.
- Controls limited to magnitude reduce strength of inference for axes.
- Lack of distribution-level metrics may hide subtle improvements.

## Recommended additions (local)
1) Add JSD/EMD within-record stability and cross-speed divergence.
2) Add autocorrelation stability (peak-lag variance).
3) Run sensitivity sweep on min separation and window length.
4) Apply negative controls to axis reps as well.
5) Add per-dataset win-rate and effect-size summaries.
6) Link plots for delta-t distributions and stability metrics.
