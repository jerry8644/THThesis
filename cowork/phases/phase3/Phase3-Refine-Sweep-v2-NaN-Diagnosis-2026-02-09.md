# Phase3 refine sweep v2: independent eval NaN diagnosis

## What happened

`results/phase3/phase3_refine_param_sweep_v2/independent_eval.json` reports:
- `eval_total_events = 8992`
- `eval_corr_mean = NaN`
- `eval_ipi_cv_mean = NaN`

## Root cause

This is a metric-definition mismatch, not a no-event failure.

The sweep computes `corr_mean` / `ipi_cv_mean` over speed buckets (`slow/normal/fast`).
For the converted clinical public datasets, `_speed_from_dataset(...)` returns `unknown` for all 211 files, so those buckets are empty and the means become NaN.

## Implication

Pilot sweep selection is still valid; independent eval currently lacks speed-resolved labels required by these two metrics.

## Suggested reporting language

- Report pilot-optimal parameters and pilot metrics as-is.
- For independent eval, report speed-agnostic metrics (event counts, event timing error against gold labels).
- Add a speed mapping layer if speed-aware independent metrics are required.
