# RouteA FDA sample — Proxy vs Walkway HS/TO alignment

- parsed_dir: `results/tmp/_tmp_routeA_fda_parse`
- tol_sec: `0.08`
- merge_tol_sec (L/R union): `0.05`
- derivative min_sep: `0.4`
- emd min_sep: `0.4`

## Summary (across trials; error stats are median-of-trial)

| proxy | label | trials | f1_mean | median_abs_median (s) | p95_abs_median (s) | mean_signed_mean (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| derivative_phase_magnitude | HS | 4 | 0.145 | 0.040 | 0.077 | -0.004 |
| derivative_phase_magnitude | TO | 4 | 0.193 | 0.039 | 0.078 | -0.002 |
| emd_zero_crossing_magnitude | HS | 4 | 0.147 | 0.042 | 0.073 | 0.011 |
| emd_zero_crossing_magnitude | TO | 4 | 0.182 | 0.037 | 0.078 | -0.003 |

## Files
- `results/tmp/_tmp_routeA_fda_proxy_eval_minsep0.40/per_trial_metrics.csv`
- `results/tmp/_tmp_routeA_fda_proxy_eval_minsep0.40/summary_table.csv`
