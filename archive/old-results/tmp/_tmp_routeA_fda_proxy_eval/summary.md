# RouteA FDA sample — Proxy vs Walkway HS/TO alignment

- parsed_dir: `results/tmp/_tmp_routeA_fda_parse`
- tol_sec: `0.08`
- merge_tol_sec (L/R union): `0.05`

## Summary (across trials; error stats are median-of-trial)

| proxy | label | trials | f1_mean | median_abs_median (s) | p95_abs_median (s) | mean_signed_mean (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| derivative_phase_magnitude | HS | 4 | 0.150 | 0.034 | 0.077 | -0.008 |
| derivative_phase_magnitude | TO | 4 | 0.187 | 0.039 | 0.078 | -0.001 |
| emd_zero_crossing_magnitude | HS | 4 | 0.142 | 0.049 | 0.078 | 0.007 |
| emd_zero_crossing_magnitude | TO | 4 | 0.172 | 0.035 | 0.078 | -0.003 |

## Files
- `results/tmp/_tmp_routeA_fda_proxy_eval/per_trial_metrics.csv`
- `results/tmp/_tmp_routeA_fda_proxy_eval/summary_table.csv`
