# Phase3 Independent Evaluation (Speed-Agnostic) -- 2026-02-09

## Why
`phase3_refine_param_sweep_v2` independent eval reported NaN in speed-bucket metrics because public datasets have no speed labels.
This report uses speed-agnostic per-trial metrics to close that gap.

## Trial-level distribution table

| metric | mean | std | p25 | p50 | p75 | n_trials |
|---|---|---|---|---|---|---|
| n_pred | 37.251185 | 4.93065 | 34 | 37 | 40 | 211 |
| hs_mae_sec | 0.076351 | 0.028539 | 0.054315 | 0.08087 | 0.098745 | 211 |
| hs_median_ae_sec | 0.078791 | 0.034894 | 0.05 | 0.08 | 0.1025 | 211 |
| hs_precision | 0.577087 | 0.242778 | 0.391414 | 0.571429 | 0.8 | 211 |
| hs_recall | 0.708897 | 0.265691 | 0.508621 | 0.766667 | 0.962963 | 211 |
| hs_f1 | 0.63434 | 0.251372 | 0.440927 | 0.660194 | 0.869565 | 211 |
| to_mae_sec | 0.060485 | 0.025789 | 0.041669 | 0.056733 | 0.076543 | 194 |
| to_median_ae_sec | 0.058376 | 0.028594 | 0.04 | 0.05 | 0.07375 | 194 |
| to_precision | 0.60698 | 0.245973 | 0.486486 | 0.702703 | 0.771429 | 211 |
| to_recall | 0.770046 | 0.309347 | 0.6 | 0.931034 | 0.96875 | 211 |
| to_f1 | 0.736691 | 0.190917 | 0.661172 | 0.812843 | 0.862069 | 194 |
| best_mae_sec | 0.049449 | 0.01865 | 0.0351 | 0.047727 | 0.061726 | 211 |
| best_median_ae_sec | 0.045569 | 0.021356 | 0.03 | 0.04 | 0.06 | 211 |
| best_precision | 0.646029 | 0.176753 | 0.5306 | 0.641026 | 0.784049 | 211 |
| nearest_gt_mae_sec | 0.401801 | 0.259575 | 0.201493 | 0.370645 | 0.548714 | 211 |
| nearest_gt_median_ae_sec | 0.061114 | 0.033416 | 0.04 | 0.05 | 0.07 | 211 |
| nearest_gt_p90_ae_sec | 1.390052 | 1.148568 | 0.3675 | 1.201 | 2.1255 | 211 |
| nearest_gt_p95_ae_sec | 2.300197 | 1.404958 | 1.221 | 2.332 | 3.3535 | 211 |

## Conclusion
Independent evaluation is reportable without NaN by relying on per-trial distribution metrics rather than speed buckets.
