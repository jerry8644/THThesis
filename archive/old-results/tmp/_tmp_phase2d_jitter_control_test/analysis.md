# Phase2D Benchmark: Gate Report

- run_dir: `results/tmp/_tmp_phase2d_jitter_control_test`
- gate thresholds: corr_mean(real)≥0.50, |corr(control)|≤0.20, RMS ratio≥3.0, IPI monotonic OK

## Ranked summary (pass first, then by score)
| method | anchor | passed | score | corr(real) | ipi_ok | ctrl_corr_max_abs | corr(shuf_anchor) | corr(shuf_target) | rms(real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hilbert_phase | magnitude | FAIL | 2.580 | 0.919 | False | 0.259 | nan | nan | 1.751165 |
- FAIL `hilbert_phase` / `magnitude`: IPI monotonicity failed (slow>normal>fast); control corr too high (>0.20): jittered_events

## Next actions (auto-generated)
- `results/tmp/_tmp_phase2d_jitter_control_test/analysis_todo.json` lists methods that failed the gate and why.
