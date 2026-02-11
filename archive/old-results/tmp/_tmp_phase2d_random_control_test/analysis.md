# Phase2D Benchmark: Gate Report

- run_dir: `results/tmp/_tmp_phase2d_random_control_test`
- gate thresholds: corr_mean(real)≥0.50, |corr(control)|≤0.20, RMS ratio≥3.0, IPI monotonic OK

## Ranked summary (pass first, then by score)
| method | anchor | passed | score | corr(real) | ipi_ok | ctrl_corr_max_abs | corr(shuf_anchor) | corr(shuf_target) | rms(real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hilbert_phase | magnitude | FAIL | 2.772 | 0.910 | False | 0.093 | nan | nan | 1.694165 |
- FAIL `hilbert_phase` / `magnitude`: IPI monotonicity failed (slow>normal>fast)

## Next actions (auto-generated)
- `results/tmp/_tmp_phase2d_random_control_test/analysis_todo.json` lists methods that failed the gate and why.
