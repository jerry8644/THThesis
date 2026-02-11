# Phase2D Event-Proxy Benchmark Summary

- anchors: axis:x
- target: magnitude
- min_sep_sec (post-filter): 0.40
- template window: +/-0.50s

Each method/anchor stores `all_results.json` and `best_result.json` under its folder.

| method | anchor | score | corr_mean(real) | ipi_monotonic_ok | corr_mean(shuf_anchor) | corr_mean(shuf_target) | template_rms_mean(real) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hilbert_phase | axis:x | 2.072 | 0.697 | False | 0.129 | -0.117 | 1.047073 |
| hmm_rhythm_states | axis:x | 1.088 | 0.041 | False | 0.063 | 0.015 | 0.443580 |
