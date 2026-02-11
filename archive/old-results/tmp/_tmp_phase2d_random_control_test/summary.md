# Phase2D Event-Proxy Benchmark Summary

- anchors: magnitude
- target: magnitude
- min_sep_sec (post-filter): 0.30
- template window: +/-0.30s

Each method/anchor stores `all_results.json` and `best_result.json` under its folder.

| method | anchor | score | corr_mean(real) | ipi_monotonic_ok | corr_mean(shuf_anchor) | corr_mean(shuf_target) | template_rms_mean(real) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hilbert_phase | magnitude | 2.772 | 0.910 | False | nan | nan | 1.694165 |
