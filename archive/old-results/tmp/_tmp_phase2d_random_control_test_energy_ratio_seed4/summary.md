# Phase2D Event-Proxy Benchmark Summary

- anchors: axis:x
- target: magnitude
- min_sep_sec (post-filter): 0.20
- template window: +/-0.40s

Each method/anchor stores `all_results.json` and `best_result.json` under its folder.

| method | anchor | score | corr_mean(real) | ipi_monotonic_ok | corr_mean(shuf_anchor) | corr_mean(shuf_target) | template_rms_mean(real) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| energy_ratio | axis:x | 3.132 | 0.654 | True | nan | nan | 1.146944 |
