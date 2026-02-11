# Phase3 placement switch simulation (synthetic)

This is a quick synthetic test: we concatenate step sequences from two placements and see if a simple hysteresis rule detects the change.

- step_predictions: `/Users/jerry/Desktop/THThesis/results/phase3/phase3_placement_classifier_20260128_153631_xyz/test_step_predictions.csv`
- placements: `handheld, left_pocket, right_pocket`
- speeds: `fast, normal, slow`

## Detector config
- window_steps: `24`
- confirm_steps: `7`
- margin: `0.2`
- steps_per_side: `80`

## Summary
- n_streams: `18`
- n_detected: `12`
- delay_mean_steps (finite only): `14.166666666666666`
- delay_p50_steps: `15.0`
- delay_p90_steps: `21.5`

## Artifacts
- switch_sim_results: `results/tmp/_tmp_switch_sim_grid_20260128_1537/w24_c7_m0.2/switch_sim_results.csv`
- result: `results/tmp/_tmp_switch_sim_grid_20260128_1537/w24_c7_m0.2/result.json`

