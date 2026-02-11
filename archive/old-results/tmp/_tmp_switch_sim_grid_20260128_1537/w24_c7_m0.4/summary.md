# Phase3 placement switch simulation (synthetic)

This is a quick synthetic test: we concatenate step sequences from two placements and see if a simple hysteresis rule detects the change.

- step_predictions: `/Users/jerry/Desktop/THThesis/results/phase3/phase3_placement_classifier_20260128_153631_xyz/test_step_predictions.csv`
- placements: `handheld, left_pocket, right_pocket`
- speeds: `fast, normal, slow`

## Detector config
- window_steps: `24`
- confirm_steps: `7`
- margin: `0.4`
- steps_per_side: `80`

## Summary
- n_streams: `18`
- n_detected: `12`
- delay_mean_steps (finite only): `18.166666666666668`
- delay_p50_steps: `18.5`
- delay_p90_steps: `27.6`

## Artifacts
- switch_sim_results: `results/tmp/_tmp_switch_sim_grid_20260128_1537/w24_c7_m0.4/switch_sim_results.csv`
- result: `results/tmp/_tmp_switch_sim_grid_20260128_1537/w24_c7_m0.4/result.json`

