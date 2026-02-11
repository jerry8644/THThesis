# Phase3 placement switch detector — false positive check on real recordings

These recordings should each contain a single placement. Any detected switch is a false positive.

- step_predictions: `/Users/jerry/Desktop/THThesis/results/phase3/phase3_placement_classifier_20260128_153631_xyz/test_step_predictions.csv`

## Detector config
- window_steps: `15`
- confirm_steps: `5`
- margin: `0.35`
- init_steps: `20`

## Summary
- n_recordings: `9`
- n_false_positive_switches: `1`
- false_positive_rate: `0.1111111111111111`

## Artifacts
- per-recording: `results/tmp/_tmp_switch_fp_grid/m0.35_c5_w15/switch_false_positive_by_recording.csv`
- grouped: `results/tmp/_tmp_switch_fp_grid/m0.35_c5_w15/switch_false_positive_by_group.csv`
- result: `results/tmp/_tmp_switch_fp_grid/m0.35_c5_w15/result.json`

