# Phase3 Task 7: Real mid-walk placement switch results

## Data and pipeline

- recordings: 4 switch scenarios
  - right_pocket -> handheld
  - handheld -> right_pocket
  - right_pocket -> bag
  - bag -> handheld
- switch-only refine: `results/phase3/phase3_refined_switch_only`
- step predictions (4-class LogReg model): `results/phase3/phase3_placement_switch_real_v2/switch_step_predictions.csv`
- detector output: `results/phase3/phase3_switch_real_eval_v2`
- story table: `results/phase3/phase3_placement_switch_real_story.md`

## Detector setting

- window_steps: `12`
- confirm_steps: `5`
- margin: `0.25`
- init_steps: `20`

## Outcomes vs manual expected switch time

- switch detected: `4/4`
- correct switch direction: `4/4`
- within +/-8 sec of expected timestamp: `0/4`
- mean absolute timing error: `13.93 sec`

## Interpretation

The pipeline reliably detects that a switch happened and the target placement direction, but detection is consistently delayed in these real transition recordings.
