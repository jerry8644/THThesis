# Phase3 Placement 4-class Comparison (LogReg vs CNN)

## Setup

- refined run: `results/phase3/phase3_refined_global_20260131_2128__derivative_phase_magnitude`
- classes: `bag, handheld, left_pocket, right_pocket`
- split: Data1+Data2 train, Data3 holdout test

## Models compared

- LogReg: engineered xyz features (`results/phase3/phase3_placement_logreg_eng_4class`)
- CNN v2: 2-layer raw xyz + dropout (`results/phase3/phase3_placement_cnn_4class_v2`)

## Headline metrics

| Model | Train acc | Test acc |
|---|---:|---:|
| LogReg (engineered xyz) | 0.9224 | 0.8681 |
| CNN v2 (raw xyz, 2-layer) | 0.9477 | 0.8875 |

Absolute test-accuracy gain of CNN v2 over LogReg: **+1.94 percentage points**.

## Confusion-level observations

- CNN v2 improves pocket discrimination strongly:
  - true left_pocket -> pred right_pocket: `28 -> 6`
  - true right_pocket -> pred left_pocket: `34 -> 7`
- LogReg is cleaner on handheld/bag boundary:
  - true handheld -> pred bag: `6` (LogReg) vs `22` (CNN)

## Interpretation

- Deep CNN captures richer raw-window structure and improves overall 4-class accuracy.
- Remaining weakness is bag-handheld confusion, likely tied to bag motion variability and coupling noise.
