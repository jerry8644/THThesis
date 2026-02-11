# Phase3 LOSO CV (3-class): CNN vs LogReg

## Setup

- script: `scripts/phase3_placement_cv.py`
- refined run: `results/phase3/phase3_refined_global_20260131_2128__derivative_phase_magnitude`
- classes: `handheld, left_pocket, right_pocket`
- folds: leave-one-session-out (`Data 1`, `Data 2`, `Data 3`)

## Results

| Model | Mean Acc | Std |
|---|---:|---:|
| LogReg (engineered xyz) | 0.9018 | 0.0201 |
| CNN (raw xyz, 2-layer) | 0.9580 | 0.0071 |

Per-fold:
- Data 1: LogReg `0.8739`, CNN `0.9515`
- Data 2: LogReg `0.9208`, CNN `0.9679`
- Data 3: LogReg `0.9106`, CNN `0.9547`

McNemar test (pooled folds):
- b (LogReg wrong, CNN right): `206`
- c (LogReg right, CNN wrong): `49`
- chi2: `95.44`
- p-value: `0.0`

## Conclusion

CNN significantly outperforms LogReg in LOSO CV and shows both higher mean accuracy and better fold stability.
