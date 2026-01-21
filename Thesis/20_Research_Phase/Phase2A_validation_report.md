# Phase 2-A small-scope validation report

## Selected dataset
- subject: Data 3
- axis: z (Linear Acceleration z)
- min_sep: 0.40 s
- polarity: negative
- windowing: two non-overlapping 30s windows per speed, chosen by max gait-band energy ratio
- selection rule: evaluated Data 1-3 x min_sep {0.40, 0.45, 0.50} x polarity {positive, negative, both}; picked highest template similarity with in-band rates and monotonic ordering

## Per-window event rates
| speed | window | start (s) | end (s) | event_rate_hz | num_events | gait_band_ratio |
| --- | --- | --- | --- | --- | --- | --- |
| slow | 1 | -0.00 | 30.00 | 1.61 | 49 | 0.28 |
| slow | 2 | 30.00 | 60.00 | 1.66 | 50 | 0.27 |
| normal | 1 | -0.00 | 30.00 | 1.84 | 56 | 0.37 |
| normal | 2 | 30.00 | 60.00 | 1.80 | 55 | 0.33 |
| fast | 1 | 0.00 | 30.00 | 1.98 | 60 | 0.31 |
| fast | 2 | 5.00 | 35.00 | 2.01 | 60 | 0.34 |

## Template similarity (cosine on z-scored templates)
| type | pair | similarity | pass |
| --- | --- | --- | --- |
| within-speed | slow | 0.98 | PASS |
| within-speed | normal | 0.96 | PASS |
| within-speed | fast | 0.99 | PASS |
| cross-speed | slow-normal | 0.92 | PASS |
| cross-speed | normal-fast | 0.93 | PASS |
| cross-speed | slow-fast | 0.82 | PASS |

## Event-rate checks
| speed | median_rate_hz | in_band (0.5-3 Hz) | ordering |
| --- | --- | --- | --- |
| slow | 1.63 | PASS | PASS |
| normal | 1.82 | PASS | PASS |
| fast | 2.00 | PASS | PASS |

## Final decision
- PASS/FAIL: FAIL

## Notes
- event proxy: local extrema (negative polarity) on raw z-axis, min_sep = 0.40 s
- template window: ±0.5 s around each detected extremum, resampled to 201 points, median template per window
- similarity metric: cosine similarity of z-scored templates