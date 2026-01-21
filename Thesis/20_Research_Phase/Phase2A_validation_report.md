# Phase 2-A small-scope validation report

## Selected dataset
- subject: Data 1
- axis: z (Linear Acceleration z)
- min_sep: 0.40 s
- windowing: two non-overlapping 30s windows per speed, chosen by max gait-band energy ratio
- selection rule: evaluated Data 1-3 x min_sep {0.40, 0.45, 0.50}; picked highest mean template similarity with fewest band violations

## Per-window event rates
| speed | window | start (s) | end (s) | event_rate_hz | num_events | gait_band_ratio |
| --- | --- | --- | --- | --- | --- | --- |
| slow | 1 | 0.00 | 30.00 | 3.28 | 98 | 0.56 |
| slow | 2 | 30.00 | 60.00 | 3.47 | 104 | 0.51 |
| normal | 1 | 0.00 | 30.00 | 3.45 | 104 | 0.50 |
| normal | 2 | 30.00 | 60.00 | 3.51 | 106 | 0.47 |
| fast | 1 | 0.00 | 30.00 | 3.80 | 114 | 0.32 |
| fast | 2 | 30.00 | 60.00 | 3.80 | 113 | 0.33 |

## Template similarity (cosine on z-scored templates)
| type | pair | similarity | pass |
| --- | --- | --- | --- |
| within-speed | slow | 0.95 | PASS |
| within-speed | normal | 0.76 | FAIL |
| within-speed | fast | 0.88 | PASS |
| cross-speed | slow-normal | 0.76 | PASS |
| cross-speed | normal-fast | 0.70 | PASS |
| cross-speed | slow-fast | 0.66 | FAIL |

## Event-rate checks
| speed | median_rate_hz | in_band (0.5-3 Hz) | ordering |
| --- | --- | --- | --- |
| slow | 3.37 | FAIL | FAIL |
| normal | 3.48 | FAIL | FAIL |
| fast | 3.80 | FAIL | FAIL |

## Final decision
- PASS/FAIL: FAIL

## Notes
- event proxy: local extrema (both polarities) on raw z-axis, min_sep = 0.40 s
- template window: ±0.5 s around each detected extremum, resampled to 201 points, median template per window
- similarity metric: cosine similarity of z-scored templates
