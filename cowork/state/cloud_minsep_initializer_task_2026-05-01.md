# Cloud Handoff: Minimal min_sep_sec Initializer Experiment

## Background

The current F0 event-score route uses:

```text
X[1:T]
-> shared backbone
-> Z[1:T]
-> target-adapted IC event-score head
-> p_IC[1:T]
-> peak decoder
-> IC/HS timing
```

The decoder currently has three relevant parameters:

```text
label_tol_sec
peak_threshold
min_sep_sec
```

For this task, keep these fixed:

```text
label_tol_sec = 0.05
peak_threshold = 0.57
```

Only study how to initialize:

```text
min_sep_sec
```

The previous compact learned initializer worked better than fixed `min_sep_sec`, but it used too many features and was hard to explain. The goal now is to test whether a smaller, cleaner feature set can preserve the benefit.

## Main Question

Can we replace the current compact learned initializer with a minimal, thesis-defensible regression initializer that uses only a few directly relevant support statistics?

The method should answer:

```text
Given target support gait timing and event-score peak spacing,
what min_sep_sec should the peak decoder use before query evaluation?
```

## Current Reference Results

Previous compact learned initializer summary:

```text
results/fda_experiments/event_score_learned_minsep_initializer_compact_multiseed_20260501/multiseed_summary.md
```

Key result versus fixed `min_sep_sec = 0.34`:

```text
learned_ridge_initializer:
  mean delta F1 = +0.0024
  delta precision = +0.0072
  delta recall = -0.0068
  delta MAE sec = -0.0001
  delta count error = -0.87
  F1 wins = 29/36
  count wins = 36/36
  mean min_sep = 0.3821
```

Interpretation: it mainly reduces duplicate / over-counted peaks. The improvement is small in F1 but consistent, especially for count error.

## Files to Use

Primary runner:

```text
code/scripts/run_fda_event_score_learned_minsep_initializer.py
```

Relevant existing outputs:

```text
results/fda_experiments/event_score_learned_minsep_initializer_compact_multiseed_20260501/
results/fda_experiments/event_score_init_strategy_multiseed_20260501/
```

## Required Code Change

Add a new feature set option to:

```text
--feature-set
```

Suggested name:

```text
minimal5
```

Use only these five features:

```text
support_median_delta_ic_sec
support_iqr_delta_ic_sec
peaks_per_ref_event
duplicate_dist_p90
adjacent_rep_dist_p10
```

Reasoning:

- `support_median_delta_ic_sec`: typical IC-to-IC interval.
- `support_iqr_delta_ic_sec`: variability of IC intervals.
- `peaks_per_ref_event`: whether the event-score head tends to produce multiple peaks per true IC.
- `duplicate_dist_p90`: spacing among duplicate peaks near the same IC.
- `adjacent_rep_dist_p10`: lower-bound spacing between peaks representing adjacent ICs.

Avoid using these in the minimal version:

```text
hand_p05_min_sep
peak_boundary_min_sep
placement_back_frac
placement_thigh_frac
task_curve_frac
task_straight_frac
```

Rationale: these make the method look like a hand-crafted rule or like a placement-specific shortcut. The minimal version should be explainable from the decoder's actual problem: separating duplicate peaks from true adjacent IC events.

## Experiment to Run

Run the same RQ3 scenario set and the same seeds as the compact experiment:

```text
20260501
20260502
20260503
```

Use the same training/evaluation scale as the compact multiseed run:

```bash
.venv/bin/python code/scripts/run_fda_event_score_learned_minsep_initializer.py \
  --output-dir results/fda_experiments/event_score_learned_minsep_initializer_minimal5_20260501 \
  --scenario-filter 'rq3_*' \
  --meta-episodes-per-scenario 2 \
  --feature-set minimal5 \
  --ridge-alpha 100 \
  --epochs 40 \
  --adapt-epochs 40 \
  --max-train-samples 80000 \
  --max-support-samples 50000 \
  --max-source-train-records 48 \
  --meta-query-records 16 \
  --meta-support-records 8 \
  --max-oracle-candidates 32 \
  --seed 20260501
```

Repeat for seeds `20260502` and `20260503`, then aggregate the same way the compact multiseed summary was aggregated.

If there is no existing aggregation helper, reproduce the current compact summary format manually using the generated CSVs.

## Required Comparison

Compare at least these variants:

```text
fixed_min_sep
hand_p05_rule
learned_ridge_initializer with compact features
learned_ridge_initializer with minimal5 features
```

Main criteria:

```text
event F1
precision
recall
timing MAE sec
count error per record
F1 wins / cases
count wins / cases
predicted min_sep distribution
```

## Decision Rule

If `minimal5` is close to compact learned initializer, prefer `minimal5`.

Use this interpretation:

```text
minimal5 is preferred if:
  1. mean delta F1 remains positive or nearly neutral,
  2. count error still improves over fixed_min_sep,
  3. F1 wins remain clearly above random chance,
  4. predicted min_sep values stay within a stable and physiologically plausible range,
  5. the method is easier to explain than compact features.
```

If `minimal5` performs clearly worse, keep compact as the provisional method, but report that a minimal decoder-specific feature set was tested and was insufficient.

## Explanation Needed for Jerry

Write the final explanation in Chinese, clearly answering:

1. 問題是什麼？
2. 你改了什麼？
3. 結果是什麼？
4. 這代表什麼？
5. 下一步怎麼做？

Avoid only reporting numbers. Explain whether the minimal feature set is enough to justify the method.

## Important Protocol Guardrails

- Target query/test must not be used to tune `min_sep_sec`.
- Target support can be used to compute support statistics.
- Source query can be used only during source-episode meta-training to define the oracle `min_sep_sec`.
- Keep `label_tol_sec = 0.05` and `peak_threshold = 0.57` fixed in this task.
- This experiment currently uses true support IC labels. Later pseudo-IC support labels must be tested separately.

