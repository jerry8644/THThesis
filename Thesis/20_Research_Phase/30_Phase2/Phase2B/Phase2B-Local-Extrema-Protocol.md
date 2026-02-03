# Phase 2-B Protocol: Local-Extrema Candidate Definition (Minimal Parameters + Sensitivity)

## Purpose
Define a Phase 2-B experiment that introduces a **minimal, defensible assumption**—using local extrema as candidate events—then evaluates stability with **label-free** metrics only, consistent with Phase 1 constraints.

## Alignment with Phase 1 Assumptions
- **No ground truth alignment or accuracy metrics.**
- **No predefined physiological event definition.** Local extrema are treated as *candidate points only*.
- **Evaluate each assumption independently** against a fixed baseline.
- **Use label-free stability criteria** (temporal regularity, within-record consistency, cross-condition consistency).

## Assumption Under Test (Phase 2-B)
> **Assumption A2-B:** Candidate events can be represented as local extrema in a single selected signal (e.g., axis or magnitude), without further physiological labeling.

This is strictly weaker than defining heel-strike/toe-off; it only asserts that *some* extrema may reflect stable structure.

## Candidate Definition (Minimal Parameters)
**Signal:** one chosen channel (e.g., acceleration magnitude or a single axis), consistent with Phase 2-A findings if available.

**Local-extrema rule (parameter-minimal):**
1. A sample at index *i* is a **local maximum** if `x[i-1] < x[i] > x[i+1]`.
2. A sample at index *i* is a **local minimum** if `x[i-1] > x[i] < x[i+1]`.

**Minimal parameters (baseline):**
- **Extrema type:** maxima-only *or* minima-only (choose one for baseline; the other is sensitivity).
- **Minimum separation (Δt_min):** derived from the data itself via quantile-based filtering of inter-extrema intervals (Phase 1-compatible) rather than a fixed physiological threshold.

**No amplitude threshold** is applied in the baseline.

## Baseline Condition
Use the **raw local extrema** (as defined above) without additional filtering, then apply the **self-derived Δt_min filter** using the within-record interval distribution:
- Compute all inter-extrema intervals.
- Set Δt_min to a low quantile (e.g., 5–10th percentile) of the interval distribution for that record.
- Remove extrema separated by less than Δt_min (keep earlier or higher-magnitude point, define rule once and keep fixed).

This preserves the Phase 1 principle of avoiding external timing assumptions.

## Sensitivity Check (Minimal, Structured)
Evaluate robustness by varying **only one factor at a time**, keeping baseline otherwise fixed.

1. **Extrema type sensitivity**
   - Compare maxima-only vs minima-only.

2. **Δt_min quantile sensitivity**
   - Compare q = 0.05 vs q = 0.10 vs q = 0.20.

3. **Optional smoothing sensitivity (if needed)**
   - Apply a minimal moving average (e.g., 3–5 samples) *only as a sensitivity check*, not baseline.
   - Report whether smoothing materially changes stability metrics.

No other parameters are introduced.

## Evaluation Metrics (Label-Free)
Use the Phase 2 allowed criteria:
- **Temporal regularity:** coefficient of variation (CV) of inter-extrema intervals.
- **Within-record consistency:** similarity of interval distributions across fixed-length segments (e.g., Jensen–Shannon divergence or Wasserstein distance).
- **Cross-condition consistency:** relative variability of CV across slow/normal/fast conditions.

## Procedure (Execution Plan)
1. **Select datasets** used in Phase 1 (slow/normal/fast walking; static as null).
2. **Extract candidate extrema** using baseline definition.
3. **Apply Δt_min filtering** (quantile-based per record).
4. **Compute stability metrics** for each record and condition.
5. **Run sensitivity checks** (extrema type, Δt_min quantile, optional smoothing).
6. **Compare against Phase 1 baseline** (Phase 1 event-proxy metrics) to determine whether this minimal assumption improves stability without introducing ground truth.

## Outputs / Artifacts
For each dataset + condition + variant:
- Interval distribution plot.
- Interval time series plot.
- Summary table of metrics (CV, segment divergence, cross-condition variability).

Store under: `THThesis/results/phase2b_local_extrema/...`

## Phase 2-B working log (Phase 2-B completeness run)
This log captures the executed Phase 2-B completeness run in full detail (setup, parameters, metrics, sensitivity, controls, and decision rationale).

### Experiment setup
- **Execution script:** `scripts/phase2b_completeness_run.py`.
- **Data source:** `data/raw/**/Raw Data.csv` (all available walking datasets in slow/normal/fast conditions, plus static).
- **Representation:** acceleration **magnitude** only (Phase 2-A axis selection not yet finalized).
- **Candidate definition:** local extrema using polarity ∈ {positive, negative, both} with a fixed minimum separation (Δt_min) per sweep setting.
- **Segmentation:** fixed-length windows per record to compute within-record distribution divergence.

### Parameter sweep
- **Polarity:** positive, negative, both.
- **Minimum separation (Δt_min):** 0.10 s, 0.15 s, 0.20 s.
- **Segment length:** 8 s, 10 s, 12 s.
- **Total settings:** 3 × 3 × 3 = 27 configurations (magnitude-only).

### Metrics recorded
- **Temporal regularity (M1):** inter-extrema interval CV (m1_cv), plus IQR/median (m1_iqr/median).
- **Within-record consistency (M2):** L1 distance between segment interval distributions (m2_within_record_l1), plus mean/median JSD between segment histograms (m2_jsd_mean, m2_jsd_median).
- **Rate stability:** peak-rate CV across segments (peak_rate_cv).
- **Cross-speed consistency (M3):** cross-speed ratio of M1 CV.

### Key results (magnitude-only)
**Averaged across segment lengths (mean metrics):**

| Polarity | Min Sep | m1_cv | m1_iqr/median | m2_within_record_l1 | m2_jsd_mean | Cross-speed ratio |
| --- | --- | --- | --- | --- | --- | --- |
| both | 0.10 | 0.515 | 0.804 | 0.139 | 0.007 | 0.707 |
| both | 0.15 | 0.503 | 0.803 | 0.209 | 0.013 | 1.115 |
| both | 0.20 | 0.511 | 0.834 | 0.278 | 0.023 | 0.523 |
| negative | 0.10 | 0.291 | 0.443 | 0.234 | 0.016 | 0.785 |
| negative | 0.15 | 0.254 | 0.417 | 0.322 | 0.029 | 0.732 |
| negative | 0.20 | 0.240 | 0.373 | 0.417 | 0.048 | 2.423 |
| positive | 0.10 | 0.320 | 0.472 | 0.281 | 0.022 | 4.309 |
| positive | 0.15 | 0.269 | 0.417 | 0.350 | 0.036 | 0.713 |
| positive | 0.20 | 0.256 | 0.382 | 0.428 | 0.050 | 1.710 |

**Baseline snapshot (both_sep0.15_seg10):** m1_cv 0.503, m1_iqr/median 0.803, m2_within_record_l1 0.203, m2_jsd_mean 0.0119, cross_speed_ratio 1.115.

**Overall ranges across settings (magnitude-only):** m1_cv 0.240–0.515, m1_iqr/median 0.373–0.834, m2_within_record_l1 0.119–0.485, m2_jsd_mean 0.0055–0.062, cross_speed_ratio 0.523–4.309.

### Sensitivity findings
- **Min-separation sensitivity:** larger Δt_min reduces m1_cv for polarity-specific extrema but inflates within-record divergence (m2_within_record_l1) and destabilizes cross-speed ratio in some settings (e.g., negative_sep0.20, positive_sep0.10).
- **Polarity sensitivity:** negative polarity yields the lowest m1_cv values but shows high within-record divergence at larger separations; positive polarity exhibits large cross-speed ratio spikes at smaller separations (0.10 s).
- **Segment length sensitivity:** across 8/10/12 s windows, m2 metrics shift by ~0.05–0.12 L1 in multiple settings, reinforcing that within-record stability is sensitive to segmentation choices.

### Negative controls (baseline setting: both_sep0.15_seg10)
Controls were generated with the same candidate rule but perturbed signals:
- **Shuffled within 10 s windows:** mean m1_cv 0.562, m1_iqr/median 0.975, m2_within_record_l1 0.236, m2_jsd_mean 0.014, peak_rate_cv 0.024.
- **Randomized peak placement (matched counts):** mean m1_cv 1.069, m1_iqr/median 1.567, m2_within_record_l1 0.278, m2_jsd_mean 0.028, peak_rate_cv 0.026.

These controls degrade temporal regularity substantially relative to real data, supporting the validity of the stability metrics while not resolving parameter sensitivity.

### Decision rationale (Phase 2-B)
The Phase 2-B completeness run demonstrates that local-extrema candidates can yield better-than-random temporal structure, but **no single polarity/min-separation setting dominates across temporal regularity, within-record consistency, and cross-speed stability simultaneously**. Parameter sensitivity remains material, so Phase 2-B remains **provisional** until an axis representation (from Phase 2-A) and a defensible single operating point are justified.

## Latest completeness run summary (magnitude-only)
Source: `/Users/jerry/Desktop/THThesis/results/phase2/phase2B_completeness/phase2B_completeness_summary.json` (27 runs: polarity ∈ {both, positive, negative}, min separation ∈ {0.10, 0.15, 0.20}, window ∈ {8, 10, 12} seconds).

**Averaged across window sizes (mean metrics):**

| Polarity | Min Sep | m1_cv | m1_iqr/median | m2_within_record_l1 | m2_jsd_mean | Cross-speed ratio |
| --- | --- | --- | --- | --- | --- | --- |
| both | 0.10 | 0.515 | 0.804 | 0.139 | 0.007 | 0.707 |
| both | 0.15 | 0.503 | 0.803 | 0.209 | 0.013 | 1.115 |
| both | 0.20 | 0.511 | 0.834 | 0.278 | 0.023 | 0.523 |
| negative | 0.10 | 0.291 | 0.443 | 0.234 | 0.016 | 0.785 |
| negative | 0.15 | 0.254 | 0.417 | 0.322 | 0.029 | 0.732 |
| negative | 0.20 | 0.240 | 0.373 | 0.417 | 0.048 | 2.423 |
| positive | 0.10 | 0.320 | 0.472 | 0.281 | 0.022 | 4.309 |
| positive | 0.15 | 0.269 | 0.417 | 0.350 | 0.036 | 0.713 |
| positive | 0.20 | 0.256 | 0.382 | 0.428 | 0.050 | 1.710 |

**Baseline snapshot (both_sep0.15_seg10):** m1_cv 0.503, m1_iqr/median 0.803, m2_within_record_l1 0.203, m2_jsd_mean 0.0119, cross_speed_ratio 1.115.

**Overall ranges across settings (magnitude-only):** m1_cv 0.240-0.515, m1_iqr/median 0.373-0.834, m2_within_record_l1 0.119-0.485, m2_jsd_mean 0.0055-0.062, cross_speed_ratio 0.523-4.309.

**Control summaries (both_sep0.15_seg10):** `/Users/jerry/Desktop/THThesis/results/phase2/phase2B_completeness/phase2B_completeness_controls.json`
- **Shuffled** mean metrics: m1_cv 0.562, m1_iqr/median 0.975, m2_within_record_l1 0.236, m2_jsd_mean 0.014, peak_rate_cv 0.024.
- **Randomized** mean metrics: m1_cv 1.069, m1_iqr/median 1.567, m2_within_record_l1 0.278, m2_jsd_mean 0.028, peak_rate_cv 0.026.

**Interpretation:**
- Smaller min-separation (0.10) keeps within-record divergence lower, while larger min-separation reduces m1_cv but inflates m2 divergence and often destabilizes cross-speed ratios (notably positive_sep0.10 and negative_sep0.20).
- With magnitude-only runs, there is no evidence of a single polarity/min-separation setting that dominates across temporal regularity, within-record consistency, and cross-speed stability simultaneously.

## Success / Stop Criteria
- **Proceed** if stability metrics improve relative to Phase 1 baseline *and* improvements are robust to sensitivity checks.
- **Stop** if improvements are inconsistent across conditions or highly sensitive to small parameter changes.

## Risk Notes
- Local extrema may overfit noise without smoothing; this is why smoothing is *optional* and only used for sensitivity.
- Quantile-based Δt_min could mask true multimodality; report full interval distributions alongside summary metrics.

## Decision update
Based on the current completeness run, the phase remains **provisional**: results are sensitive to min-separation choices and the magnitude-only setting does not provide a stable winner across all metrics. Additional representation comparisons (using the Phase 2-A axis decision, if justified) are required before advancing to Phase 2-C.
