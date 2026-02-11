# Phase2D Decision Thresholds and Conservative Statistics — Justification

This note documents **why** Phase2D uses correlation thresholds and conservative tail statistics (P99/P05) for null calibration, and **how** to set them in a defensible, data-driven way when fixed literature cutoffs are not appropriate.

## 1) Why correlation is a primary gate (and what magnitude means)
**What correlation measures:** correlation captures the **shape agreement** between event-aligned templates across conditions (e.g., speed bins). It is scale-free and is the standard “similarity” statistic for template matching and pattern alignment.

**Interpretation norms:** while correlation cutoffs are application-dependent, there is a widely cited interpretation scale (negligible/weak/moderate/strong) used in biomedical and behavioral research. For example, Schober et al. classify |r| ≈ 0.40–0.69 as “moderate,” and ≥0.70 as “strong.” This provides a **non-arbitrary** reference point for what constitutes a practically meaningful similarity, even when the exact cutoff must be tuned to the dataset and task.【https://doi.org/10.1007/s11136-018-2010-3】

**Phase2D rationale:** We treat “moderate+ correlation” as a **minimum practical-similarity zone** and then **require that the observed correlations exceed a null-calibrated threshold** (see Section 2) so we do not accept proxies whose correlation could plausibly arise from random events.

## 2) Why use P99/P05 from a null distribution (instead of a single shuffle)
**Key issue:** periodic or quasi-periodic signals can produce *illusory* template similarity under random event alignment. A single shuffle is unstable; a distribution of null outcomes provides robust calibration.

**Resampling logic:** building a null distribution using many random seeds is a standard resampling practice to estimate the range of outcomes expected “by chance.” Resampling-based calibration (bootstrap/permutation) is a common, defensible way to characterize variability and tail risk in statistics when analytic nulls are unavailable.【https://doi.org/10.1201/9780429246593】

**Tail percentiles (P99/P05):**
- **P99 of null correlation** answers: *“In the worst 1% of random seeds, how large can correlation look?”* This guards against false acceptance caused by rare but plausible null alignments.
- **P05 of RMS ratio** answers: *“In the worst 5% of cases, how strong is the real template compared to random?”* This is a conservative effect-size check.

Percentiles are a standard summary of distribution tails and are widely used in statistical practice for robust thresholding (especially when distributions are non-Gaussian).【https://www.itl.nist.gov/div898/handbook/】

**Phase2D rationale:** using **P99/P05** is intentionally conservative because the cost of **false positives** (accepting a spurious proxy that later collapses in Phase3) is higher than the cost of **false negatives** (discarding a candidate that might have worked). This is an engineering decision to prioritize reliability over recall.

## 3) Why use RMS ratio as an effect-size gate
**Definition:** RMS (root-mean-square) summarizes signal energy. The ratio of RMS(“real-aligned template”) to RMS(“null-aligned template”) is a simple, interpretable **effect-size proxy** that parallels signal-to-noise reasoning in engineering.

**Engineering norm:** signal-to-noise ratio is commonly defined using RMS (or power) measures, and RMS-based ratios are standard for quantifying signal dominance over noise or baseline variability.【https://doi.org/10.1002/9781118032428】

**Phase2D rationale:** even if correlation is moderate, a proxy that only slightly exceeds null energy is fragile. By demanding a **conservative lower-tail RMS ratio** (P05), we verify that the proxy’s template is not just “similar” but also **substantively stronger** than what random alignment produces.

## 4) Data-driven calibration protocol (recommended when fixed cutoffs are unjustified)
When strict literature thresholds do not exist for this task, we should **calibrate thresholds directly from the null distribution**, rather than hard-coding constants.

**Protocol:**
1) **Generate null distributions** for each proxy and each dataset using multiple random seeds (and/or shuffles):
   - `corr_random_abs`: correlation between random-aligned templates.
   - `rms_ratio`: RMS(real template) / RMS(random template).
2) **Compute tail thresholds**:
   - `corr_random_abs_p99` = 99th percentile of `corr_random_abs`.
   - `rms_ratio_p05` = 5th percentile of `rms_ratio`.
3) **Define acceptance rules** (defensible and falsifiable):
   - **Correlation gate:** require `corr_real` to exceed `corr_random_abs_p99` **and** meet a practical-similarity floor (e.g., “moderate” |r| zone as a sanity check, not a strict constant).【https://doi.org/10.1007/s11136-018-2010-3】
   - **Effect-size gate:** require `rms_ratio_p05` > 1 (real template energy exceeds null energy even in the conservative tail).
4) **Stability checks:** verify that these thresholds are stable across seeds and datasets; if not, increase seed count or adjust windowing to reduce estimation variance (a standard resampling best practice).【https://doi.org/10.1201/9780429246593】

**Why this is defensible:** the thresholds are not arbitrary—they are **anchored to the empirical null**. This matches accepted statistical practice for resampling-based inference and tail-risk control, while remaining transparent and reproducible.【https://doi.org/10.1201/9780429246593】【https://www.itl.nist.gov/div898/handbook/】

## 5) Summary (decision rationale in one paragraph)
Phase2D uses correlation as a shape-similarity gate because it is a scale-free measure with established interpretation bands; we then require that observed correlations exceed the **P99 null tail** to avoid accepting proxies that could arise from chance alignment. We use **P05 RMS ratio** as a conservative effect-size gate because RMS-based ratios are standard in signal processing for quantifying dominance over noise. Where fixed cutoffs are not defensible, we **calibrate thresholds from null distributions** via resampling, which is a standard statistical practice for empirical null inference and tail-risk control.【https://doi.org/10.1007/s11136-018-2010-3】【https://doi.org/10.1201/9780429246593】【https://www.itl.nist.gov/div898/handbook/】【https://doi.org/10.1002/9781118032428】
