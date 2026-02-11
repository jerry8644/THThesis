# Phase 2-B / Phase 2-C review (local extrema + stability)

## Scope and evidence reviewed
- Phase 2-B local extrema summary tables and decision JSON for polarity/min-separation sweeps (primary evidence).【F:results/phase2B_local_extrema/phase2B_local_extrema_summary.csv†L1-L37】【F:results/phase2B_local_extrema/phase2b_local_extrema_summary.json†L1-L204】
- Phase 2-C stability metrics and decision summary (primary evidence).【F:results/phase2C_stability/phase2C_stability_metrics.csv†L1-L112】【F:results/phase2C_stability/phase2C_stability_summary.md†L1-L9】

## Phase 2-B (local extrema) – completeness & credibility
### What the results show
- The sensitivity sweep across min-separation values (0.10/0.15/0.20) shows sizeable changes in m1_cv and m2_within_record_l1 across polarity settings; cross-speed CVs are modest but not zero, with larger cross-speed variance for some axis/polarity combinations (e.g., negative z, both y/z).【F:results/phase2B_local_extrema/phase2B_local_extrema_summary.csv†L1-L37】
- The decision JSON marks all polarities (positive/negative/both) as “kill,” citing unstable sensitivity (relative changes in m1_cv and m2_within_record_l1) and failed cross-speed checks (cross_speed_ratio NaN).【F:results/phase2B_local_extrema/phase2b_local_extrema_summary.json†L1-L204】

### Weak points / missing analyses
1. **Cross-speed ratio is NaN everywhere.** This prevents a direct cross-speed stability check from being meaningful and undermines the “cross_speed_ok” criterion. The summary uses NaN yet still concludes “cross_speed_ok=false,” which is not fully justified without diagnosing why the ratio is NaN (e.g., zero denominators, missing speeds).【F:results/phase2B_local_extrema/phase2b_local_extrema_summary.json†L1-L204】
2. **No explicit negative controls for local extrema.** Unlike Phase 2-C, there are no shuffled/random controls to show that local extrema metrics differ from null or chance, so it is unclear whether the observed variability is signal-dependent or methodological noise.【F:results/phase2B_local_extrema/phase2B_local_extrema_summary.csv†L1-L37】
3. **Representation focus is mostly magnitude in decision JSON.** The decision entries only include magnitude in `summary_rows`, which risks ignoring axis-specific behavior that appears in the CSV summary (axis x/y/z are present and may behave differently).【F:results/phase2B_local_extrema/phase2B_local_extrema_summary.csv†L1-L37】【F:results/phase2B_local_extrema/phase2b_local_extrema_summary.json†L1-L204】
4. **No confidence intervals or sample size breakdown by speed.** The CSV reports means and CVs but no dispersion (beyond CV) or statistical uncertainty by speed/subject/segment, so it is hard to judge if observed differences are robust or noise-driven.【F:results/phase2B_local_extrema/phase2B_local_extrema_summary.csv†L1-L37】
5. **Potential dependence on peak count not explicitly controlled.** The JSON lists mean number of peaks but does not analyze whether changes in metrics are driven by peak count differences (e.g., min-sep=0.10 yields far more peaks).【F:results/phase2B_local_extrema/phase2b_local_extrema_summary.json†L1-L204】

### Recommendations to strengthen discussion
- **Diagnose NaN cross-speed ratios.** Document the denominator and missingness logic; if denominators can be zero, add epsilon or fallback logic and report counts of valid ratios per condition.【F:results/phase2B_local_extrema/phase2b_local_extrema_summary.json†L1-L204】
- **Add null controls (shuffled/random).** Mirror Phase 2-C controls for local extrema to show whether extrema stability exceeds chance; this would justify whether instability is inherent to extrema or just metric noise.【F:results/phase2B_local_extrema/phase2B_local_extrema_summary.csv†L1-L37】
- **Include axis-specific decision criteria.** If magnitude is the primary target, state why axes are excluded; otherwise, add axis-level decision summaries and compare to magnitude outcomes.【F:results/phase2B_local_extrema/phase2B_local_extrema_summary.csv†L1-L37】
- **Report uncertainty and effect sizes.** Provide per-speed distributions (e.g., median/IQR per record) and confidence intervals; consider mixed-effects analysis to separate speed vs. subject vs. parameter effects.【F:results/phase2B_local_extrema/phase2B_local_extrema_summary.csv†L1-L37】
- **Control for peak count.** Normalize metrics by peak count or re-run with fixed peak counts (or matched counts via subsampling) to see whether sensitivity is dominated by count inflation.【F:results/phase2B_local_extrema/phase2b_local_extrema_summary.json†L1-L204】

## Phase 2-C (stability) – completeness & credibility
### What the results show
- Axis representations do not outperform magnitude on stability criteria, leading to a “kill” decision; axis m1_cv values are similar or worse than magnitude, and cross-speed ratios are low for axis representations (e.g., axis x/y/z ratios ~0.046–0.131 vs magnitude ~0.637).【F:results/phase2C_stability/phase2C_stability_summary.md†L1-L9】【F:results/phase2C_stability/phase2C_stability_metrics.csv†L97-L112】
- Negative controls are present: shuffled magnitude has higher m1_cv than real, and random is much worse, indicating a sane ordering (real < shuffled < random) and supporting that the signal is not trivially random.【F:results/phase2C_stability/phase2C_stability_summary.md†L6-L8】【F:results/phase2C_stability/phase2C_stability_metrics.csv†L1-L12】

### Weak points / missing analyses
1. **Cross-speed ratio definition and interpretation unclear.** The aggregate cross_speed_ratio values are reported but the mapping to the decision threshold is not shown; readers cannot tell whether 0.046 vs 0.637 is “good” or “bad” without explicit criteria.【F:results/phase2C_stability/phase2C_stability_summary.md†L1-L9】【F:results/phase2C_stability/phase2C_stability_metrics.csv†L97-L112】
2. **Controls only reported for magnitude.** Axis controls (shuffled/random) exist in raw metrics but are not summarized in the decision narrative, so it is unclear if axis vs magnitude comparisons are robust under null perturbations.【F:results/phase2C_stability/phase2C_stability_metrics.csv†L1-L96】【F:results/phase2C_stability/phase2C_stability_summary.md†L1-L9】
3. **No explicit statistical test or effect size.** The summary uses point estimates (m1_cv, m2_within) without confidence intervals, so it is unclear if axis vs magnitude differences are significant or within sampling noise.【F:results/phase2C_stability/phase2C_stability_metrics.csv†L1-L96】
4. **No segmentation sensitivity analysis.** The stability results rely on 10s segments only; robustness to segment length or windowing choices is not assessed, which could affect cross-speed ratios and CVs.【F:results/phase2C_stability/phase2C_stability_metrics.csv†L1-L112】

### Recommendations to strengthen discussion
- **Document decision thresholds.** Include the explicit cross-speed ratio threshold and how “improved_vs_magnitude” is computed so the kill decision is auditable.【F:results/phase2C_stability/phase2C_stability_summary.md†L1-L9】
- **Summarize controls for axes.** Report shuffled/random metrics for axis x/y/z and compare to real to show whether axis representations preserve signal or behave like noise.【F:results/phase2C_stability/phase2C_stability_metrics.csv†L1-L96】
- **Add uncertainty estimates.** Provide bootstrap CIs across segments or subjects; optionally run a paired test between magnitude and axis representations for m1_cv/m2_within.【F:results/phase2C_stability/phase2C_stability_metrics.csv†L1-L96】
- **Stress-test segmentation parameters.** Repeat with multiple segment lengths or overlap to verify that “kill” is not a windowing artifact.【F:results/phase2C_stability/phase2C_stability_metrics.csv†L1-L112】

## Overall synthesis / discussion guidance
- Both phases currently support a conservative “kill” conclusion, but Phase 2-B’s lack of usable cross-speed ratios and Phase 2-C’s limited interpretability of cross-speed thresholds create weak points in credibility. Strengthening these areas (controls, definitions, uncertainty) will make the discussion more defensible and transparent.【F:results/phase2B_local_extrema/phase2b_local_extrema_summary.json†L1-L204】【F:results/phase2C_stability/phase2C_stability_summary.md†L1-L9】
