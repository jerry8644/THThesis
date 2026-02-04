# Risk analysis: Phase 2-B local extrema + Phase 2-C stability

## Scope and evidence reviewed
- Phase 2-B local-extrema summaries (CSV + JSON) across polarities, min-separation sweeps, and representations.【F:results/phase2B_local_extrema/phase2B_local_extrema_summary.csv†L1-L37】【F:results/phase2B_local_extrema/phase2b_local_extrema_summary.json†L1-L241】
- Phase 2-C stability summary and underlying metrics (real vs shuffled/random; axis vs magnitude; per-speed datasets + aggregates).【F:results/phase2C_stability/phase2C_stability_summary.md†L1-L11】【F:results/phase2C_stability/phase2C_stability_metrics.csv†L1-L121】

## Completeness and credibility review
### Phase 2-B (local extrema)
**What is covered**
- Sensitivity to min-separation (0.10, 0.15, 0.20) is summarized for positive, negative, and combined extrema, with axis and magnitude representations (summary table).【F:results/phase2B_local_extrema/phase2B_local_extrema_summary.csv†L1-L37】
- The decision logic reports relative change thresholds and stability outcomes for magnitude in each polarity, but cross-speed ratios are `NaN` and cross-speed checks are marked false in the decision summary.【F:results/phase2B_local_extrema/phase2b_local_extrema_summary.json†L66-L237】

**Weak points / missing analyses**
- **Cross-speed stability is incomplete**: cross-speed ratio fields are consistently `NaN`, and decisions flag `cross_speed_ok=false` for all polarities, which suggests the cross-speed computation is missing or failed rather than supporting the conclusion directly.【F:results/phase2B_local_extrema/phase2b_local_extrema_summary.json†L66-L237】
- **Decision is magnitude-only despite axis metrics present**: axis and magnitude appear in the summary table, but the decision section only evaluates the magnitude representation, leaving axis-specific claims unsupported by the decision logic.【F:results/phase2B_local_extrema/phase2B_local_extrema_summary.csv†L1-L37】【F:results/phase2B_local_extrema/phase2b_local_extrema_summary.json†L66-L237】
- **No explicit negative controls**: unlike Phase 2-C, there are no shuffled/random baselines reported for local extrema, so it is unclear how much of the stability metrics could arise from noise or peak-finding artifacts.【F:results/phase2B_local_extrema/phase2B_local_extrema_summary.csv†L1-L37】
- **Limited parameter sensitivity**: the sweep only varies min-separation; other peak-finding parameters (e.g., smoothing, prominence thresholds) are not stress-tested in the summary outputs, which constrains generalizability.【F:results/phase2B_local_extrema/phase2B_local_extrema_summary.csv†L1-L37】

### Phase 2-C (stability)
**What is covered**
- Axis vs magnitude comparisons are summarized, and the decision (kill) is documented with per-axis metrics and cross-speed ratios.【F:results/phase2C_stability/phase2C_stability_summary.md†L1-L11】
- Negative control checks (shuffled/random vs real) are reported for magnitude, with controls marked OK.【F:results/phase2C_stability/phase2C_stability_summary.md†L8-L11】【F:results/phase2C_stability/phase2C_stability_metrics.csv†L2-L121】
- Per-speed metrics (slow/normal/fast) are recorded across multiple datasets (Data 1–3) with consistent segment length (10s).【F:results/phase2C_stability/phase2C_stability_metrics.csv†L1-L109】

**Weak points / missing analyses**
- **Controls are magnitude-only in the summary**: the explicit control sanity check is reported only for magnitude, not for axis representations, so the axis-vs-magnitude comparisons are missing matched negative controls in the decision narrative.【F:results/phase2C_stability/phase2C_stability_summary.md†L8-L11】
- **Aggregate cross-speed ratios are computed but not contextualized**: aggregate cross-speed ratios vary widely across representations, including large ratios for shuffled axis:x (1.11), which raises questions about noise sensitivity and whether cross-speed ratios are stable across controls.【F:results/phase2C_stability/phase2C_stability_metrics.csv†L110-L121】
- **No confidence intervals or statistical tests**: the metrics are reported as point estimates (CV, IQR/median, L1) with no uncertainty bounds, making it hard to judge whether axis vs magnitude differences are meaningful across datasets.【F:results/phase2C_stability/phase2C_stability_metrics.csv†L1-L121】
- **Single segment length and limited subjects**: all segments are 10 seconds, and datasets appear limited to three recordings per speed, restricting robustness to windowing or subject/device variability.【F:results/phase2C_stability/phase2C_stability_metrics.csv†L1-L109】

## Recommendations to strengthen the discussion
### Phase 2-B
1. **Fix or report cross-speed ratio calculations**: recompute cross-speed ratios (or explain why unavailable) so the stability decision is grounded in observed cross-speed behavior rather than `NaN` flags.【F:results/phase2B_local_extrema/phase2b_local_extrema_summary.json†L66-L237】
2. **Add matched negative controls** (e.g., shuffled/random peak detection) to show whether extrema metrics outperform noise baselines, aligning with the Phase 2-C control logic.【F:results/phase2B_local_extrema/phase2B_local_extrema_summary.csv†L1-L37】
3. **Evaluate axis-specific decisions**: extend the decision logic to axis:x/y/z to validate whether axis representations behave differently than magnitude under the same sensitivity criteria.【F:results/phase2B_local_extrema/phase2B_local_extrema_summary.csv†L1-L37】【F:results/phase2B_local_extrema/phase2b_local_extrema_summary.json†L66-L237】
4. **Expand parameter sensitivity**: test additional peak-finding parameters (prominence, smoothing, thresholding) and report whether the “kill” conclusion is robust across these variations.【F:results/phase2B_local_extrema/phase2B_local_extrema_summary.csv†L1-L37】

### Phase 2-C
1. **Add axis-level negative controls**: compute shuffled/random controls for axis representations in the summary (not just magnitude) to ensure axis vs magnitude comparisons are not conflated with noise artifacts.【F:results/phase2C_stability/phase2C_stability_summary.md†L8-L11】
2. **Quantify uncertainty**: include confidence intervals or bootstrapped variability for CV/IQR/L1 metrics across datasets and speeds to support claims about (non-)improvement over magnitude.【F:results/phase2C_stability/phase2C_stability_metrics.csv†L1-L109】
3. **Stress-test segment length and subject variability**: rerun with multiple window lengths (e.g., 5s/20s) and additional subjects/devices to check stability of the decision beyond the current 10s windows and three datasets per speed.【F:results/phase2C_stability/phase2C_stability_metrics.csv†L1-L109】
4. **Clarify cross-speed ratio behavior**: include a short rationale or diagnostic plot for the aggregate ratios (especially for controls), so readers can see whether the ratio is sensitive to shuffling and how that affects the “kill” decision.【F:results/phase2C_stability/phase2C_stability_metrics.csv†L110-L121】
