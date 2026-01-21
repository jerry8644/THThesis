# Phase 2-B — Local-Extrema Candidate Definition (Label-Free Stability)

## Objective

Evaluate whether a minimal local-extrema candidate definition yields stable, label-free structure across walking modes, and whether the behavior is robust to small changes in the single tuning parameter (minimum separation between extrema).

## Experiment Design

**Datasets (3 walking modes, 1 dataset each):**
- `iphone_walk_slow_60_sec`
- `iphone_walk_normal_60_sec`
- `iphone_walk_fast_60_sec`

**Signal representation:** acceleration magnitude only (no axis selection).

**Candidate definition (modes):**
- Local extrema polarity: **positive**, **negative**, **both**.

**Minimal parameter:**
- Minimum separation between extrema (seconds): **0.15** (baseline).

**Sensitivity checks:**
- Minimum separation (seconds): **0.10**, **0.20**.

**Label-free metrics (computed via `phase2_axis_stability`):**
- **M1**: CV of inter-peak intervals (Δt).
- **M1 (IQR/median)**: dispersion proxy for Δt.
- **M2**: within-record L1 distance between Δt histograms across 10s segments.
- **Cross-speed ratio** (between-speed variance / within-speed variance): *undefined here because there is only one dataset per speed*.

## Results (baseline min separation = 0.15 s)

| Polarity | Mean M1 CV | Mean M1 IQR/Median | Mean M2 (L1) | Mean # Peaks | Sensitivity max Δ M1 CV | Sensitivity max Δ M2 | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Positive | 0.270 | 0.408 | 0.354 | 262.7 | 18.3% | 27.2% | Kill |
| Negative | 0.271 | 0.460 | 0.362 | 267.7 | 22.3% | 35.3% | Kill |
| Both | 0.530 | 0.894 | 0.204 | 530.3 | 3.5% | 43.8% | Kill |

**Notes:**
- Sensitivity deltas are max relative changes (vs baseline) across 0.10 and 0.20 s.
- Cross-speed ratio cannot be computed with one dataset per speed, so the cross-speed stability condition is unmet by default.

## Go/Kill Decision

**Kill** for all polarity modes under current data availability:
- M2 stability is not robust to min-separation changes (relative changes > 20% for all modes).
- Cross-speed ratio is undefined due to the single dataset per speed, preventing between/within-speed stability evaluation.

## Next Steps

If Phase 2-B is revisited, the minimal requirement to re-run is **multiple datasets per speed** (to compute cross-speed variance), after which the same sensitivity analysis can be repeated without changing the candidate definition.
