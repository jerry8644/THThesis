# Related Work Comparison Matrix (IMU gait event / event-proxy → our Phase2/Phase3)

This file is a **living matrix** for comparing our method to prior work. The purpose is:
- find the **gap** (what others did / did not do),
- avoid repeating known **pitfalls**,
- identify **baselines** we should replicate,
- and write a defensible **novelty claim**.

> Important: For fairness, we only add a row when we have a concrete source (PDF/DOI/URL) and have read at least the abstract + method + evaluation section.

## Matrix (fill as we read)

| Paper ID | Year | Task target (IC/TC? cadence? phase?) | Sensors/placement | Labels/ground truth | Core method family | Key idea (1–2 lines) | Evaluation (what metrics) | Controls / ablations | Known pitfalls / limitations | What we do differently (our delta) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TBD-001 |  |  |  |  |  |  |  |  |  |  |

## Our current method “anchor” (for delta column)
When writing “What we do differently”, use these short tags:
- `LF-Proxy-Discovery`: label-free event-proxy discovery (not claiming IC/TC identity)
- `Cross-Speed-Shape`: cross-speed template-shape consistency gate
- `Cadence-Sanity`: IPI monotonic sanity check (slow > normal > fast)
- `Null-Calibrated`: multi-seed null calibration (P99/P05) for chance-alignment risk
- `Learnability-Gate`: minimal Phase3 learnability assay on held-out sessions
- `Ablation-Baselines`: explicit baselines (e.g., bandpass zero-cross) and show why they fail/lag

## Baselines we likely need (to be fair)
- Bandpass + zero-crossing (no EMD), same band and same min-sep.
- Classic peak-based proxy on magnitude (Phase2A baseline).
- (Optional) Simple Hilbert phase crossing (if we claim phase-family novelty).

## Where the evidence lives (our repo)
- Phase2D decision framing + novelty: `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/Phase2D-Related-Work-and-Novelty.md`
- Phase2D null calibration (main): `/Users/jerry/Desktop/THThesis/results/phase2D_null_calibration_run_20260122_1/null_summary.md`
- Phase2D null calibration (bandpass baseline): `/Users/jerry/Desktop/THThesis/results/phase2D_null_calibration_bpzc_20260123_013847/null_summary.md`
- Phase3 learnability sweep: `/Users/jerry/Desktop/THThesis/results/phase3_overnight_20260123_002154/summary.md`
- Phase3 ablation (EMD vs bandpass zero-cross): `/Users/jerry/Desktop/THThesis/results/phase3_ablation_bpzc_20260123_005626/summary.md`

