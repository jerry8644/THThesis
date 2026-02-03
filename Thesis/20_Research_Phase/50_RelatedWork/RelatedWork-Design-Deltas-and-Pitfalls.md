# Related Work → Our Design Deltas (avoid known mistakes)

This note turns “reading papers” into actionable **engineering research** decisions: for each common pitfall in gait-event IMU literature, we state how we avoid it or how we will test against it.

## 1) Pitfall: claiming physiological events without ground truth
**Typical issue:** Many works report IC/TC errors using force plates/insoles. Without those, it’s easy to overclaim.

**Our stance:** Phase2/Phase3 only claims **event proxies** (training signals), not IC/TC identity.

**Action:** If we want an IC/TC claim, add a small ground-truth subset later (Phase4 add-on).

## 2) Pitfall: speed confound / treadmill-only validation
**Typical issue:** A method can look good at one speed or one condition and fail elsewhere.

**Our delta:** `Cross-Speed-Shape` + `Cadence-Sanity` are first-class gates, not optional plots.

**Action:** Keep “slow/normal/fast” split as a required axis of evaluation; never report single-speed only.

## 3) Pitfall: leakage across sessions (train/test not truly independent)
**Typical issue:** Overlapping windows from the same recording appear in train and test.

**Our delta:** Phase3 learnability uses “Data 1/2 train, Data 3 test” at the dataset level.

**Action:** Preserve “session-level split” in all future Phase3 model training.

## 4) Pitfall: periodic signals make nulls look good (false discovery)
**Typical issue:** Gait is periodic; random alignment can produce template-like shapes by chance.

**Our delta:** `Null-Calibrated` multi-seed null distribution (P99/P05) and we treat high `corr_random_abs_p99` as a risk signal.

**Action:** Always calibrate null with many seeds; do not accept results based on a single random shuffle.

## 5) Pitfall: “tuning until it works” without robustness bounds
**Typical issue:** Picking a magic parameter makes a method look good, but it’s not stable.

**Our delta:** We report conservative stats (e.g., `rms_ratio_p05`) and we require success across multiple seeds.

**Action:** For any chosen parameter set, record:
- best case,
- conservative case (p05),
- and null tail (p99).

## 6) Pitfall: novelty confusion (“used EMD/phase = new”)
**Typical issue:** Many blocks (EMD, Hilbert, wavelets) are standard.

**Our delta:** We position novelty in the **protocol**: “label-free proxy discovery + falsification + learnability gate”, plus ablations.

**Action:** Maintain ablation baselines (bandpass zero-cross, peak heuristics) to show what we improved and why.

## 7) Pitfall: “ground truth” is sometimes another IMU (label quality is inherited)
**Typical issue:** Some papers use foot IMU–derived events as the “ground truth” for training/evaluating trunk/waist models.
This is practical, but it is not equivalent to force-plate GRF timing; the evaluation inherits proxy bias.

**Our delta:** We do not need event labels for Phase2D acceptance; we treat the “periodic looks good” failure mode as a first-class risk.

**Action:** When citing timing numbers, always state the ground truth source:
- GRF/force plate vs
- CoP/pressure insole/FSR vs
- IMU-proxy labels.

## 8) Pitfall: tolerance-window accuracy can be misleading
**Typical issue:** High accuracy under a tolerance window (e.g., ±1–6 ms) can hide:
- class imbalance,
- dataset leakage,
- or a weak/derived ground truth.

**Our delta:** We prefer falsification-style checks that measure “chance alignment risk” (seeded nulls) rather than a single accuracy number.

**Action:** For any Phase3 proxy-learnability report, include:
- dataset-level splits,
- negative controls,
- and at least one conservative statistic (e.g., p05 effect size; p99 null tail).
