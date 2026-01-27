# Research Problem & Contribution (Phase2D → Phase3)

This note exists to answer two thesis-critical questions:
1) **What problem does this research solve?**
2) **What is the actual contribution (method), beyond “we tried some metrics”?**

## 1) The research problem (in plain language)
In real deployments, we often **do not have ground-truth gait event labels** (force plates, insoles, mocap).
But Phase3 needs a training target: some **event-like signal** to create pseudo-label windows.

So the problem is:
> How do we discover a **usable event proxy** from IMU signals **without labels**, while avoiding being fooled by gait periodicity (chance alignment)?

### Practical requirement (real-world goal): phone placement robustness
In a real smartphone setting, the phone may be carried in different placements (e.g., right pocket, left pocket, hand-held, bag). A method that only works for one placement is not practically deployable.

So we treat this as an explicit research goal:
> Build a Phase2D→Phase3 pipeline that can produce event proxies and train models that remain usable under **phone placement changes** (placement-agnostic as much as possible), not only under speed changes.

## 2) Why “just use existing gait event detection papers” is not enough
Most related work optimizes **HS/TO timing accuracy** against a ground truth (GRF/CoP/insoles) and reports ms-level errors.
That’s valuable, but it assumes we already have labels.

Even “unsupervised/free-living” systems often still depend on:
- a labeled pattern calibration phase (force plate + mocap), or
- phase labels for training/validation, or
- strong placement signals (foot/shank), or
- fixed thresholds that break across conditions.

Concrete examples in our local PDF set:
- Multi-task shank-gyro GED validated vs **vertical GRF** (label-dependent by design): 10.1016/j.gaitpost.2020.06.019.
- “Unsupervised outdoors” phase estimation that still uses indoor **force plate + mocap** to define gait patterns: 10.1109/ACCESS.2022.3227344.
- Self-supervised GED from smartphone IMUs still anchored to dataset labels/tolerances: 10.3390/app152211974.

## 3) Our core contribution (what is “new”)
We treat proxy discovery as a **falsification / selection** problem, not a single-metric optimization:

### A) Label-free proxy discovery (not event identity)
We do not claim “this is heel-strike/toe-off” unless we later add ground truth.
We claim: “this proxy can serve as a stable, learnable training signal.”

### B) Cross-condition structure as a selection gate (not just reporting)
We don’t merely report performance across conditions; we use it to **disqualify** candidates:
- `Cross-Speed-Shape`: templates must remain similar across slow/normal/fast.
- `Cadence-Sanity`: event rate must behave like gait cadence (slow > normal > fast).
For the real-world requirement, we extend “condition” to include **phone placement**:
- `Cross-Placement-Shape` (planned): templates should remain similar across placements.
- `Placement-Robustness` (planned): a proxy that only works in one placement is disqualified for deployment-oriented claims.

### C) Null-calibrated chance-alignment control (seeded distributions)
Because gait is periodic, random alignment can look “template-like”.
So we require multi-seed negative controls, summarized by conservative statistics:
- `corr_random_abs_p99`: how “template-like” random alignment can get in the worst 1% seeds.
- `rms_ratio_p05`: how strong the real template is vs random in the worst 5% cases.

This turns “it looks good” into “it beats chance with quantified margin”.

### D) Learnability gate (Phase3 readiness, not just stability)
Even if a proxy is stable, it may still be a bad training target.
So we add a small Phase3 assay:
> Can a simple model learn the proxy on held-out datasets/sessions without leakage?

If not, we treat it as “not ready”.

## 4) What we can claim we solved (engineering research output)
After Phase2D, we can claim:
- A **reproducible protocol** that selects event proxies under no labels.
- A **decision policy** that is robust to periodic false positives via seeded null calibration.
- A **Phase3 readiness test** (learnability gate) that prevents “pretty plots” from becoming training targets.
For the final thesis story, we aim to show that the same protocol can also be used to select proxies and training targets that are robust under **phone placement variation**, which is a key deployment constraint.

## 5) Where the evidence lives (links)
- Comparison matrix (ties each claim to a DOI/PDF): `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/RelatedWork-Comparison-Matrix.md`
- Phase2D novelty positioning: `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/Phase2D-Related-Work-and-Novelty.md`
- Related-work fast digest (key numbers): `/Users/jerry/Desktop/THThesis/results/related_work_fast_digest.md`
- Phase2D null calibration outputs: `/Users/jerry/Desktop/THThesis/results/phase2D_null_calibration_run_20260122_1/null_summary.md`
- Phase3 minimal learnability outputs: `/Users/jerry/Desktop/THThesis/results/phase3_overnight_20260123_002154/summary.md`
