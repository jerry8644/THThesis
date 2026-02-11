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

Status (so far):
- Verified on **left pocket** + **handheld** + **bag**. See:
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_crossplacement_left_handheld_summary.md`
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_crossplacement_generalization_summary.md`
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_crossplacement_bag_summary.md`
  - `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/40_Phase3/Phase3-CrossPlacement-Mainline-Results.md`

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
- `Cross-Placement-Shape` (verified for left pocket + handheld): templates remain similar across placements.
- `Placement-Robustness` (now verified for bag too): learnability + cadence sanity hold across these placements; hardest remaining tests are “loose bag” variants and real mid-run switches.
 - `Placement-Switch Safety` (deployment add-on): detect mid-run placement switch and pause updates / switch expert to avoid polluting the loop.
   - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_placement_switch_expert_story_20260128.md`
   - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_switch_sim_v4/summary.md`
   - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_switch_fp_20260131_162633_v2/summary.md`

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
- Comparison matrix (ties each claim to a DOI/PDF): `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/50_RelatedWork/RelatedWork-Comparison-Matrix.md`
- Phase2D novelty positioning: `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/30_Phase2/Phase2D/Phase2D-Related-Work-and-Novelty.md`
- Related-work fast digest (key numbers): `/Users/jerry/Desktop/THThesis/results/related_work/related_work_fast_digest.md`
- Phase2D null calibration outputs: `/Users/jerry/Desktop/THThesis/results/phase2/phase2D_null_calibration_run_20260122_1/null_summary.md`
- Phase3 minimal learnability outputs: `/Users/jerry/Desktop/THThesis/results/phase3/phase3_overnight_20260123_002154/summary.md`
- Cross-placement (left pocket + handheld) summary: `/Users/jerry/Desktop/THThesis/results/phase3/phase3_crossplacement_left_handheld_summary.md`
- Cross-placement generalization (train right → test others): `/Users/jerry/Desktop/THThesis/results/phase3/phase3_crossplacement_generalization_summary.md`
- Phase3 cross-placement mainline (fixed params + canonical pointers): `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/40_Phase3/Phase3-CrossPlacement-Mainline-Results.md`

## 6) Why “cross-condition gait detection” is valuable (application + research impact)
If our method can output a stable **gait anchor** (one-per-step event) under *different real-world conditions* (especially placement/orientation), it unlocks things that many papers struggle with in deployment:

### A) What we can do *without* HS/TO (still useful)
Even if we don’t claim gold HS/TO, a stable per-step anchor already enables:
- **Cutting / alignment**: slice IMU into stride-synchronous windows (for analysis, clustering, or model training).
- **Cadence & variability monitoring**: stride-time / cadence changes over days (remote monitoring).
- **Stride-synchronous feature extraction**: e.g., stability, smoothness, asymmetry proxies (useful in rehab tracking).
- **Walking-bout quality control**: reject non-walking segments by cadence sanity + template consistency.

This is important because in smartphone deployment, the first failure mode is often: “we cannot even reliably align steps when placement changes.”

### B) What it unblocks for Phase3/Phase4 (the “research bottleneck” it solves)
Most GED pipelines assume: “event definition is known + labels exist (or can be evaluated with tolerance windows).”
In the real world, that assumption breaks, so model progress stalls because:
- you can’t create training windows consistently (no stable anchors),
- you can’t scale labeling across placements/subjects/sessions,
- and you can’t tell whether a model learned “gait” or just “periodicity”.

Our Phase2D→Phase3 design targets exactly this bottleneck:
> first build a **defensible training target** (proxy/anchor) under no labels, then learn `p(t)` and refine to events.

### C) Why “placement robustness” is a real engineering gap (what prior work often sidesteps)
Many strong results use foot/shank IMUs or fixed placement. Smartphone reality is different:
- phone may be in left pocket / right pocket / hand / bag,
- orientation can flip/rotate,
- signal-to-event relationship changes by placement.

So the key “value” claim we aim to prove is:
> a repeatable pipeline that can **re-discover** or **select** an event proxy per condition (or learn an expert/selector), instead of requiring a fixed placement + full labels.

### D) What would count as “solving a real problem” in this thesis
For a master’s-level engineering research claim, we don’t need to beat ms-level HS/TO timing on force-plate datasets.
We do need to show:
1) In one placement (right pocket), the pipeline is stable and learnable (done).
2) When we change placement, we can still produce usable anchors **by design** (expert/selector or re-discovery), not by luck.
3) The resulting anchors are good enough to drive Phase3 learning and downstream alignment/segmentation.

## 7) Next steps (all-local, prioritized for thesis value)
1) **Cross-placement data (left pocket / bag / handheld)**  
   Use the same 2-sec still + ~60-sec walk protocol; drop into `data/raw/.../Raw Data.csv` (see `data/raw/README.md`).
2) **Run the same Phase2D→Phase3 pipeline per placement**  
   Goal: show the pipeline still produces anchors with cadence sanity + learnability; record which proxies survive per placement.
3) **Decide and document the “placement strategy”**  
   - If one proxy works everywhere: claim a single anchor definition.
   - If not: claim an **expert/selector** design (per-placement proxy + per-placement student), which is still a deployable story.

Update (what is already done vs pending):
- Done: right pocket baseline + left pocket + handheld.
- Pending: bag.
