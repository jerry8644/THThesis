# Related Work — Priority Reading List (for discussion)

This list is for **fast discussion**: papers that most directly influence how we justify Phase2D→Phase3.

## Tier 1 (must cite / strongest relevance)

1) **SL-002 (10.3390/app152211974)** — Self-supervised GED from smartphone IMUs (2025)
   - Why: establishes the “Phase3 style” landscape (SSL + label efficiency), but still label-anchored.
2) **SL-006 (10.3390/s25247652)** — Sacrum IMU vs GRF force plates (2025 validation)
   - Why: gives hard numbers (RMSE + variability) and motivates why “mean error only” is insufficient.
3) **SL-012 (10.1109/TIM.2025.3643042)** — Robust real-time GED across 8 activities / 38 conditions (2025)
   - Why: shows what “robust across activities” looks like in the classic label-based world (foot IMU + pressure reference).
4) **SL-056 (10.1016/j.gaitpost.2020.06.019)** — Shank gyroscope GED across 9 locomotion tasks vs GRF
   - Why: shows multi-condition fragility even with strong shank signals; supports our cross-condition gating.
5) **SL-050 (10.21203/rs.3.rs-1461319/v2)** — Real-time phase detection for unsupervised free-living gait (embedded)
   - Why: good for “engineering constraints” discussion; clarifies that “unsupervised” often still means label-dependent.
6) **SL-051 (10.1109/ACCESS.2022.3227344)** — “Unsupervised outdoors” gait phase estimation (IMUs + calibration)
   - Why: shows outdoor deployment can still rely on indoor labeled calibration; supports our label-free protocol framing.

## Tier 2 (supporting evidence / specific angles)

6) **SL-044 (10.1016/j.jbiomech.2021.110880)** — Reliability-first IC/TC detection with pressure insoles
   - Why: strong “best-case reliability” reference; illustrates how literature emphasizes Se/Pr + delay.
7) **SL-029 (10.1109/ICCE56470.2023.10043541)** — Waist IMU GED with foot-IMU ground truth (elderly)
   - Why: representative of “waist IMU + tolerance window” story; useful to contrast label quality concerns.
8) **SL-040 (10.3390/s23135905)** — Multi-IMU supervised phase recognition (DPF-LSTM-CNN)
   - Why: illustrates upper bounds when many IMUs + force platforms exist; supports “we’re not building that”.

## Where to navigate quickly

- Intake index: `/Users/jerry/Desktop/THThesis/results/related_work/related_work_paper_intake_index.md`
- Matrix: `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/50_RelatedWork/50_RelatedWork/RelatedWork-Comparison-Matrix.md`
- Novelty positioning: `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/30_Phase2/Phase2D/30_Phase2/Phase2D/Phase2D-Related-Work-and-Novelty.md`
