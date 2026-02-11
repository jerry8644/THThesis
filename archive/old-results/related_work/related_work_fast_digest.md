# Related Work (Fast Digest) — how our Phase2D differs + key numbers

This digest is intentionally **fast**: it pulls the most decision-relevant facts from the PDFs we can read locally.

## What most papers optimize

Most gait-event papers optimize **timing accuracy to a ground truth**:
- **Targets:** HS/TO (or HS/TS/HO/TO), sometimes continuous phase.
- **Ground truth:** force plates / instrumented treadmill GRF / pressure insoles, or sometimes other IMUs as proxies.
- **Metrics:** ms-level timing error (MAE/RMSE), accuracy/F1 for phase classification, plus sometimes variability (CoV).

## What we optimize (Phase2D → Phase3 readiness)

We optimize: “is this a **usable, stable event proxy** for Phase3 training under no labels?”
- Cross-speed template consistency (`Cross-Speed-Shape`)
- Cadence sanity (`Cadence-Sanity`)
- Multi-seed negative-control calibration (`Null-Calibrated` using P99/P05)
- Minimal learnability assay before committing to Phase3 (`Learnability-Gate`)

This is why our acceptance criteria and metrics are different from “IC/TC timing error”.

## Concrete numbers from recent papers we downloaded/read

### Validation / timing-error-centric examples

- **JNER 2024 (10.1186/s12984-024-01405-x)** gait event detection for healthy + pathological cohorts using **two dorsal-foot IMUs**, validated with an **instrumented mat**:
  - Healthy: **F1 = 100%**, median absolute error **8 ms** (IQR **3–13 ms**)
  - Multiple sclerosis: **F1 = 99.4%**, median absolute error **18 ms** (IQR **8–39 ms**)
  - Post-stroke equino varus foot: **F1 = 96.3%**, median absolute error **26 ms**
  - Useful because it shows how GT-heavy pipelines achieve strong event timing even in degraded gait, but it still presumes labels/GT; contrasts with our label-free proxy discovery objective.

- **Sensors 2025 (10.3390/s25247652)** compares OMC- and IMU-based gait event detection vs **GRF force plates**:
  - HS RMSE: **14 ms** (OMC1) vs **50–61 ms** (IMU methods)
  - TO RMSE: **17 ms** (OMC1) vs **54–74 ms** (IMU methods)
  - Also emphasizes within-subject variability (CoV), warning about IMU use for EMG/EEG segmentation.

- **Gait & Posture 2020 (10.1016/j.gaitpost.2020.06.004)** thigh accelerometer vs **pressure treadmill GRF**:
  - Abs error: **39±28 ms** (foot contact), **28±28 ms** (foot off)
  - Also reports stride/stance/swing error + correlations; explicitly notes “good spatiotemporal ≠ unbiased events”.

- **IEEE Sensors Journal 2024 (10.1109/JSEN.2024.3406596)** fuzzy logic GED using IMU signals:
  - Mean absolute time differences (walking): HS/TS/HO/TO ≈ **34/23/28/38 ms** (from abstract)

- **IEEE TIM 2025 (10.1109/TIM.2025.3643042)** robust real-time GED across **8 activities / 38 conditions** using a **single foot-instep IMU** (plantar-pressure insole as reference):
  - Reports ~**36k** FC and ~**36k** FO events, avg detection accuracy **99.54%**
  - Reports detection delay **−41.3 ms** (detected earlier than the pressure reference; paper notes reference sampling delay as a factor)

- **IEEE TNSRE 2025 (10.1109/TNSRE.2025.3596319)** benchmarks IMU GED algorithms across **12 terrains** (flat + irregular), using a marker-based optoelectronic reference:
  - 9 volunteers wearing **17 IMUs**
  - Reports that performance generally **degrades from flat to irregular terrains**, but one method (Paraschiv‑Ionescu) stays near‑perfect (F1 close to 1) across most conditions
  - Useful for our thesis because it motivates treating “condition change” (terrain/speed) as a first‑class gate, not an afterthought.

- **Gait & Posture 2020 (10.1016/j.gaitpost.2020.06.019)** shank-gyro rule-based GED across **9 locomotion tasks**, validated vs **vertical GRF**:
  - Absolute mean error (IC): **11±3 ms** (RAME **3.07±1.33%**)
  - Absolute mean error (TO): **29±11 ms** (RAME **7.27±2.92%**)

- **Sensors 2022 (10.3390/s22218226)** deep learning GED from a single **waist IMU** (foot IMUs as ground truth):
  - Reported MAE at tight tolerance: HS ≈ **6.239 ms**, TO ≈ **5.24 ms**
  - Important caveat: “ground truth” is not force plate; still supervised + label-dependent.

- **Sensors 2025 (10.3390/s25206463)** supervised GED from a **single waist IMU**, using **GAITRite** as reference:
  - Dataset: **69 subjects**, **17,643 steps**
  - Reports detection accuracy **98.94%** (HS) and **98.65%** (TO) for CNN-based model
  - Useful as a Phase3 baseline class, but still label-dependent and reference is not GRF.

- **IEEE SII 2025 (10.1109/SII59315.2025.10870916)** real-time in-shoe IMU GED vs **force plates**:
  - Uses jerk norm and sagittal angular velocity thresholds; reports timing accuracy around **25 ms**
  - Example threshold range reported for ω sagittal: **−300 to −340 deg/s** (paper reports 0 misclassified events within chosen ranges)
  - Useful as evidence that heuristic threshold “wins” are often tuning-sensitive, motivating our robustness bounds + falsification mindset.

- **IEEE Sensors Journal 2024 (10.1109/JSEN.2024.3406596)** fuzzy logic multi-event GED (HS/TS/HO/TO):
  - Abstract reports mean absolute time differences (walking): **34/23/28/38 ms** for HS/TS/HO/TO
  - Useful as “multi-event labeling is possible with richer sensors”, but it’s not label-free.

- **Computer Methods in Biomechanics 2024 (10.1080/10255842.2024.2423252)** smartphone-like IMU carrying (hand/pocket) GED:
  - **52** healthy adults; **20 ms** windows; LSTM classifier
  - Overall accuracy **~92%**; median timing error **~77 ms** (<3% gait cycle)
  - Useful to cite as “phone realism is achievable”, while our work focuses on label-free proxy discovery and falsification.

### Phase / oscillator examples (relevant to our phase-locking discussion)

- **Sensors 2023 (10.3390/s23125500)** AFO-based HS detection from a single **head IMU** with treadmill CoP as reference:
  - Symmetric gait: HS detected ~**1% of gait cycle** early on average; SD up to **~7%**
  - Asymmetric gait: automatic phase-offset alignment fails (requires manual offset; right-side HS largely fails)

- **Sensors 2023 (10.3390/s23198276)** speed-adaptive phase estimation (phase portrait + gait-frequency-adaptive filtering):
  - Reports ~**48% reduction** in phase deviation vs baselines (time-based and classic phase portrait)

### Real-time phase estimation (ground-truth based, real-time framing)

- **Sensors 2024 (10.3390/s24082390)** real-time gait phase estimator using thigh+shank IMUs, evaluated on an **instrumented split-belt treadmill (Bertec)** with **motion capture (Vicon)**.
  - Useful as a nearest neighbor when we discuss “phase as the primary object”, but it remains GT-anchored.

### Self-supervised / free-living “unsupervised” examples (relevant for Phase3 positioning)

- **Applied Sciences 2025 (10.3390/app152211974)** self-supervised GED from smartphone IMUs:
  - Reports ∆F1 **+0.08–0.15** vs supervised baselines and stride-time error reduction **−8 to −12 ms**
  - Strong for Phase3 discussion, but still depends on dataset-provided labels/tolerances.

- **Preprint (10.21203/rs.3.rs-1461319/v2)** real-time gait phase detection on embedded shoes for **unsupervised free-living gait**:
  - Model size **−88%**, compute time **×36**, accuracy **91.51%** across 20 subjects
  - Still label-dependent (phase classes), but highlights embedded constraints and “free-living variability”.

- **IEEE Access 2022 (10.1109/ACCESS.2022.3227344)** “unsupervised outdoors” gait phase estimation:
  - Reports normalized phase error **~2.21±0.258%**
  - Not purely label-free: builds patterns via indoor force plate + mocap calibration first.

## The key “research delta” (how to argue novelty)

Literature answer: “Given labels (GRF/CoP/insoles), how accurate is HS/TO/phase?”

Our thesis answer: “Without labels, how do we **falsify** candidate event generators so only robust, non-coincidental, learnable proxies remain?”
- We treat periodicity as an adversary (random alignment can look plausible).
- We calibrate nulls with many seeds (P99/P05), instead of one shuffle.
- We gate by cross-speed consistency because Phase3 must survive speed change.

## Where to look next in-repo

- Status of what PDFs exist vs missing: `/Users/jerry/Desktop/THThesis/results/related_work/related_work_download_status.md`
- Comparison matrix to extend as we read: `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/50_RelatedWork/50_RelatedWork/RelatedWork-Comparison-Matrix.md`
- Full related-work scan notes: `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/50_RelatedWork/50_RelatedWork/Related-Work-Scan-IMU-Event-Proxies.md`
- Phase2D novelty positioning: `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/30_Phase2/Phase2D/30_Phase2/Phase2D/Phase2D-Related-Work-and-Novelty.md`
