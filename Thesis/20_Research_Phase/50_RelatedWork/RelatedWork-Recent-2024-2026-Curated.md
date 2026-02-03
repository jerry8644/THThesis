# Related Work (Recent 2024–2026): IMU Gait-Event Detection / Gait Phase / Event Proxies

This file is a **curated, recent** shortlist (2024–2026) based on **local PDFs we actually downloaded and can read**.

Evidence base:
- Shortlist: `/Users/jerry/Desktop/THThesis/results/related_work/related_work_recent_curated_shortlist_title_only.md`
- PDF audit (shortlist ↔ numbered PDFs): `/Users/jerry/Desktop/THThesis/results/related_work/related_work_pdf_audit.md`
- Local PDFs: `/Users/jerry/Desktop/THThesis/papers/manual/`
- Fast digest (key numbers extracted): `/Users/jerry/Desktop/THThesis/results/related_work/related_work_fast_digest.md`

## Curated Table (local-PDF-backed)

| Paper (local PDF #) | DOI + URL | Venue / Year | Sensor placement | Ground truth type | Key evaluation metrics | Supervision type | Why it matters for our thesis |
|---|---|---|---|---|---|---|
| **Benchmarking of IMU-Based Gait Event Detection Algorithms Across Diverse Terrain Conditions** (#04) | 10.1109/TNSRE.2025.3596319 (https://doi.org/10.1109/TNSRE.2025.3596319) | IEEE TNSRE 2025 | 17 IMUs (full-body) | Marker-based optoelectronic system | PR/F1 + detection error across 12 terrains | Supervised evaluation w/ ground truth | Motivates our “condition-change is first-class” gate (we use cross-speed/condition invariance as acceptance criteria). |
| **Robust Real-Time Gait Event Detection Across Diverse Activities Using a Single IMU** (#12) | 10.1109/TIM.2025.3643042 (https://doi.org/10.1109/TIM.2025.3643042) | IEEE TIM 2025 | Single foot/instep IMU | Plantar-pressure / insole (paper reference) | Accuracy + detection delay across many activities/conditions | Supervised evaluation w/ ground truth | Strong baseline framing for “robust across conditions”, but still label/GT dependent; helps position why we do proxy discovery before learning. |
| **Self-Supervised Gait Event Detection from Smartphone IMUs for Human Performance and Sports Medicine** (#02) | 10.3390/app152211974 (https://doi.org/10.3390/app152211974) | Applied Sciences 2025 | Smartphone/wearable IMUs (multi-dataset) | Dataset-provided labels (tolerance-based) | F1 + stride-time error + label-efficiency | Self-supervised pretrain, supervised downstream | Closest “learning-first” neighbor; we differentiate by adding a falsification stage (null calibration + cross-speed shape) before training. |
| **Gait Event Detection and Gait Parameter Estimation from a Single Waist-Worn IMU Sensor** (#03) | 10.3390/s25206463 (https://doi.org/10.3390/s25206463) | Sensors 2025 | Single waist IMU | GAITRite | HS/TO accuracy | Supervised | Example of practical waist-IMU GED, but label-dependent; supports why a label-free proxy (if validated) is valuable. |
| **Accuracy and Inter-Subject Variability of Gait Event Detection Methods Based on Optical and Inertial Motion Capture** (#06) | 10.3390/s25247652 (https://doi.org/10.3390/s25247652) | Sensors 2025 | Markers + sacrum IMU | Force plates (GRF) | RMSE + variability (CoV) | Supervised evaluation w/ GT | Reinforces reporting variability/robustness (not only mean error); matches our “conservative tail stats” mindset. |
| **Test-Retest Reliability of Gait Event Detection Methods Using Optical Motion Capture and a Single Sacral IMU** (#11) | 10.1016/j.gaitpost.2025.07.040 (https://doi.org/10.1016/j.gaitpost.2025.07.040) | Gait & Posture 2025 | Sacrum IMU + OMC | OMC/GRF (paper reference) | Test–retest reliability emphasis | Supervised evaluation w/ GT | Supports thesis motivation: stability/reliability is a distinct axis beyond mean timing error. |
| **Experimental validation … real-time gait phase detection using a single wearable IMU sensor** (#28) | 10.1016/j.bspc.2025.108154 (https://doi.org/10.1016/j.bspc.2025.108154) | Biomed Signal Process Control 2025 | Single IMU (wearable) | (Paper reference) | Real-time phase/event metrics | Supervised | Useful for “real-time” claims vs our “proxy-for-learning” claim; highlights engineering constraints. |
| **Validation of real-time gait event detection between in-shoe IMUs and force plates during walking** (#09) | 10.1109/SII59315.2025.10870916 (https://doi.org/10.1109/SII59315.2025.10870916) | IEEE/SII 2025 | In-shoe IMU | Force plates (GRF) | Timing error ~tens of ms; threshold ranges | Rule-based thresholds (GT-validated) | Good example of threshold tuning sensitivity; justifies our null-calibrated anti-self-deception controls. |
| **Accurate detection of gait events … mimicking real-world smartphone usage** (#14) | 10.1080/10255842.2024.2423252 (https://doi.org/10.1080/10255842.2024.2423252) | Comput. Methods Biomech. Biomed. Engin. 2024 | Smartphone-like carrying (hand/pocket) | (Paper reference) | Accuracy + timing error (cycle %) | Supervised DL | Closest “phone realism” neighbor; we shift the contribution to proxy discovery + falsification, not pure DL GED. |
| **Gait Event Detection Based on Fuzzy Logic Model by Using IMU Signals of Lower Limbs** (#23) | 10.1109/JSEN.2024.3406596 (https://doi.org/10.1109/JSEN.2024.3406596) | IEEE Sensors Journal 2024 | Lower-limb IMUs | (Paper reference) | Mean abs time differences (ms) | Rule-based / fuzzy | Serves as a non-DL baseline family; again shows method depends on GT + parameter design. |
| **Assessing two IMU-based gait event detection methods … across young and elderly** (#24) | 10.1016/j.gaitpost.2024.07.047 (https://doi.org/10.1016/j.gaitpost.2024.07.047) | Gait & Posture 2024 | IMU(s) (paper-specific) | (Paper reference) | Event influence on derived parameters | Supervised evaluation w/ GT | Reinforces why event errors can distort downstream features; motivates our Phase3 learnability gate. |
| **Gait Event Detection and Travel Distance Using Waist-Worn Accelerometers across a Range of Speeds** (#07) | 10.3390/s24041155 (https://doi.org/10.3390/s24041155) | Sensors 2024 | Waist accelerometer | Clinical protocol | Step/distance errors across speeds | Calibration / supervised | Highlights speed confounds in practical waist setups; aligns with our cross-speed invariance as a required gate. |
| **Automatic gait events detection with inertial measurement units: healthy subjects and moderate to severe impaired patients** (#33) | 10.1186/s12984-024-01405-x (https://doi.org/10.1186/s12984-024-01405-x) | JNER 2024 | Two foot IMUs (dorsal feet; Xsens) | Instrumented mat | F1 + median absolute error (ms) across cohorts | Supervised evaluation w/ GT | A strong “clinical/pathological” comparator; useful to show how label/GT-heavy pipelines handle degraded gait vs our label-free proxy discovery goal. |
| **Bi-Directional LSTM gait phase recognition robust to directional variations** (#32) | 10.3390/s24041276 (https://doi.org/10.3390/s24041276) | Sensors 2024 | Four IMUs (both shanks + both feet) | FSR insole unit for labeling | Test accuracy (reported ~86%) | Supervised (labeled phases) | Good evidence that “direction/trajectory changes” break naive models; parallels our cross-condition gate concept, but they solve it with labels. |
| **IMU-Based Real-Time Estimation of Gait Phase Using Multi-Resolution Neural Networks** (#59) | 10.3390/s24082390 (https://doi.org/10.3390/s24082390) | Sensors 2024 | Thigh + shank IMUs | Instrumented split-belt treadmill (Bertec) + motion capture (Vicon) | Phase estimation performance across conditions | Supervised evaluation w/ GT | Closest “real-time phase estimator” neighbor; helps position our Phase2D “proxy-first” pathway vs “learn phase directly” pipelines. |
| **Analytical validity of stride detection and gait parameter reconstruction (Syde®)** (#58) | 10.3390/s24082413 (https://doi.org/10.3390/s24082413) | Sensors 2024 | Ankle IMU device | Motion capture reference | Parameter errors (stride/stance etc.) | Supervised evaluation w/ GT | Useful for framing: many papers validate devices/parameters; our focus is proxy discovery + falsification for learning targets. |

## Notes (how to use this list)

- These papers are not “what we copy”; they are the **nearest neighbors** we must beat or clearly differentiate from.
- For our writing, the key is to explicitly state: most of these works optimize **timing error vs a ground truth**, while our Phase2D optimizes **proxy robustness under no labels** and Phase3 optimizes **learnability under dataset-level splits**.
- When we cite any timing number, always state **what ground truth** was used (GRF vs insole vs OMC vs IMU-proxy labels).

## How this affects our novelty claim (current, evidence-backed)

Across the curated recent papers above, the common pattern is:
- **Ground-truth-anchored evaluation** (force plates / insoles / OMC / proxy labels),
- and then optimizing **accuracy / timing error / F1** under that definition.

Our novelty is best argued as **protocol-level and falsification-level**, not “we invented a new signal transform”:
- We treat candidate proxies as hypotheses and require they survive:
  - cross-speed template-shape consistency,
  - cadence sanity,
  - and multi-seed null calibration (conservative tails).
- We add a **learnability gate**: if the proxy can’t be learned under dataset-level splits, it’s not a Phase3-ready target even if it looks plausible visually.
