# Related-Work Scan: Label-Free Gait Event Proxies (Offline Sources)

> **Note on scope/constraints:** External network access is blocked in this environment, so this scan is compiled **only** from local sources currently in the repo (the Taborri et al. systematic review PDF and the Zijlstra & Hof paper PDF, plus existing notes). Any identifiers (DOI/PMID/etc.) not explicitly present in the local sources are marked **UNVERIFIED**. Where the review does not provide per-paper details (ground truth, metrics, etc.), fields are marked **“Not specified in local sources.”**

## Bibliography (curated 25 papers)

Each entry includes: **task target**, **sensors/placement**, **labels/ground truth**, **method family**, **metrics**, and **key limitation/pitfall**.

1) **Taborri et al., “Gait Partitioning Methods: A Systematic Review.” Sensors 2016.**
   - **Identifier:** DOI 10.3390/s16010066.  
   - **Task target:** Review of gait phase/event partitioning methods.  
   - **Sensors/placement:** IMU/accelerometer/gyroscope/EMG/footswitch/pressure insoles (various placements).  
   - **Labels/ground truth:** Not specified per paper in the review summary (varies across literature).  
   - **Method family:** Rule-based, HMM, fuzzy, supervised ML, sensor fusion (surveyed).  
   - **Metrics:** Not specified per paper in the review summary.  
   - **Limitation/pitfall:** Review highlights rule-based sensitivity to placement and condition changes; cross-study comparability is limited.  

2) **Zijlstra & Hof, “Assessment of spatio-temporal gait parameters from trunk accelerations during human walking.” (2003)**
   - **Identifier:** UNVERIFIED.  
   - **Task target:** Spatio-temporal gait parameter estimation; demonstrates event structure in trunk acceleration.  
   - **Sensors/placement:** Trunk accelerometer.  
   - **Labels/ground truth:** Treadmill ground reaction forces (for validation) and overground estimates.  
   - **Method family:** Signal-model/heuristic estimation based on COM trajectory assumptions.  
   - **Metrics:** Agreement between predicted gait parameters and ground truth (timing, stride/step).  
   - **Limitation/pitfall:** Assumes model of COM trajectory; may degrade with sensor placement changes or non-typical gait.  

3) **Jasiewicz et al., “Gait event detection using linear accelerometers or angular velocity transducers in able-bodied and spinal-cord injured individuals.” Gait & Posture 2006.**
   - **Identifier:** UNVERIFIED.  
   - **Task target:** Gait event detection across able-bodied and SCI.  
   - **Sensors/placement:** Accelerometers or gyroscopes (placement not specified in local sources).  
   - **Labels/ground truth:** Not specified in local sources.  
   - **Method family:** Not specified in local sources.  
   - **Metrics:** Not specified in local sources.  
   - **Limitation/pitfall:** Likely sensitive to pathology-specific gait variability; details not in local sources.  

4) **Selles et al., “Automated estimation of initial and terminal contact timing using accelerometers; development and validation in transtibial amputees and controls.” IEEE TNSRE 2005.**
   - **Identifier:** UNVERIFIED.  
   - **Task target:** IC/TC timing detection.  
   - **Sensors/placement:** Accelerometers (placement not specified in local sources).  
   - **Labels/ground truth:** Not specified in local sources.  
   - **Method family:** Not specified in local sources.  
   - **Metrics:** Not specified in local sources.  
   - **Limitation/pitfall:** Likely population-specific tuning; details not in local sources.  

5) **Han et al., “Gait detection from three dimensional acceleration signals of ankles for the patients with Parkinson’s disease.” IEEE ITAB 2006.**
   - **Identifier:** UNVERIFIED.  
   - **Task target:** Gait detection in PD.  
   - **Sensors/placement:** 3D ankle accelerometers.  
   - **Labels/ground truth:** Not specified in local sources.  
   - **Method family:** Not specified in local sources.  
   - **Metrics:** Not specified in local sources.  
   - **Limitation/pitfall:** PD gait variability complicates heuristic thresholds; details not in local sources.  

6) **Formento et al., “Gait event detection during stair walking using a rate gyroscope.” Sensors 2014.**
   - **Identifier:** UNVERIFIED.  
   - **Task target:** Event detection during stair walking.  
   - **Sensors/placement:** Rate gyroscope (placement not specified in local sources).  
   - **Labels/ground truth:** Not specified in local sources.  
   - **Method family:** Not specified in local sources.  
   - **Metrics:** Not specified in local sources.  
   - **Limitation/pitfall:** Stair locomotion introduces different dynamics vs level walking.  

7) **Kotiadis et al., “Inertial gait phase detection for control of a drop foot stimulator.” Med Eng Phys 2010.**
   - **Identifier:** UNVERIFIED.  
   - **Task target:** Gait phase detection for FES control.  
   - **Sensors/placement:** IMU (placement not specified in local sources).  
   - **Labels/ground truth:** Not specified in local sources.  
   - **Method family:** Not specified in local sources.  
   - **Metrics:** Not specified in local sources.  
   - **Limitation/pitfall:** Control-oriented detection may emphasize latency over accuracy.  

8) **Gouwanda & Gopalai, “A robust real-time gait event detection using wireless gyroscope and its application on normal and altered gaits.” Med Eng Phys 2015.**
   - **Identifier:** UNVERIFIED.  
   - **Task target:** Real-time gait event detection in normal/altered gait.  
   - **Sensors/placement:** Wireless gyroscope (placement not specified in local sources).  
   - **Labels/ground truth:** Not specified in local sources.  
   - **Method family:** Not specified in local sources.  
   - **Metrics:** Not specified in local sources.  
   - **Limitation/pitfall:** Real-time constraints may trade accuracy for latency.  

9) **Pappas et al., “A reliable gyroscope-based gait-phase detection sensor embedded in a shoe insole.” IEEE Sensors Journal 2004.**
   - **Identifier:** UNVERIFIED.  
   - **Task target:** Gait phase detection.  
   - **Sensors/placement:** Gyroscope embedded in shoe insole.  
   - **Labels/ground truth:** Not specified in local sources.  
   - **Method family:** Not specified in local sources.  
   - **Metrics:** Not specified in local sources.  
   - **Limitation/pitfall:** Foot-mounted sensors are not smartphone-like; placement-dependent.  

10) **Ghoussayni et al., “Assessment and validation of a simple automated method for the detection of gait events and intervals.” Gait & Posture 2003.**
    - **Identifier:** UNVERIFIED.  
    - **Task target:** Event/interval detection.  
    - **Sensors/placement:** Not specified in local sources.  
    - **Labels/ground truth:** Not specified in local sources.  
    - **Method family:** Simple automated method (likely heuristic).  
    - **Metrics:** Not specified in local sources.  
    - **Limitation/pitfall:** Likely sensitive to speed and sensor placement.  

11) **Lau & Tong, “The reliability of using accelerometer and gyroscope for gait event identification on persons with dropped foot.” Gait & Posture 2008.**
    - **Identifier:** UNVERIFIED.  
    - **Task target:** Event identification in drop foot.  
    - **Sensors/placement:** Accelerometer + gyroscope (placement not specified in local sources).  
    - **Labels/ground truth:** Not specified in local sources.  
    - **Method family:** Not specified in local sources.  
    - **Metrics:** Reliability metrics (details not in local sources).  
    - **Limitation/pitfall:** Population-specific reliability; generalization unclear.  

12) **Mannini & Sabatini, “A hidden Markov model-based technique for gait segmentation using a foot-mounted gyroscope.” EMBS 2011.**
    - **Identifier:** UNVERIFIED.  
    - **Task target:** Gait segmentation.  
    - **Sensors/placement:** Foot-mounted gyroscope.  
    - **Labels/ground truth:** Not specified in local sources.  
    - **Method family:** HMM.  
    - **Metrics:** Not specified in local sources.  
    - **Limitation/pitfall:** Foot mounting limits smartphone translation; HMM needs labeled sequences.  

13) **Agostini et al., “Segmentation and classification of gait cycles.” IEEE TNSRE 2014.**
    - **Identifier:** UNVERIFIED.  
    - **Task target:** Gait cycle segmentation/classification.  
    - **Sensors/placement:** Not specified in local sources.  
    - **Labels/ground truth:** Not specified in local sources.  
    - **Method family:** Not specified in local sources.  
    - **Metrics:** Not specified in local sources.  
    - **Limitation/pitfall:** Requires labeled cycles; details not in local sources.  

14) **Abaid et al., “Gait detection in children with and without hemiplegia using single-axis wearable gyroscopes.” PLoS ONE 2013.**
    - **Identifier:** UNVERIFIED.  
    - **Task target:** Gait detection.  
    - **Sensors/placement:** Single-axis gyroscope (wearable).  
    - **Labels/ground truth:** Not specified in local sources.  
    - **Method family:** Not specified in local sources.  
    - **Metrics:** Not specified in local sources.  
    - **Limitation/pitfall:** Pediatric/hemiplegia variability.  

15) **Taborri et al., “A novel HMM distributed classifier for the detection of gait phases by means of a wearable inertial sensor network.” Sensors 2014.**
    - **Identifier:** UNVERIFIED.  
    - **Task target:** Gait phase detection.  
    - **Sensors/placement:** Wearable IMU network.  
    - **Labels/ground truth:** Not specified in local sources.  
    - **Method family:** HMM (distributed classifier).  
    - **Metrics:** Not specified in local sources.  
    - **Limitation/pitfall:** Multi-sensor networks are heavier than smartphone-only setups.  

16) **Williamson & Andrews, “Gait event detection for FES using accelerometers and supervised machine learning.” IEEE Trans Rehabil Eng 2000.**
    - **Identifier:** UNVERIFIED.  
    - **Task target:** Event detection for FES.  
    - **Sensors/placement:** Accelerometers.  
    - **Labels/ground truth:** Not specified in local sources.  
    - **Method family:** Supervised machine learning.  
    - **Metrics:** Not specified in local sources.  
    - **Limitation/pitfall:** Requires labeled data; may overfit to controlled conditions.  

17) **Skelly & Chizeck, “Real-time gait event detection for paraplegic FES walking.” IEEE TNSRE 2001.**
    - **Identifier:** UNVERIFIED.  
    - **Task target:** Real-time event detection for FES.  
    - **Sensors/placement:** Not specified in local sources.  
    - **Labels/ground truth:** Not specified in local sources.  
    - **Method family:** Not specified in local sources.  
    - **Metrics:** Real-time performance (details not in local sources).  
    - **Limitation/pitfall:** Real-time FES constraints may differ from smartphone settings.  

18) **Bae & Tomizuka, “Gait phase analysis based on a hidden Markov model.” Mechatronics 2011.**
    - **Identifier:** UNVERIFIED.  
    - **Task target:** Gait phase analysis.  
    - **Sensors/placement:** Not specified in local sources.  
    - **Labels/ground truth:** Not specified in local sources.  
    - **Method family:** HMM.  
    - **Metrics:** Not specified in local sources.  
    - **Limitation/pitfall:** Requires labeled sequences; HMM assumptions may limit adaptability.  

19) **Taborri et al., “Validation of inter-subject training for hidden Markov models applied to gait phase detection in children with cerebral palsy.” Sensors 2015.**
    - **Identifier:** UNVERIFIED.  
    - **Task target:** Gait phase detection with inter-subject HMM training.  
    - **Sensors/placement:** Not specified in local sources.  
    - **Labels/ground truth:** Not specified in local sources.  
    - **Method family:** HMM.  
    - **Metrics:** Inter-subject validation (details not in local sources).  
    - **Limitation/pitfall:** Population-specific; generalization to adults/smartphone unclear.  

20) **Fraccaro et al., “Real-world gyroscope-based gait event detection and gait feature extraction.” e-Health Telemedicine 2014.**
    - **Identifier:** UNVERIFIED.  
    - **Task target:** Event detection and feature extraction in real-world settings.  
    - **Sensors/placement:** Gyroscope (wearable).  
    - **Labels/ground truth:** Not specified in local sources.  
    - **Method family:** Not specified in local sources.  
    - **Metrics:** Not specified in local sources.  
    - **Limitation/pitfall:** Real-world variability; methodology details missing in local sources.  

21) **Hanlon & Anderson, “Real-time gait event detection using wearable sensors.” Gait & Posture 2009.**
    - **Identifier:** UNVERIFIED.  
    - **Task target:** Real-time gait event detection.  
    - **Sensors/placement:** Wearable sensors (type not specified in local sources).  
    - **Labels/ground truth:** Not specified in local sources.  
    - **Method family:** Not specified in local sources.  
    - **Metrics:** Not specified in local sources.  
    - **Limitation/pitfall:** Real-time design may bias thresholds to specific gait speeds.  

22) **Mannini & Sabatini, “Gait phase detection and discrimination between walking–jogging activities using hidden Markov models applied to foot motion data from a gyroscope.” Gait & Posture 2012.**
    - **Identifier:** UNVERIFIED.  
    - **Task target:** Phase detection + activity discrimination (walk vs jog).  
    - **Sensors/placement:** Gyroscope (foot motion).  
    - **Labels/ground truth:** Not specified in local sources.  
    - **Method family:** HMM.  
    - **Metrics:** Not specified in local sources.  
    - **Limitation/pitfall:** Activity shifts create distribution changes; foot-mounted sensor limits transfer.  

23) **Wang et al., “Accelerometry based classification of walking patterns using time-frequency analysis.” EMBS 2007.**
    - **Identifier:** UNVERIFIED.  
    - **Task target:** Walking pattern classification.  
    - **Sensors/placement:** Accelerometers (placement not specified in local sources).  
    - **Labels/ground truth:** Not specified in local sources.  
    - **Method family:** Time-frequency analysis.  
    - **Metrics:** Not specified in local sources.  
    - **Limitation/pitfall:** Classification may not directly localize events.  

24) **Tereso et al., “Detection of gait events and assessment of fall risk using accelerometers in assisted gait.” ICINCO 2014.**
    - **Identifier:** UNVERIFIED.  
    - **Task target:** Event detection + fall risk assessment.  
    - **Sensors/placement:** Accelerometers (placement not specified in local sources).  
    - **Labels/ground truth:** Not specified in local sources.  
    - **Method family:** Not specified in local sources.  
    - **Metrics:** Not specified in local sources.  
    - **Limitation/pitfall:** Assisted gait dynamics differ from free walking.  

25) **Kadoya et al., “A precise gait phase detection based on high-frequency vibration on lower limbs.” ICRA 2014.**
    - **Identifier:** UNVERIFIED.  
    - **Task target:** Gait phase detection using vibration sensing.  
    - **Sensors/placement:** High-frequency vibration sensors on lower limbs.  
    - **Labels/ground truth:** Not specified in local sources.  
    - **Method family:** Not specified in local sources.  
    - **Metrics:** Not specified in local sources.  
    - **Limitation/pitfall:** Specialized sensors differ from smartphone IMU.  

## Comparison Matrix (our method vs. representative literature)

| Row | Paper (short) | Typical task | Sensors/placement | Labels/GT | Method family | Key limitation vs our work | Our method contrast |
|---|---|---|---|---|---|---|---|
| 1 | Taborri 2016 review | Survey of partitioning methods | Mixed sensors | Mixed | Rule-based, HMM, ML | Most methods rely on labels or sensor-specific heuristics | We use **label-free proxies** with falsification/learnability gates |
| 2 | Zijlstra & Hof 2003 | Spatio-temporal estimation | Trunk accel | Treadmill GRF | Heuristic/model-based | Assumes biomechanical model; placement sensitivity | We avoid mapping to IC/TC without GT; use **proxy discovery** |
| 3 | Jasiewicz 2006 | Event detection (SCI + able-bodied) | Accel/gyro | Not specified | Not specified | Population variability; unclear generalization | We validate via **cross-speed & null controls** |
| 4 | Selles 2005 | IC/TC timing | Accel | Not specified | Not specified | Likely tuned to amputees | We emphasize **falsifiable gates** across speeds |
| 5 | Lau & Tong 2008 | Event ID in drop foot | Accel+gyro | Not specified | Not specified | Clinical population specificity | Our method is **label-free** and tests learnability |
| 6 | Mannini & Sabatini 2011 | Gait segmentation | Foot gyro | Not specified | HMM | Requires labeled HMM training | We use **self-consistency + learnability** without labels |
| 7 | Taborri 2014 | Gait phases | IMU network | Not specified | HMM | Multi-sensor dependency | Smartphone-like single-IMU focus |
| 8 | Williamson & Andrews 2000 | Event detection for FES | Accel | Not specified | Supervised ML | Label dependence | We avoid supervised labels; use **proxy gating** |
| 9 | Gouwanda 2015 | Real-time event detection | Gyro | Not specified | Not specified | Real-time constraints trade accuracy | We prioritize falsification and stability tests |
| 10 | Fraccaro 2014 | Real-world detection | Gyro | Not specified | Not specified | Real-world variability not falsified | We add **null controls** and **speed sanity** |
| 11 | Hanlon 2009 | Real-time detection | Wearables | Not specified | Not specified | Threshold fragility | We check **randomized negative controls** |
| 12 | Bae & Tomizuka 2011 | Phase analysis | Not specified | Not specified | HMM | Label need; modeling assumptions | We add **learnability gate** on proxies |

## Pitfalls → Actions (6–10 items)

1) **Over-claiming physiological IC/TC without ground truth.**  
   - **Action:** Explicitly label outputs as **event proxies**; only map to IC/TC when GT is present. Add a “no-physiology-claim” check in every experiment.

2) **Sensor placement sensitivity and orientation drift.**  
   - **Action:** Add **axis-vs-magnitude ablation** and **orientation-robust transforms**. Report cross-session stability for each axis and for magnitude.

3) **Speed dependence hidden by normalization.**  
   - **Action:** Enforce **cadence/IPI monotonicity** gate (slow > normal > fast), plus cross-speed template consistency tests.

4) **Threshold heuristics validated only on controlled treadmill data.**  
   - **Action:** Include **real-world segments** and compare against treadmill or lab segments; report failure cases and quantify robustness drop.

5) **Lack of falsification/negative controls.**  
   - **Action:** Use **null-calibrated negative controls** (random seeds; corr_random_abs_p99, rms_ratio_p05) to prevent spurious proxies.

6) **Overfitting to a single dataset / subject.**  
   - **Action:** Use **held-out session learnability** gate; report generalization across subjects and sessions.

7) **Opaque proxy definitions that are not reproducible.**  
   - **Action:** Provide **operational rules** and fixed gates (template cross-speed consistency, cadence sanity, random controls).

8) **Reporting only detection accuracy without timing error distributions.**  
   - **Action:** Report **timing error histograms** (even for proxy vs proxy alignment) and sensitivity to window length.

## Novelty Claim (defensible)

**What is new:**  
- A **label-free event-proxy discovery protocol** that uses **falsifiable gates** (cross-speed shape consistency, cadence/IPI sanity, null-calibrated negative controls) and a **learnability gate** (simple model must learn the proxy on held-out sessions).  
- The focus on **event proxies** rather than asserting physiological IC/TC without ground truth, making the claims deliberately conservative and testable.  

**What is not new:**  
- Use of IMU signals, peak/zero-crossing heuristics, band-pass filtering, HMMs, and phase-based analyses (all well-established in gait partitioning literature).  
- The basic idea that gait events leave repeatable structure in IMU signals (e.g., trunk accelerations).  

## Baselines to Add (3–5, fairness-focused)

1) **Classical rule-based peak detection baseline** (accelerometer or gyroscope extremum + refractory period).  
2) **HMM-based gait phase detector** (e.g., simple 2–4 state HMM over a foot or trunk axis).  
3) **Time-frequency ridge baseline** (CWT ridge maxima in gait band).  
4) **Template-matching baseline** (cross-correlation with a canonical step template).  
5) **Unsupervised phase baseline** (Hilbert transform phase crossings in gait band).  

---

## Source Notes (local)

- The bibliography entries and constraints are based on the **Taborri et al. 2016 systematic review** and the **Zijlstra & Hof 2003** paper available in the local repo.  
- Some per-paper fields are not described in the local sources and therefore marked as “Not specified in local sources.”
