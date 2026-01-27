# Related Work (Skeleton)

## 1. Scope and framing for IMU gait events and gait phase
This section reviews IMU-based methods for (i) discrete **gait event detection** (GED; e.g., heel-strike/initial contact and toe-off/terminal contact) and (ii) continuous **gait phase estimation** (tracking where a person is within the gait cycle). These topics are central because they enable downstream applications (spatiotemporal gait parameters, segmentation for EMG/EEG, feedback/control) but are also highly sensitive to **sensor placement, orientation, and context changes**.

The broader wearable gait literature spans many sensors and tasks; here we focus specifically on event/phase inference and its evaluation practice (definitions, ground truth instrumentation, and robustness protocols), following established taxonomies in the wearable gait-partitioning literature. (https://doi.org/10.3390/s16010066)

---

## 2. Classical IMU event detection baselines
### 2.1 Trunk-acceleration heuristics and early approaches
Early approaches demonstrated that trunk (or near-center-of-mass) accelerations contain repeatable structure that can be used to estimate step timing and spatiotemporal parameters. These pipelines typically rely on simple signal features (peaks, zero-crossings, filtered components) and often assume relatively steady walking to maintain repeatability. (https://doi.org/10.1016/S0966-6362(02)00190-X)

### 2.2 Algorithmic pipelines: rule-based to supervised learning
Beyond hand-crafted heuristics, the literature includes a wide range of pipelines:
- **Rule-based** detectors with thresholds on acceleration/gyroscope features.
- **Probabilistic and sequence models** for phase/event transitions.
- **Supervised ML/DL** models (CNN/LSTM/temporal models) trained against labeled HS/TO or phase classes, typically using lab instrumentation or dataset-provided labels as references. (https://doi.org/10.1186/s12984-021-00828-0; https://doi.org/10.3390/s24041276; https://doi.org/10.3390/s24082390; https://doi.org/10.3390/s24082413)

A parallel line of work emphasizes **phase tracking / adaptive oscillators** and speed-adaptive phase estimation, often validated against treadmill or lab references. Recent “outdoor/unsupervised” claims also exist, but many still incorporate an indoor calibration or reference phase definition. (https://doi.org/10.3390/s23125500; https://doi.org/10.3390/s23198276; https://doi.org/10.1109/ACCESS.2022.3227344)

---

## 3. Event timing accuracy and ground-truth instrumentation
### 3.1 Instrumented mat / lab ground-truth paradigms
The dominant evaluation paradigm for GED/phase is **timing accuracy to a ground truth** reference, such as force plates/GRF, instrumented treadmills, pressure insoles, or instrumented mats, sometimes paired with motion capture. This paradigm naturally favors metrics like ms-level absolute timing error, RMSE, and tolerance-window matching for event detection. (https://doi.org/10.1186/s12984-024-01405-x)

With high-quality lab references, recent work reports strong performance even across cohorts: for example, an instrumented-mat setup reports near-perfect F1 with median absolute errors on the order of single-digit to tens of milliseconds depending on cohort and gait pathology. (https://doi.org/10.1186/s12984-024-01405-x)

### 3.2 Dispersion/variability beyond mean error
Beyond mean error, recent validation studies highlight that **dispersion and inter-subject variability** matter for practical reliability, especially when IMU-based event timing is used for segmentation or clinical inference; IMU methods can show substantially larger RMSE and variability than optical motion capture under force-plate reference. (https://doi.org/10.3390/s25247652)

---

## 4. Condition changes, terrain, and cross-context generalization
### 4.1 Degradation across terrains and contexts
Benchmarks across terrains and contexts provide strong evidence that “flat-only” or single-condition validation is misleading: many algorithms degrade when moving from flat to irregular terrains, motivating the need for condition-change evaluation as a first-class part of the protocol. (https://doi.org/10.1109/TNSRE.2025.3596319)

### 4.2 Cross-speed and cross-condition transfer
Cross-speed and cross-task studies show that event timing can shift and error patterns can change across conditions even when methods perform well in a nominal setting. These findings support treating cross-speed/cross-condition consistency not only as an evaluation axis but also as a design constraint when building deployable systems. (https://doi.org/10.1016/j.gaitpost.2020.06.004; https://doi.org/10.1016/j.gaitpost.2020.06.019; https://doi.org/10.1016/j.gaitpost.2024.07.047; https://doi.org/10.1016/j.gaitpost.2025.07.040)

---

## 5. Recent IMU event/phase work (2024–2025 snapshot)
Recent work expands GED/phase systems along multiple directions:
- **Richer rule-based systems** (e.g., fuzzy logic and multi-event pipelines) reported in sensors venues. (https://doi.org/10.1109/JSEN.2024.3406596)
- **Smartphone realism** studies that explicitly include hand/pocket carry modes and demonstrate feasibility under supervised framing. (https://doi.org/10.1080/10255842.2024.2423252)
- **Real-time and multi-condition robustness** studies across diverse activities/conditions, often relying on strong placement signals (e.g., foot IMU) and pressure-insole references. (https://doi.org/10.1109/TIM.2025.3643042)
- **Heuristic threshold pipelines** validated against lab references (force plates), which highlight that strong results may be tuning-sensitive and reference-dependent. (https://doi.org/10.1109/SII59315.2025.10870916)
(https://doi.org/10.1109/SWC62898.2024.00110; https://doi.org/10.1109/ICEE67339.2025.11213589)

An emerging trend is to reduce label requirements via representation learning (e.g., self-supervised pretraining) and to evaluate across datasets/devices. However, most such work still assumes a **predefined event/phase label space** and relies on dataset-provided labels or lab references for evaluation. (https://doi.org/10.3390/app152211974; https://doi.org/10.3390/s25206463; https://doi.org/10.3390/s24041155; https://doi.org/10.21203/rs.3.rs-1461319/v2; https://doi.org/10.1136/jnnp-2024-ehdn.151)

---

## 6. Gaps motivating Phase2D/Phase3
### 6.1 Limitations of label-dependent event supervision
Despite strong timing results, label-dependent pipelines face practical limitations in real deployment:
- High-quality labels typically require lab instrumentation and are costly to obtain at scale.
- Labels collected in one context may not transfer cleanly across placement, speed, activity, or terrain changes.
- “Unsupervised” in practice often still includes calibration phases or implicit label assumptions.
This motivates methods that can operate and adapt under limited or absent ground truth. (https://doi.org/10.1186/s12984-021-00828-0; https://doi.org/10.3390/s23198276; https://doi.org/10.1109/ACCESS.2022.3227344)

### 6.2 Lack of protocol-level robustness criteria
Another gap is that many pipelines optimize accuracy under a specific protocol, but do not formalize **falsification-style safeguards** against spurious detections arising from periodicity (chance alignment) or from overfitting to a single condition. The robustness and variability concerns emphasized in recent validation and benchmarking work motivate more conservative, protocol-level acceptance criteria. (https://doi.org/10.3390/s25247652; https://doi.org/10.1109/TNSRE.2025.3596319)

---

## 7. Our contribution: Phase2D/Phase3 (protocol-level novelty)
### 7.1 Protocol-level novelty statement (explicit)
We position our contribution at the **protocol level**: Phase2D/Phase3 is not only a model choice, but a **discovery-and-validation protocol** for producing a defensible training target under missing labels.

- **Label-free event-proxy discovery**: We generate candidate “event proxies” without claiming physiological identity (IC/TC), and treat them as hypotheses to be validated.
- **Falsification via multi-seed null calibration (P99/P05)**: We estimate how template-like random alignments can look under periodic signals, and reject proxies that do not exceed conservative null tails.
- **Cross-speed/condition invariance gate**: We require template-shape consistency across speeds/conditions as an acceptance gate (and extend the framing to phone-placement variation as a deployment requirement).
- **Learnability gate**: We require that a simple model can learn the proxy labels on held-out sessions/datasets before committing to more complex Phase3 modeling.

This framing emphasizes what is new (a falsifiable, label-free proxy selection protocol) while avoiding unsafe claims such as “first to detect gait events” or “proxy equals HS/TO” without ground truth.

### 7.2 Relationship to prior event/phase work
Compared to the dominant label-driven event/phase literature, our protocol shifts emphasis from “minimize event timing error to ground truth” to “under missing labels, prevent chance-alignment false discoveries and ensure cross-condition usability before training.” This is complementary to existing method families summarized in prior reviews and supervised pipelines. (https://doi.org/10.3390/s16010066; https://doi.org/10.1186/s12984-021-00828-0)

---

## 8. How our evaluation differs
Prior work largely evaluates GED/phase by timing accuracy against an instrumented reference. When such references exist, these metrics are essential. However, under missing labels we evaluate an additional axis: **proxy robustness**, including conservative null-calibrated risk (P99/P05 tails), cross-speed/condition invariance, and learnability on held-out sessions. This is a distinct criterion because a proxy can look stable (or even yield good average error under a narrow protocol) yet be unreliable under periodic chance alignment or condition shifts. (https://doi.org/10.1186/s12984-024-01405-x; https://doi.org/10.3390/s25247652)

We also treat cross-condition degradation as a gate, consistent with evidence that terrain and context shifts degrade many GED algorithms; this aligns protocol-level safeguards with what benchmarking studies reveal about real-world brittleness. (https://doi.org/10.1109/TNSRE.2025.3596319; https://doi.org/10.1016/j.gaitpost.2025.07.040)

---

## 9. Summary of positioning
In summary, the reviewed literature provides strong solutions for gait event/phase inference when ground truth is available and protocols are controlled, but leaves a gap for **missing-label, deployment-oriented** settings (smartphone carry variation, uncontrolled contexts). Phase2D/Phase3 fills this gap by introducing a label-free **event-proxy discovery protocol** with explicit falsification (multi-seed null calibration), cross-condition invariance gates, and a learnability gate—producing training targets that are defensible before model training under no-label constraints.
