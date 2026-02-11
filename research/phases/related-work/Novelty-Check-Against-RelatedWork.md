# Novelty / Overlap Audit: Phase2D Label-Free Event-Proxy Discovery + Phase3 Learnability Gate

**Scope of this audit:** Compare our **Phase2D label-free event-proxy discovery** (null-calibrated gates, cross-speed template gate) and **Phase3 learnability gate** against **nearest-neighbor literature** with *verified* identifiers from local sources.

**Verified sources used (local-PDF-backed when possible):**
- Taborri et al., *Gait Partitioning Methods: A Systematic Review* (Sensors 2016). DOI: 10.3390/s16010066. URL: https://doi.org/10.3390/s16010066
- Zijlstra & Hof, *Assessment of spatio-temporal gait parameters from trunk accelerations during human walking* (Gait & Posture 2003). DOI: 10.1016/S0966-6362(02)00190-X. URL: https://doi.org/10.1016/S0966-6362(02)00190-X
- *Benchmarking of IMU-Based Gait Event Detection Algorithms Across Diverse Terrain Conditions* (IEEE TNSRE 2025). DOI: 10.1109/TNSRE.2025.3596319. URL: https://doi.org/10.1109/TNSRE.2025.3596319
- *Robust Real-Time Gait Event Detection Across Diverse Activities Using a Single IMU* (IEEE TIM 2025). DOI: 10.1109/TIM.2025.3643042. URL: https://doi.org/10.1109/TIM.2025.3643042
- *Self-Supervised Gait Event Detection from Smartphone IMUs for Human Performance and Sports Medicine* (Applied Sciences 2025). DOI: 10.3390/app152211974. URL: https://doi.org/10.3390/app152211974
- *Accuracy and Inter-Subject Variability of Gait Event Detection Methods Based on Optical and Inertial Motion Capture* (Sensors 2025). DOI: 10.3390/s25247652. URL: https://doi.org/10.3390/s25247652
- *Accurate detection of gait events using neural networks and IMU data mimicking real-world smartphone usage* (2024). DOI: 10.1080/10255842.2024.2423252. URL: https://doi.org/10.1080/10255842.2024.2423252

---

## 1) Overlap matrix (nearest-neighbor papers)

**Legend:** ✓ = explicitly present; ◐ = partial/implicit; ✗ = absent/not a focus.

| Paper | Label-free event-proxy discovery | Null-calibrated negative controls (P99/P05) | Cross-speed/condition invariance as a gate | Learnability gate (Phase3 readiness) | What they do that we don’t | What we do that they don’t |
| --- | --- | --- | --- | --- | --- | --- |
| **Taborri et al., 2016 (systematic review)** | ✗ (focus on labeled/ground-truth event detection & phase partitioning) | ✗ | ✗ | ✗ | Broad taxonomy of gait partitioning methods; summarizes sensor placements, algorithm families, and typical evaluation practice. | We formalize a **label-free proxy discovery protocol** with explicit falsification gates (null-calibration + cross-speed template invariance + cadence sanity) and a **learnability gate** before model training. |
| **Zijlstra & Hof, 2003** | ◐ (shows trunk acceleration encodes repeatable event-like structure; uses model-based estimation) | ✗ | ✗ | ✗ | Demonstrates trunk accelerometer signals can estimate spatio-temporal gait parameters with ground-truth validation. | We **avoid claiming IC/TC identity**, and instead use **proxy discovery + falsification + learnability gate** with **null-calibrated thresholds** under no labels. |
| **IEEE TNSRE 2025 terrain benchmark** | ✗ | ✗ | ◐ (evaluates across many terrains, but as evaluation axis, not as an acceptance gate for proxy selection) | ✗ | Strong evidence that condition changes break many GED methods; uses GT to quantify degradation. | We use condition change (speed) as a **hard gate** during proxy acceptance and we calibrate chance alignment via null distributions before any learning claim. |
| **IEEE TIM 2025 single-IMU robustness** | ✗ | ✗ | ◐ (evaluates many activities/conditions, but not as a falsification protocol) | ✗ | Real-time system framing + GT-timing evaluation across many conditions. | Our novelty is upstream: proxy discovery under no labels + falsification via null calibration and conservative tails; then learnability gate. |
| **Applied Sciences 2025 (smartphone SSL GED)** | ✗ (still targets labeled HS/TO) | ✗ | ◐ (studies dataset/placement shifts, but not via null calibration) | ◐ (implicit: learns targets; no explicit “is target learnable” gate framed as a decision step) | Strong ML pipeline for GED with SSL pretraining and label-efficiency studies. | We define **what target should be** (robust proxy) and require falsification before training; SSL becomes optional in Phase3 once the target is defensible. |
| **Sensors 2025 (inter-subject variability; OMC vs IMU)** | ✗ | ✗ | ◐ (reports variability; may include condition differences) | ✗ | Emphasizes dispersion/CoV and variability in timing accuracy against force plates. | We adopt the same reliability mindset but for label-free proxy discovery: conservative tail stats (P05/P99) + null calibration. |
| **CMBBE 2024 (phone realism, supervised)** | ✗ | ✗ | ◐ (may consider different phone carrying modes) | ✗ | Demonstrates feasibility of phone-like IMU GED under labels. | We do not rely on labels; instead we construct and falsify proxies and only then ask “can a model learn it?” under strict splits. |

**Nearest-neighbor takeaway:** The closest prior work **establishes that trunk IMU signals contain event-like structure and supports rule/heuristic estimation**, but does **not** operationalize our **label-free discovery + falsification protocol** or **learnability gate**. The systematic review shows the broader literature is dominated by **labeled or rule-based detectors**, not a calibrated, label-free proxy selection process.

---

## 2) Safe vs unsafe novelty claims

### ✅ Safe claims (supported by the audit)
1. **Protocol-level novelty:** We introduce a **label-free event-proxy discovery + falsification protocol** with explicit acceptance criteria, rather than claiming IC/TC detection. (No equivalent protocol is described in the nearest-neighbor papers.)
2. **Null-calibrated gating:** We use **multi-seed null calibration (P99/P05)** to control false discovery from periodic signals, rather than a single random shuffle or ad-hoc negative control.
3. **Cross-speed template gate as a design constraint:** We require **template shape consistency across speeds** as a *gate* for proxy acceptance, not just as a post-hoc evaluation.
4. **Learnability gate:** Before building a complex model, we require that a simple model can learn the proxy labels on held-out sessions—**a practical readiness check** missing from the reviewed literature.

### ⚠️ Unsafe claims (avoid over-claiming)
1. **“First to detect gait events from trunk IMU”** — unsafe because Zijlstra & Hof (and much prior work surveyed by Taborri et al.) already show event-related structure in trunk signals.
2. **“First to use peaks/zero-crossings/phase crossings for gait events”** — unsafe; these are classic techniques.
3. **“First label-free method”** — unsafe, because prior work includes heuristic methods that do not require extensive learning but still rely on ground-truth validation; also the review implies a long history of rule-based detectors.
4. **“Our proxy equals IC/TC”** — unsafe without explicit ground-truth alignment.

---

## 3) Recommended wording for thesis contribution bullets

> **Contribution 1 (protocol):** We propose a **label-free event-proxy discovery protocol** for gait IMU signals that treats candidate proxies as *hypotheses* and subjects them to falsification via **cross-speed template invariance**, **cadence/IPI sanity**, and **null-calibrated negative controls**.

> **Contribution 2 (null calibration):** We introduce **multi-seed null calibration (P99/P05)** to quantify chance-alignment risk in periodic signals and to set **decision thresholds** for proxy acceptance.

> **Contribution 3 (learnability gate):** We add a **learnability gate** that tests whether a simple model can learn the proxy labels on held-out sessions before committing to more complex modeling.

> **Contribution 4 (scope clarification):** We explicitly avoid claiming physiological event identity (IC/TC) without labels, positioning the output as a **robust training target** rather than a definitive event detector.

---

## 4) Notes for future expansion
- If additional papers are to be included, ensure each has a **verified DOI/URL** and is present in the local PDF audit (`/Users/jerry/Desktop/THThesis/results/related_work/related_work_pdf_audit.md`) before using it for claims.
- For anything we cannot download (publisher blocks), we can still cite at the DOI landing-page level, but we must label it clearly as “metadata-only” (not read).
