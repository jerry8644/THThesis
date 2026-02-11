# Phase 3: HS/TO Validation Plan Without Force Plates

## Purpose
This plan describes how to obtain **reference HS/TO events** without force plates for this repo’s smartphone-based pipeline. The goal is to quantify **timing alignment** between predicted HS/TO events and reference events so we can make defensible claims about accuracy and limitations.

> **Key terminology**
> - **Gold labels**: true ground truth from force plates or equivalent lab-grade sensors.
> - **Silver labels**: proxy references derived from another model or non-lab sensors (e.g., wearable footswitch, insoles, vision). These are *not* ground truth and must be treated carefully.

---

## 1) Why another model’s predictions are NOT ground truth
Using a different model’s predictions as labels creates **silver labels**, not ground truth, because:

1. **Shared model bias**: If both models use similar assumptions (e.g., periodic gait), errors may be correlated rather than independent.
2. **Error propagation**: Any systematic delay/offset in the reference model becomes baked into our evaluation.
3. **Domain mismatch**: A model trained on different placements, walking conditions, or populations may be miscalibrated for pocket IMU data.
4. **No physical reference**: Without a physically grounded signal (force plate, contact sensor, video-labeled contact), the reference is only a *model hypothesis*.

### How to use silver labels safely
Silver labels can be used **only** for **comparative or sanity-check** evaluation, with explicit caveats:
- **Use cases**: pipeline debugging, relative comparisons between models, threshold tuning, coarse timing bounds.
- **Not valid for absolute claims**: do *not* claim biomechanical accuracy or true gait-event correctness.
- **Mitigations**:
  - Quantify uncertainty (e.g., report tolerance windows and error distributions).
  - Cross-check on a small gold/silver hybrid subset if possible.
  - Explicitly label outputs as “silver-reference agreement”.

---

## 2) Routes to obtain HS/TO references (ranked by rigor & effort)

### **Route A (highest rigor, higher effort)** – Use open datasets with true gait-event ground truth
**Goal**: Evaluate on datasets that provide lab-grade or sensor-based ground-truth HS/TO.

**Candidate datasets** (examples with URLs and ground-truth signals):

1) **FDA CDRH Open-Access Wearables Dataset (smartphone IMU + pressure-sensing walkway contact)**
   - FDA landing: https://cdrh-rst.fda.gov/open-access-wearables-dataset-evaluate-factors-impacting-accuracy-smartphone-gait-metrics
   - Synapse landing: https://www.synapse.org/Synapse:syn51664250
   - Sample ZIP mirror: https://github.com/dbp-osel/wearables-for-gait-synchronized-smartphone-imu-and-walkway-data
   - Direct sample ZIP: https://raw.githubusercontent.com/dbp-osel/wearables-for-gait-synchronized-smartphone-imu-and-walkway-data/main/SAMPLERAWDATA.zip
   - Ground-truth: **pressure-sensing walkway** provides **Left/Right foot contact** (contact edges ≈ HS/TO).
   - Placement: **lower back + right thigh** (not pocket), but it is still the best “phone IMU + external contact reference” dataset we currently have.
   - Local pilot artifacts: see `/Users/jerry/Desktop/THThesis/results/phase3/phase3_routeA_fda_pilot_report.md`.

2) **WearGait-PD (multi-IMU + instrumented insoles / walkway; clinical gait)**
   - URL: https://physionet.org/content/weargaitpd/
   - Ground-truth: **foot contact reference** from instrumented insoles / walkway (dataset-specific; use as HS/TO reference).
   - Smartphone-in-pocket match: **No** (wearables, not phone). Still very useful as gold-ish reference for event timing.

3) **Open gait datasets with instrumented insoles or footswitches**
   - Example URL: https://physionet.org/ (search for datasets with **footswitch** or **instrumented insole** ground truth)
   - Ground-truth: **footswitch contact** or **pressure insole** (binary contact; sometimes heel/toe timing).
   - Smartphone-in-pocket match: **Sometimes** if IMU data is also provided; usually **No** if only foot sensors.

> **Note:** We must verify exact signals per dataset (force plates vs insoles vs mocap) during download. The goal is to use at least one dataset with **force plate or footswitch contact** to define gold labels.

**Pros**: True ground truth for HS/TO; strong evidence.  
**Cons**: Placement mismatch; extra effort to align with smartphone signals or to adapt training.

---

### **Route B (medium rigor, medium effort)** – Replicate a published smartphone model using open data
**Goal**: Train or re-implement a known smartphone-in-pocket HS/TO model on open data with available references.

- Pick a published smartphone gait-event paper that reports HS/TO detection (even if their reference is not force plates).
- Find **open datasets** with similar sensors (phone IMU, pelvis IMU) and **event annotations** (even if derived from footswitch/insoles).
- Re-train/replicate the model and **benchmark our pipeline against their reported performance** and their event labels.

**Pros**: Closer to smartphone-in-pocket domain; pragmatic.  
**Cons**: Reference may be silver (not force plate); still not true ground truth.

---

### **Route C (lowest rigor, lowest effort)** – Minimal manual video/audio alignment
**Goal**: Use synchronized **video or audio** to manually annotate HS/TO for a small set of trials.

- Record short walking clips with phone IMU and video (or audio of footsteps).
- Manually annotate HS/TO in video frames or audio peaks.
- Align timestamps with phone IMU (using clap sync or visible motion).

**Pros**: Fast, low cost, no lab equipment.  
**Cons**: Manual error, limited scale, lower temporal precision.

---

## 3) Evaluation criteria for alignment
To evaluate predicted HS/TO events against reference events:

### Metrics
1) **Tolerance window**: define a ±Δt window (e.g., **±50 ms** or **±100 ms**) around each reference event.
2) **Timing error distribution**: report **mean, median, std**, and **percentiles** (P10/P90) of time offsets.
3) **Event detection F1**: treat predictions within the tolerance window as true positives; compute precision, recall, F1.
4) **Bias and drift**: report average signed offset (systematic lag/lead).

### Interpretation / claims
- **If passes** (F1 > 0.9 within ±50–100 ms and low bias):
  - Claim: “Our model aligns with reference events within X ms under these conditions.”
  - Limit: Only valid for dataset conditions and sensor placement.
- **If fails** (low F1 or large bias):
  - Claim: “Current model does not reliably align with reference events; requires calibration or revised features.”
  - Action: prioritize domain adaptation or revise thresholds.

---

## 4) Execution checklist (local-first pipeline)
Use the following pipeline structure; store all artifacts under `/Users/jerry/Desktop/THThesis/results`.

### Step 1: Download data (local only)
- Create dataset folder: `/Users/jerry/Desktop/THThesis/results/phase3_hsto_validation/raw/<dataset_name>`
- Download and verify checksums.

### Step 2: Parse & normalize
- Convert raw files to standardized CSV/NPZ:
  - `/Users/jerry/Desktop/THThesis/results/phase3_hsto_validation/parsed/<dataset_name>`
- Ensure consistent timebase and units.

### Step 3: Event extraction (reference)
- Extract HS/TO from ground truth signal (force plate contact, footswitch, insole).
- Save reference events:
  - `/Users/jerry/Desktop/THThesis/results/phase3_hsto_validation/reference_events/<dataset_name>/events.json`

### Step 4: Model run & prediction
- Run our pipeline on the IMU streams.
- Save predictions:
  - `/Users/jerry/Desktop/THThesis/results/phase3_hsto_validation/predictions/<dataset_name>/events.json`

### Step 5: Alignment + evaluation
- Compute alignment metrics (tolerance window, timing error, F1).
- Save metrics and plots:
  - `/Users/jerry/Desktop/THThesis/results/phase3_hsto_validation/eval/<dataset_name>/metrics.json`
  - `/Users/jerry/Desktop/THThesis/results/phase3_hsto_validation/eval/<dataset_name>/timing_error_hist.png`

### Step 6: Report
- Summarize results in a markdown report:
  - `/Users/jerry/Desktop/THThesis/results/phase3_hsto_validation/report.md`
- Include dataset summary, alignment metrics, and limitations.

---

## 5) Recommendation
1) **Start with Route A** on at least one dataset with **true contact ground truth** (force plate or footswitch) even if placement mismatch, to establish a rigorous upper bound.
2) **Add Route B** to test domain relevance and compare with published smartphone results.
3) **Fallback to Route C** for quick qualitative checks or when dataset access is blocked.

This plan ensures we can make transparent, defensible claims about HS/TO accuracy without force plates while clearly separating **gold vs silver** validation.
