# Phase 3 — Learning-Based Refinement (from Phase2 event proxies)

This chapter is the bridge from Phase 2 (label-free event proxy selection) to Phase 4 (evaluation). The core question is:

> Can we turn a **label-free event proxy** into a **learnable training target**, and then train a model that produces a more robust proxy (or a refined event signal) than the raw heuristic?

We explicitly do **not** claim “IC/TC physiological events” here unless we later add ground-truth validation.

---

## 1) Inputs from Phase 2 (what we decided)

### 1.1 Phase 2D decision baseline (falsifiable gate)
We keep an event proxy only if it is:
- **Cross-speed template-consistent** (shape is stable across slow/normal/fast)
- **Cadence/IPI sane** (slow > normal > fast)
- **Not explainable by chance alignment**, using calibrated null distributions (many random seeds)

Decision + novelty positioning:
- `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/30_Phase2/Phase2D/Phase2D-Related-Work-and-Novelty.md`

### 1.2 Proxies selected for Phase 3
Main / strongest (learnability + stability):
- `derivative_phase (magnitude)` — best learnability on our data

Secondary / complementary (still strong):
- `emd_zero_crossing (magnitude)` — strong and interpretable; also beats a bandpass-only baseline in our learnability ablation

Optional backups (only if we need extra diversity later):
- `highband_energy_peaks (axis:x)` — energy/impact style proxy (works but higher null-risk than the mainline)
- `spectral_entropy_minima (magnitude)` — “regularity moment” proxy (moderately learnable; not as clean as mainline)

Not recommended for Phase 3 (based on learnability):
- `masked_pca_recon_minima (magnitude)` — weak learnability in our current setup

Calibration evidence (50 random seeds):
- `/Users/jerry/Desktop/THThesis/results/phase2/phase2D_null_calibration_run_20260122_1/null_summary.md`

---

## 2) Phase 3 “learnability gate” (sanity check before building a bigger model)

### 2.1 Why we need this
Even if an event proxy looks stable (Phase 2), it may still be useless for learning if:
- the proxy depends on subtle global statistics that a local window model cannot see, or
- the proxy is too noisy/inconsistent at the sample level.

So before building a heavy Phase 3 model, we run a minimal test:
- Convert proxy events into **binary labels** (within a tolerance window around each event).
- Train a simple classifier on windowed IMU magnitude.
- Validate on held-out sessions (`Data 3`) to avoid self-overfitting.

### 2.2 What we ran (local)
Overnight sweep (logistic regression, many configs):
- `/Users/jerry/Desktop/THThesis/results/phase3/phase3_overnight_20260123_002154/summary.md`

The best AUC we observed:
- `derivative_phase_magnitude`: **AUC=0.967** (tol=0.07s, win=0.40s)
- `emd_zero_crossing_magnitude`: **AUC=0.951** (tol=0.07s, win=0.40s)

Negative control behaved correctly:
- `random_events_like_emd`: best AUC around **0.50** and **F1=0**, i.e., not learnable as a meaningful target.

Interpretation:
- The selected proxies are not only “stable-looking”; they are also **learnable** from local windows, which makes Phase 3 viable.

Latest fixed-config MVP (tol=0.05s, win=0.30s, 5 seeds; with stratified random control):
- `/Users/jerry/Desktop/THThesis/results/phase3/phase3_mvp_fixed2_20260126_211416`
  - `derivative_phase_magnitude`: AUC ≈ **0.955**
  - `emd_zero_crossing_magnitude`: AUC ≈ **0.934**
  - `random_events_like_emd`: AUC ≈ **0.495** (near chance)

Full ablation (same config; includes energy + entropy + masked-PCA backups):
- `/Users/jerry/Desktop/THThesis/results/phase3/phase3_full_ablation_20260126_211459/summary.md`

---

## 3) Ablation: “Is EMD actually doing anything beyond bandpass + zero-crossing?”

To avoid a weak novelty claim (“it’s just bandpass + zero-cross”), we tested a direct baseline:
- `bandpass_zero_crossing_magnitude` (same gait-band filter, no EMD sifting)

Results (fixed tol=0.05s, win=0.30s, 5 random seeds):
- `/Users/jerry/Desktop/THThesis/results/phase3/phase3_ablation_bpzc_20260123_005626/summary.md`

Key outcome:
- `emd_zero_crossing_magnitude` learnability is higher than the bandpass-only baseline (AUC ~0.93 vs ~0.896 in this setting).
- Random controls remain near chance.

Null-calibration evidence (to avoid “the null also aligns sometimes” criticism):
- EMD null calibration (50 seeds): `/Users/jerry/Desktop/THThesis/results/phase2/phase2D_null_calibration_run_20260122_1/null_summary.md`
  - `emd_zero_crossing (magnitude)`: `corr_random_abs_p99=0.210`, `rms_ratio_p05=7.01`, `ipi_ok_rate=1.00`
- Bandpass baseline null calibration (50 seeds): `/Users/jerry/Desktop/THThesis/results/phase2/phase2D_null_calibration_bpzc_20260123_013847/null_summary.md`
  - `bandpass_zero_crossing (magnitude)`: `corr_random_abs_p99=0.345`, `rms_ratio_p05=7.28`, `ipi_ok_rate=0.00`

Interpretation:
- The **protocol** (Phase2D gates + null calibration + learnability) is still the main contribution,
- but EMD-based proxy also shows a measurable benefit vs a simple baseline in learnability.

---

## 4) What Phase 3 should become (actual learning-based refinement)

Given the proxies are learnable, Phase 3 can now do one (or both) of the following:

### 4.1 Proxy distillation / denoising
Train a model to predict “event-probability over time” from IMU windows using proxy-derived targets.
Then use the model output as a smoother, more robust event signal than the raw heuristic.

We already prototyped this using the same numpy logreg “student” trained on `derivative_phase_magnitude`, then applied to all datasets:
- `/Users/jerry/Desktop/THThesis/results/phase3/phase3_refine_logreg_20260126_211913/refined/README.md`
- Cross-speed template correlation of the student-predicted events is high:
  - slow/normal ≈ **0.88**
  - slow/fast ≈ **0.90**
  - normal/fast ≈ **0.97**

**Update (current default refined config, aligns with our A-route decision):**
- Refined events output (min-sep + smoothing tuned to recover cadence monotonicity):
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_refined_derivative_main_latest/README.md`
  - Config: `half_window_sec=0.30`, `smooth_sec=0.05`, `min_sep_sec=0.40`
- Teacher-vs-student sanity (Phase2D-style gates):
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_refine_eval_derivative_main_latest_v2/summary.md`
  - Key: `ipi_ok=True` is restored (slow > normal > fast), so refined events behave like “one-per-step anchors” rather than over-triggering.

**Route A mapping (do not over-claim HS/TO):**
- FDA walkway contact edges show that our Phase2D proxies behave more like *phase anchors* than 1-to-1 HS/TO detectors:
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_routeA_fda_phase_mapping_report.md`

### 4.2 Multi-proxy teacher ensemble (optional)
Use `emd_zero_crossing` as main teacher and `derivative_phase` as a secondary constraint:
- Encourage agreement where both teachers align.
- Downweight regions where teachers disagree or where null-risk indicators are high.

---

## 5) Immediate next steps (engineering checklist)
- Pick a default labeling configuration (`tol_sec`, `win_half_sec`) from the learnability sweep and lock it.
- Add a small Phase 3 model (start simple): 1D CNN/TCN or even a stronger linear baseline, then compare.
- Define Phase 4 evaluation: stability + (optional) limited physiological plausibility checks.

### 5.1 Minimal HS/TO plausibility check (sparse gold subset; no full labeling)
If we want to discuss **HS/TO alignment** (even cautiously), we need at least *some* direct evidence.
We do **not** label the whole dataset; we label a tiny subset and report timing error distributions.

Workflow (local):
- Build a default segment list (slow/normal/fast; short mid-section clips): `scripts/phase3_hsto_build_sparse_gold_segments.py`
- Generate per-segment “label packets” (slice CSV + optional plot + empty labels.csv): `scripts/phase3_hsto_make_labeling_packets.py`
- Fill `labels.csv` manually (HS/TO times; ±50–80ms tolerance is acceptable for the first pass).
- Evaluate teacher vs student peaks against sparse labels: `scripts/phase3_hsto_eval_sparse_gold.py`

Convenience wrapper:
- `scripts/phase3_hsto_quickstart.sh`
