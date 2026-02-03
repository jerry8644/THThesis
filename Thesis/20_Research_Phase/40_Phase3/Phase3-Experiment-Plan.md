# Phase 3 Experiment Plan (Engineering-Research Defensible)

## 1) Goal and Research Question
**Goal.** Demonstrate that Phase2D proxies are *learnable* as training targets from available sensor/context features, without claiming that the proxies are identical to IC/TC. The aim is to test whether models can reliably predict Phase2D proxy signals under careful controls and minimal compute. This strengthens the thesis by showing that the proxy signals are stable, predictable, and sensitive to design choices.

**Research question.** To what extent can lightweight models learn Phase2D proxy targets from session-level features, and how robust are these predictions across users and tasks?

**Key constraint.** We do **not** assert identity between Phase2D proxies and IC/TC. We only evaluate *predictability and stability* of the proxies themselves.

---

## 2) Datasets and Splits (Session-Level)

### 2.1 Datasets
Use the existing Phase2D dataset(s) as recorded in the thesis repository (sensor streams, timestamps, and any session metadata). If multiple tasks/conditions exist, keep each as a separate dataset and also create a pooled dataset for robustness checks.

**Required inputs (per session):**
- Raw or preprocessed sensor features used in Phase2D.
- Phase2D proxy labels at a consistent window length.
- Session metadata: participant ID, task condition, date/time.

### 2.2 Splits (Session-Level Only)
All splits are **session-level** to prevent leakage via overlapping windows.

**Primary split: Leave-One-Session-Out (LOSO).**
- For each dataset, train on all sessions but one, test on the held-out session.
- Repeat for all sessions. Report mean and variance.

**Secondary split: Leave-One-Participant-Out (LOPO), optional if participants ≥ 5.**
- Train on all sessions from all participants except one participant’s sessions.
- Test on that participant’s sessions.

**No window-level random splits** in any reported results.

---

## 3) Phase2D Proxies as Training Targets

### 3.1 How Proxies Become Targets
Phase2D proxies are computed per session and/or per window (e.g., 10–30s windows) using the Phase2D pipeline (existing code). These proxy values serve as **regression targets** (or binary/ordinal targets if thresholds are already defined). The model is trained to predict the proxies from sensor/context features only.

**Key statement for thesis:**
> “Phase2D proxies are treated as *operational training targets* to test learnability. We do not claim they are identical to IC/TC, only that models can learn to reproduce these proxy signals from sensor data.”

### 3.2 Learnability Evaluation (No Identity Claim)
We define *learnability* as:
- The model’s ability to predict Phase2D proxy values above trivial baselines across **session-level** splits.
- The model’s stability across datasets/participants.

We do **not** interpret strong performance as proof of IC/TC identification. It only indicates that proxies are consistent and learnable.

---

## 4) Baselines, Models, and Ablations

### 4.1 Baseline Models (Minimal Compute)
1. **Mean Predictor (session-agnostic):** always predicts training-set mean of the proxy.
2. **Last-Value / Persistence:** predicts previous window’s proxy (for time-series windows).
3. **Linear Regression / Ridge Regression:** minimal parametric baseline.
4. **Random Forest Regressor (small, shallow):** optional, limit depth to keep compute small.

### 4.2 Primary Model
- **Lightweight MLP or XGBoost (tiny configuration).**
- Use fixed, small hyperparameter grid to avoid heavy search.

### 4.3 Ablations
1. **Feature ablation:** remove each feature group (e.g., motion, audio, interaction) to assess contribution.
2. **Temporal context ablation:** remove temporal lag features, use only current window.
3. **Proxy computation ablation:** if multiple proxy variants exist (e.g., smoothed vs. raw), compare predictability.
4. **Window size ablation:** compare one smaller (e.g., 5s) vs one larger (e.g., 30s) window.

---

## 5) Evaluation Metrics
Use **regression** metrics unless proxies are binarized.

**Core metrics:**
- **MAE** (mean absolute error)
- **RMSE**
- **R²** (report with caution; negative values allowed)

**Optional metrics:**
- **Spearman’s ρ** for monotonic association.
- **Calibration plots** for proxy predictions.

Report mean ± std across LOSO folds; include LOPO if used.

---

## 6) Failure Modes and Sanity Checks

### 6.1 Failure Modes
- **Data leakage via overlapping windows:** can inflate results.
- **Participant ID leakage:** models can memorize user-specific patterns.
- **Proxy instability:** proxies vary due to noise rather than signal.
- **Task imbalance:** one task dominates, masking poor generalization.
- **Small-sample overfitting:** too many features vs few sessions.

### 6.2 Sanity Checks (Negative Controls)
1. **Label shuffle test:** randomly permute proxy labels within each session; performance should collapse to baseline.
2. **Time-shift test:** shift proxy targets by a large lag (e.g., +5 windows); performance should degrade.
3. **Feature randomization test:** randomly permute feature vectors; performance collapses.
4. **Leakage check:** train on windows from session and test on same session is **prohibited**; include explicit check script to fail if session IDs overlap.

---

## 7) Minimal, Executable Plan (Low Compute)

1. **Data preparation**
   - Produce session-level dataset tables: features, proxy targets, metadata.
   - Verify no overlapping session IDs across train/test.

2. **Model training and evaluation**
   - Train baseline models + primary model across LOSO (and optional LOPO).
   - Run ablations with fixed hyperparams; no large search.

3. **Reporting**
   - Summarize metrics per proxy target and per dataset.
   - Include failure mode checks and negative control outcomes.

**Expected runtime:** feasible on a laptop/VM with small datasets (no GPU required).

---

## 8) Deliverables (for the thesis)
- Table: metrics for each model and proxy across LOSO folds.
- Figure: feature ablation impact on proxy learnability.
- Appendix: negative control results and leakage checks.
- Clear wording on **learnability** vs **identity** to avoid overclaiming.
