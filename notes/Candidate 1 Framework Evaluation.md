# Candidate 1 Framework Evaluation

Candidate 1 = `derivative_phase_magnitude`

這份文件是把 Candidate 1 直接放進目前的 evaluation framework。

---

## Layer 1：Basis Quality

### 1. Landmark stability
- `supported`
- 客觀描述：
  - bandpassed magnitude 正波峰前約 `10.0 ms`
  - `IQR = 10.0 ms`
  - 約在正波峰前 `1.3%` 的週期位置
- 解讀：
  - Candidate 1 是一個位置穩定的 waveform landmark，不是亂跳的局部點

### 2. One-per-step sanity
- `supported`
- 現有 refined events 顯示：
  - slow：平均 `94.08` 點/段，`ipi_mean ≈ 0.633 s`
  - normal：平均 `104.92` 點/段，`ipi_mean ≈ 0.565 s`
  - fast：平均 `111.17` 點/段，`ipi_mean ≈ 0.534 s`
- 解讀：
  - event count 與 IPI 隨速度變化合理
  - 沒有出現明顯一步多點的失控現象

### 3. Speed consistency
- `supported`
- 現有 cross-speed template correlation：
  - slow-normal `0.984`
  - slow-fast `0.990`
  - normal-fast `0.990`
- 解讀：
  - Candidate 1 在不同速度下仍然是同一性質的點
  - 不是慢走一種點、快走另一種點

### 4. Interpretability
- `supported`
- 目前已能客觀描述成：
  - `Candidate 1 = bandpassed magnitude 正波峰前約 10 ms 的穩定相位點`

---

## Layer 2：Generalization Utility

### 5. Learnability
- `supported`
- pooled placements：
  - `AUC = 0.967`
  - `F1@0.5 = 0.833`
- robustness：
  - tolerance sweep：
    - `tol=0.03` AUC `0.928`
    - `0.05` AUC `0.949`
    - `0.07` AUC `0.965`
    - `0.10` AUC `0.977`
    - `0.15` AUC `0.952`
  - jitter control：
    - real-label AUC = `0.965`
    - jittered-label AUC = `0.819`
    - delta = `+0.145`
- 解讀：
  - Candidate 1 不只是可學，而且 learnability 對 tolerance 有一定穩定性
  - jitter control 也支持它不是只靠模糊週期區域

### 6. Cross-placement utility
- `supported`
- 現有 cross-placement 結果：
  - right pocket：AUC `0.973`, F1 `0.851`, template corr `0.943`
  - left pocket：AUC `0.971`, F1 `0.853`, template corr `0.957`
  - handheld：AUC `0.963`, F1 `0.823`, template corr `0.979`
  - bag：AUC `0.977`, F1 `0.866`, template corr `0.877`
- 解讀：
  - Candidate 1 在不同 smartphone placement 下仍然可學且可 refine

---

## Layer 3：Downstream Value Sufficiency + Physiological Diagnostic

### 7. Layer 3A: Cadence agreement
- `supported`
- 直接比較：
  - `cadence_refined`
  - `cadence_HS_ref`
- 結果：
  - median absolute relative error = `2.42%`
  - IQR abs relative error = `3.23%`
  - mean signed error = `+0.69 steps/min`
  - Pearson correlation = `0.952`
- 解讀：
  - refined Candidate 1 算出的 cadence 已足夠接近 HS reference
  - 相比 raw 版本，bias 與 correlation 都明顯改善

### 8. Layer 3A: Step-interval agreement
- `supported`
- 直接比較：
  - `step_interval_refined`
  - `step_interval_HS_ref`
- 結果：
  - median absolute relative error = `2.38%`
  - IQR abs relative error = `3.41%`
  - mean signed error = `-64.5 ms`
  - Pearson correlation = `0.998`
- 解讀：
  - refined Candidate 1 算出的 inter-step timing 已足夠接近 HS reference
  - 雖然仍存在固定負 bias，但 trial-to-trial 對應關係已非常穩

### 9. Layer 3A overall verdict
- `supported by current evidence`
- 直接原因：
  - cadence agreement = `supported`
  - step-interval agreement = `supported`
- 與舊 raw 版相比：
  - raw 版 event-count mismatch：平均 `+10.28`、median `+11`
  - refined 版 event-count mismatch：平均 `+7.22`、median `+7`
  - raw 版 Layer 3A = `not supported`
  - refined 版 Layer 3A = `supported by current evidence`

### 10. Layer 3B: Physiological alignment diagnostic
- `already available`
- 這一項不是 Layer 3A 主判準，只是幫忙描述 raw Candidate 1 在 gait cycle 裡的位置
- 現有 gold timing eval 顯示：
  - HS F1 mean = `0.634`
  - TO F1 mean = `0.772`
  - HS median abs error mean = `74.9 ms`
  - TO median abs error mean = `66.0 ms`
  - Candidate 1 整體更接近 `TO-like` timing point

---

## Current Decision

### Current thesis-scope verdict
- `Layer 1/2 supported`
- `Layer 3A supported by current evidence`
- `Layer 3B` 只作 raw 生理位置診斷，不影響主 verdict
- 如果 thesis 的核心 claim 要求 final refined anchor-derived values 與 HS/TO-derived values 夠接近，則 Candidate 1 目前已可被判定為 sufficient

### Why this verdict is not stronger
- 這裡的結論是 `sufficiency`
- 不是：
  - `Candidate 1 = HS/TO`
  - `Candidate 1` 在所有任務上取代 HS/TO
  - `Candidate 1` 比 HS/TO 生理上更好

### What is already supported
- Candidate 1 是穩定、可解釋、一步一點、跨速度一致、可學、跨位置有用的 time basis
- Candidate 1 的 refined final anchor sequence，已可支撐 cadence 與 step-interval 的 Layer 3A agreement

### What is not yet claimed
- 明確 HS/TO identity
- stance / swing boundary recovery
- full clinical event equivalence
- raw Candidate 1 本身就等於 HS/TO
- 所有更細的 gait parameter 都已與 HS/TO route 等價

### Files
- refined value agreement:
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_candidate1_refined_value_agreement_eval_20260408_global_mainline/summary.md`
- raw physiological alignment diagnostic:
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_candidate1_gold_timing_eval_20260331_232924/summary.md`
- raw gait-cycle phase diagnostic:
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_candidate1_new_event_validation_20260401_001108/summary.md`

---

## FAIR-Q-aligned addendum

目前 Layer 3 已正式往 FAIR-Q 式的完整 protocol 擴充，但保留 thesis 自己更強的部分。

- 保留本論文自己的部分：
  - label-free proxy discovery
  - null-calibrated falsification
  - cross-placement robustness
  - learnability gate
- 吸收 FAIR-Q 的部分：
  - derived metrics as primary output
  - Layer 0 QA
  - local cadence-driven adaptive refinement
  - Bland-Altman + `ICC(2,1)` agreement analysis

對應文件：
- `/Users/jerry/Desktop/THThesis/notes/FAIR-Q to Thesis Mapping.md`
- `/Users/jerry/Desktop/THThesis/notes/FAIR-Q Aligned Evaluation Protocol.md`
