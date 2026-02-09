# Task 5: Refinement 參數敏感度掃描（min_sep + smooth）

## 目標
測試 min_sep_sec 和 smooth_sec 的敏感度，確認 refined events 品質不是靠特定參數硬湊。

## 前置條件
- 腳本已寫好：`scripts/phase3_refine_param_sweep.py`（487 行）
- 已訓練模型：`results/phase3/phase3_crossplacement_learnability_20260127_203533/right_pocket__derivative_phase_magnitude__seed0/`
  - 含 `weights.npy`, `scaler.npz`, `bias.txt`

## 執行步驟

```bash
cd /Users/jerry/Desktop/THThesis
python scripts/phase3_refine_param_sweep.py \
  --model-dir results/phase3/phase3_crossplacement_learnability_20260127_203533/right_pocket__derivative_phase_magnitude__seed0 \
  --signal magnitude \
  --half-window-sec 0.30 \
  --min-sep-list "0.30,0.35,0.40,0.45,0.50" \
  --smooth-list "0.00,0.03,0.05,0.08" \
  --template-window-sec 0.30 \
  --output-dir results/phase3/phase3_refine_param_sweep
```

### 檢查結果
```bash
cat results/phase3/phase3_refine_param_sweep/param_sweep_summary.csv
```

## 產出
- `param_sweep_summary.csv`：5x4=20 組的 corr_mean, ipi_monotonic_ok, ipi_cv_mean

## 結果解讀
- corr_mean 全部 > 0.85 → 參數穩健（正面）
- 只有某些組合 ipi_monotonic_ok=True → 需要 adaptive min_sep
- smooth 影響小 → smoothing 非關鍵

## 依賴：無（用既有模型和 pilot data）
## 被依賴：無
