# Task 4: Learnability label_tol 敏感度掃描 + jittered-label 負控制

## 目標
測試 label_tol_sec 參數敏感度，加 jittered-label 負控制驗證 learnability 是偵測精確位置還是只偵測週期附近。

## 前置條件
- 腳本已寫好：`scripts/phase3_learnability_tol_sweep.py`（546 行）
- 需要已有的 event labels：`results/phase3/phase3_event_labels_crossplacement_20260127_203512/`
- 已知 proxy：`derivative_phase_magnitude`，目前 label_tol=0.07，AUC=0.965

## 執行步驟

```bash
cd /Users/jerry/Desktop/THThesis
python scripts/phase3_learnability_tol_sweep.py \
  --events-dir results/phase3/phase3_event_labels_crossplacement_20260127_203512 \
  --proxy derivative_phase_magnitude \
  --signal magnitude \
  --tol-list "0.03,0.05,0.07,0.10,0.15" \
  --jitter-sec 0.20 \
  --half-window-sec 0.30 \
  --output-dir results/phase3/phase3_tol_sweep
```

**注意**：如果腳本的 dataset scanning 找不到 datasets，查看 `--events-dir` 下的目錄結構，確認 proxy 子目錄名稱跟 `--proxy` 參數一致。

### 檢查結果
```bash
cat results/phase3/phase3_tol_sweep/tol_sweep_summary.csv
cat results/phase3/phase3_tol_sweep/jittered_control.json
```

## 產出
- `tol_sweep_summary.csv`：5 個 tol 值的 AUC / F1
- `jittered_control.json`：`{auc_jittered, auc_real_at_default_tol, delta}`

## 結果解讀
- tol 0.07→0.03 AUC 微降 → proxy 定位精準
- tol 0.07→0.15 AUC 大升 → proxy 不夠精確
- jittered delta > 0.05 → learnability 偵測精確位置
- jittered delta < 0.01 → learnability 只偵測週期（問題）

## 依賴：無（用既有 event labels）
## 被依賴：無
