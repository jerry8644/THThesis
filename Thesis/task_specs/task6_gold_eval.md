# Task 6: 用公開 dataset HS/TO ground truth 做獨立時間誤差評估

## 目標
用 Clinical Gait Signals 的 HS/TO 標註，評估 refined events 跟真正步態事件的時間誤差。**這是最關鍵的獨立驗證。**

## 前置條件
- **必須先完成 Task 1**（公開 dataset 已下載且轉換）
- 腳本已寫好：`scripts/phase3_gold_standard_eval.py`（503 行）
- 需要用已訓練的模型在公開 dataset 上跑 pipeline

## 執行步驟

### Step 1: 讓 pipeline 能讀公開 dataset
公開 dataset converted 在 `data/public_datasets/clinical_gait/converted/`，格式是 `SUBJECT_TRIAL/Data 1/Raw Data.csv`。

建 symlink 讓現有腳本讀：
```bash
cd /Users/jerry/Desktop/THThesis
for d in data/public_datasets/clinical_gait/converted/*/; do
  name=$(basename "$d")
  ln -sf "$(cd "$d" && pwd)" "data/raw/$name" 2>/dev/null || true
done
```

### Step 2: 跑 refinement（用 pilot 訓練的模型）
```bash
python scripts/phase3_refine_logreg_events.py \
  --model-dir results/phase3/phase3_crossplacement_learnability_20260127_203533/right_pocket__derivative_phase_magnitude__seed0 \
  --signal magnitude \
  --half-window-sec 0.30 \
  --min-sep-sec 0.40 \
  --smooth-sec 0.05 \
  --dataset-prefix HS_ \
  --output-dir results/phase3/phase3_refined_public
```

**注意**：`--dataset-prefix HS_` 可能需要調整，取決於 symlink 後的目錄名稱。確認 `data/raw/HS_*` 存在。

### Step 3: 跑 gold standard evaluation
```bash
python scripts/phase3_gold_standard_eval.py \
  --refined-run results/phase3/phase3_refined_public \
  --ground-truth-dir data/public_datasets/clinical_gait/converted \
  --max-match-sec 0.15 \
  --output-dir results/phase3/phase3_gold_eval
```

### Step 4: 檢查
```bash
cat results/phase3/phase3_gold_eval/aggregate_results.json
head -10 results/phase3/phase3_gold_eval/per_trial_results.csv
```

## 產出
- `per_trial_results.csv`：每 trial 的 MAE, Precision, Recall, F1
- `aggregate_results.json`：全體平均

## 結果解讀
| 指標 | 好 | 需改善 |
|------|---|--------|
| HS best-fit MAE | < 50 ms | > 100 ms |
| HS F1 | > 0.80 | < 0.50 |

## 依賴：Task 1
## 被依賴：無
