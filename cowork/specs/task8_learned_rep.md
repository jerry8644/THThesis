# Task 8: 1D-CNN vs Engineered Features 對比實驗

## 目標
用純 numpy 1D-CNN 從 raw signal 學特徵做 placement classification，跟 63 個 engineered features 的 LogReg 對比。

## 前置條件
- CNN 腳本已寫好：`scripts/phase3_placement_classifier_cnn.py`（722 行，純 numpy）
- LogReg 腳本已有：`scripts/phase3_placement_classifier_logreg.py`
- 需要已有的 refined events。確認哪個可用：
  ```bash
  ls /Users/jerry/Desktop/THThesis/results/phase3/ | grep refined
  ```
  用有 `per_dataset/` 子目錄的那個（例如 `phase3_refined_derivative_main_latest`）。

## 執行步驟

### 3-class（不含 bag）
```bash
cd /Users/jerry/Desktop/THThesis
REFINED=results/phase3/phase3_refined_derivative_main_latest  # 換成實際路徑

# CNN
python scripts/phase3_placement_classifier_cnn.py \
  --refined-run $REFINED \
  --half-window-sec 0.30 --epochs 100 --seed 0 \
  --lr 0.01 --l2 1e-3 --batch-size 64 \
  --n-filters 16 --kernel-size 7 \
  --placements right_pocket,left_pocket,handheld \
  --output-dir results/phase3/phase3_placement_cnn_3class

# LogReg (對照)
python scripts/phase3_placement_classifier_logreg.py \
  --refined-run $REFINED \
  --features engineered_xyz \
  --placements right_pocket,left_pocket,handheld \
  --output-dir results/phase3/phase3_placement_logreg_eng_3class
```

### 4-class（含 bag）
```bash
python scripts/phase3_placement_classifier_cnn.py \
  --refined-run $REFINED \
  --placements right_pocket,left_pocket,handheld,bag \
  --output-dir results/phase3/phase3_placement_cnn_4class

python scripts/phase3_placement_classifier_logreg.py \
  --refined-run $REFINED \
  --features engineered_xyz \
  --placements right_pocket,left_pocket,handheld,bag \
  --output-dir results/phase3/phase3_placement_logreg_eng_4class
```

### 比較
```bash
for d in cnn_3class logreg_eng_3class cnn_4class logreg_eng_4class; do
  echo "=== $d ==="
  python3 -c "import json; d=json.load(open('results/phase3/phase3_placement_$d/result.json')); print(f'  test_acc={d[\"test_acc\"]:.4f}  train_acc={d[\"train_acc\"]:.4f}')" 2>/dev/null || echo "  (not found)"
done
```

## 產出
- 4 個結果目錄，每個含 `result.json`, `confusion_matrix.csv`, `summary.md`

## 結果解讀
| CNN vs LogReg | 意義 |
|------|------|
| CNN 高 > 5% | 手動特徵漏了東西 |
| 差不多 ± 3% | 手動特徵已夠用 |
| CNN 更低 | 資料量不足以支持 CNN（也是有價值的發現） |

## 依賴：無（用既有 refined run 和 pilot data）
## 被依賴：無
