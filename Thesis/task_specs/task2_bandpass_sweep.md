# Task 2: Bandpass 範圍敏感度掃描

## 目標
測試 Phase2D proxy selection 對 bandpass 範圍 (low/high Hz) 的敏感度，驗證 0.5-3 Hz 選擇是否穩健。

## 前置條件
- **依賴 Task 1**（公開 dataset 部分）
- 腳本已寫好：`scripts/phase2d_bandpass_sweep.py`（546 行）
- pilot data 在 `data/raw/` 下已存在

## 執行步驟

### Step 1: 在 pilot data 上跑
```bash
cd /Users/jerry/Desktop/THThesis
python scripts/phase2d_bandpass_sweep.py \
  --low-hz-list "0.3,0.5,0.7,1.0" \
  --high-hz-list "2.5,3.0,4.0,5.0" \
  --method bandpass_zero_crossing \
  --anchor magnitude --target magnitude \
  --min-sep-sec 0.40 --window-sec 0.50 \
  --output-dir results/phase2/phase2d_bandpass_sweep_pilot
```

### Step 2: 在公開 dataset 上跑
公開 dataset 在 `data/public_datasets/clinical_gait/converted/` 下，結構是 `SUBJECT_TRIAL/Data 1/Raw Data.csv`。需要讓腳本能讀到這些路徑。

方法：讀 `phase2d_bandpass_sweep.py` 的 dataset resolution 邏輯，看是否支援自訂路徑。如果不支援，建 symlink 到 `data/raw/`：
```bash
for d in data/public_datasets/clinical_gait/converted/*/; do
  ln -sf "$(pwd)/$d" "data/raw/$(basename $d)"
done
```
然後用 `--datasets` 參數指定。

```bash
python scripts/phase2d_bandpass_sweep.py \
  --low-hz-list "0.3,0.5,0.7,1.0" \
  --high-hz-list "2.5,3.0,4.0,5.0" \
  --output-dir results/phase2/phase2d_bandpass_sweep_public
```

## 產出
- `results/phase2/phase2d_bandpass_sweep_pilot/sweep_summary.csv`
- `results/phase2/phase2d_bandpass_sweep_public/sweep_summary.csv`

## 結果解讀
- corr_mean 在所有組合間變化 < 0.05 → bandpass 穩健（正面）
- 某些組合間劇烈變化 → 需要 adaptive bandpass

## 依賴：Task 1（公開 dataset 部分；pilot 部分可獨立跑）
## 被依賴：無
