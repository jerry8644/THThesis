# Task 1: 下載公開 gait dataset 並轉換為 pipeline 格式

## 目標
下載 Clinical Gait Signals Dataset (Voisard et al. 2025, 260人, lower back IMU, HS/TO 標註)，轉換為現有 pipeline 可用的格式。

## 前置狀態
- 下載腳本已寫好：`scripts/download_public_datasets.sh`
- 轉換腳本已寫好：`scripts/load_public_datasets.py`
- 目標目錄已建立：`data/public_datasets/clinical_gait/`
- 之前下載中斷（只拿到 14MB/2GB），需要重下

## 資料來源
- **論文**：Voisard et al., "A Dataset of Clinical Gait Signals with Wearable Sensors from Healthy, Neurological, and Orthopedic Cohorts", Scientific Data, 2025
- **下載連結**：`https://ndownloader.figshare.com/files/53704514` (dataset.zip, ~2GB)
- **DOI**：10.6084/m9.figshare.28806086

## 執行步驟

### Step 1: 下載
```bash
cd /Users/jerry/Desktop/THThesis
rm -f data/public_datasets/clinical_gait/dataset.zip
mkdir -p data/public_datasets/clinical_gait
curl -L --retry 5 --connect-timeout 60 --max-time 3600 \
  -o data/public_datasets/clinical_gait/dataset.zip \
  "https://ndownloader.figshare.com/files/53704514"
```

### Step 2: 解壓
```bash
cd data/public_datasets/clinical_gait && unzip -o dataset.zip
```

### Step 3: 轉換
```bash
cd /Users/jerry/Desktop/THThesis
python scripts/load_public_datasets.py \
  --dataset-dir data/public_datasets/clinical_gait/dataset \
  --output-dir data/public_datasets/clinical_gait/converted \
  --cohort HS --max-trials 3 --sensor LB
```

### Step 4: 驗證
- `converted/` 下至少 50 個 trial 目錄
- 每個含 `Data 1/Raw Data.csv` 和 `ground_truth.json`
- `ground_truth.json` 至少有 5 個 HS events

## 依賴：無（第一個任務）
## 被依賴：Task 2, Task 6
