# Phase3 Route A — HS/TO Ground-Truth Datasets (for validation)

## Selection criteria (practical)
- **Must include ground-truth foot-contact events** (HS/TO or foot-contact/foot-off signal from a reference like FSR insoles/footswitch/force plate).  
- **Must include inertial signals** (accelerometer and/or gyroscope) usable with our Phase3 pipeline.  
- **Open access with clear download steps**.  
- **Parsing plan** must map to our `Raw Data.csv` layout or to a clean `data/routeA/<dataset>` folder for later conversion.  

---

## Dataset A — FDA CDRH “Open-Access Wearables Dataset” (smartphone IMU + pressure-sensing walkway)

**Exact URLs**
- FDA tool page (protocol + dataset references): https://cdrh-rst.fda.gov/open-access-wearables-dataset-evaluate-factors-impacting-accuracy-smartphone-gait-metrics  
- GitHub (sample ZIP mirror we already downloaded locally): https://github.com/dbp-osel/wearables-for-gait-synchronized-smartphone-imu-and-walkway-data  
- Direct sample download (raw GitHub): https://raw.githubusercontent.com/dbp-osel/wearables-for-gait-synchronized-smartphone-imu-and-walkway-data/main/SAMPLERAWDATA.zip

**Ground-truth signal**
- **Pressure-sensing walkway** provides **Left/Right foot contact** time series (binary contact per foot).  
- For Route A we use **contact edges** as reference events: rising edge ≈ HS, falling edge ≈ TO.

**Sensor modalities + sampling rates**
- Smartphone IMU: **3-axis accelerometer + 3-axis gyroscope**.  
- Walkway: binary contact per foot.  
- Sampling rate: **100 Hz** (per FDA description; confirm per file headers during parse).

**Smartphone IMU?**
- **Yes.** Two smartphones (iPhone + Android) in the dataset, with placements/orientations varied (FDA notes: limited to **lower back** and **right thigh**).

**License / access steps**
- Open access.

**Local status (already in repo)**
- Raw sample ZIP + extracted folder:
  - `/Users/jerry/Desktop/THThesis/data/routeA/fda_wearables_gait_sample/SAMPLERAWDATA.zip`
  - `/Users/jerry/Desktop/THThesis/data/routeA/fda_wearables_gait_sample/SAMPLERAWDATA/`

**Minimal parsing + evaluation (already implemented)**
- Parse script: `/Users/jerry/Desktop/THThesis/scripts/routeA_fda_parse_sample.py`
- Proxy-vs-walkway pilot eval: `/Users/jerry/Desktop/THThesis/scripts/routeA_fda_eval_proxies_vs_walkway.py`
- Pilot report (what we observed so far): `/Users/jerry/Desktop/THThesis/results/phase3/phase3_routeA_fda_pilot_report.md`

---

## Pass/Fail (what “success” should mean for Route A)
Route A is here to avoid “猜 HS/TO”。但就算有 contact ground truth，我們也要避免把 proxy 當成 1-to-1 的 HS/TO 偵測器。

所以 Route A 的 success 應該分兩層：

### Layer 1 — “時間對齊 plausibility” (先證明 proxy 不是亂抓)
- median abs offset（proxy→最近 contact edge）要在 **~0.05–0.08s** 量級以內（依資料與 sampling/同步誤差而定）
- p95 不要爆掉（例如 >0.15s）

### Layer 2 — “1-to-1 HS/TO detector” (只有在我們真的能做到才宣稱)
- 要求 **rate matching + F1** 才合理；否則只用 timing error 會誤導（event 數太多 precision 會把 F1 拉很低）

---

## Not Route A (keep out of HS/TO validation)
### HuGaDB (Human Gait Database)
- URL: https://archive.ics.uci.edu/dataset/244/hugadb  
- 它是多 IMU + EMG 的 activity dataset，**沒有**提供 walkway/footswitch/insole 的 foot-contact ground truth。  
- 所以它不適合拿來當 HS/TO “標準答案”。
