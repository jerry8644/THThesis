這份筆記是在記錄：我把 Phase 1 做完之後，我又做了哪些「更保守的篩選」，讓事件可以當 pseudo label 用。

---

## 我做了什麼（code 做的事）

### 0) 先用 static 當「噪音地板」
- 我用 static 的資料去算 noise 的分位數（p95 / p99）
- 接下來 walking 的 peak 只要振幅低於 noise p99，就直接不考慮

👉 意義：先把「不可能是走路」的東西踢掉，避免後面在垃圾上做分析。

---

## Phase 1：先產生「高可信事件」（但還不算 pseudo label）

### 1) Raw peaks：先抓所有峰值
- 用 `find_peaks` 把所有 local maxima 都抓出來（先不要太早判斷）

👉 意義：寧可先抓很多，後面再慢慢刪。

### 2) Rule 1：振幅 gate（用 static 當門檻）
- 只留 `amplitude >= static noise p99` 的 peaks

👉 意義：這些 peaks 至少「不像噪音」，值得進下一關。

### 3) Rule 3：一致性（cluster）
- 我把 peaks 按時間看，如果它們是「連續一串」就留下
- 孤立的點（起步/停下/轉彎/亂動）會被排掉

👉 意義：走路是連續動作，不該只是一兩個孤立事件。

✅ 輸出：
- `{mode}_phase1_events.csv`
- `{mode}_phase1_overlay.png`
- `{mode}_dt_phase1.png`

---

## Phase 2：把 Phase 1 的事件「再洗乾淨」變 pseudo label

### 4) 先切 walking bouts（把不同段落分開）
- 我看事件的相鄰時間差 Δt
- 如果某個 gap 特別大（> median Δt * gap_factor），就當作段落斷點
- 只保留事件數夠多的段落（min_bout_events）

👉 意義：不要把「停一下 / 轉彎 / 起步」跟「穩定走路」混在同一個分布裡，會害 IQR 判斷失真。

### 5) 每個 bout 內做時間 sanity check（IQR）
- 在每個 bout 裡，重新計算 Δt 的 IQR 上下界
- 用這個上下界去排除「太快或太慢」的 event 間距

👉 意義：用「自己資料的節奏分布」定規則，不拍秒數。

### 6) 雙邊檢查（bidirectional Δt）
- 我不是只檢查事件跟「前一個」的距離
- 我要求：這個事件跟「前一個」跟「下一個」的距離都要合理才留下  
  （端點就只檢查有的那一邊）

👉 意義：避免「只剛好跟前一個看起來正常」就過關，那樣很容易留到怪點。

✅ 最終輸出（pseudo labels）：
- `{mode}_pseudo_labels.csv`
- `{mode}_pseudo_overlay.png`
- `{mode}_dt_pseudo.png`

---

## 我覺得這個做法「對的地方」

- Phase 2 不用硬寫死秒數門檻，而是看每段 bout 自己的 Δt 分布
- 先切 bouts 再做 IQR，比起全局 IQR 更合理
- 雙邊 Δt 檢查比單邊更保守，pseudo label 比較不會亂

---

## 可能要注意的地方（我之後要回來微調的）

- `gap_factor=2.5`、`min_bout_events=5`、`iqr_k=1.5` 這些參數可能要依資料調
  - 如果 pseudo labels 太少：可能是 min_bout_events 太高或 iqr_k 太嚴
  - 如果 pseudo labels 太多：可能是 gap_factor 太大或 iqr_k 太鬆
- 如果 walking 節奏有慢慢變快/變慢，IQR 可能會誤砍
  - 之後可以考慮用滑動窗口（rolling）檢查，而不是整段 IQR

---

## 我現在做完 Phase 2 的狀態

我已經可以做到：

- 從 raw IMU → peak candidates → high-confidence events → pseudo labels
- pseudo labels 是「比較保守、比較乾淨」的版本
- 下一步可以：
  1) 進 Phase 3 訓練模型  
  2) 或針對 pseudo labels 的多寡去微調 gap_factor / min_bout_events / iqr_k
