# Rule 2 v2

## 目的
- 從較大的 IMF pool 中，選出最適合作為 Candidate 2 time basis 的那一條 IMF
- 最後仍然抓該 IMF 的 upward zero crossing

## 舊規則
1. 先對原始訊號做 `0.6–3.0 Hz` bandpass
2. 對 bandpassed signal 做 EMD
3. IMF pool 不再只看前 `3` 條，而是擴大到 `5` 或 `6` 條
4. 先估這段訊號的主節奏 `f_target`
5. 只保留接近 `f_target` 的 IMF 作為候選
6. 從候選 IMF 中選出一條
7. 最後抓該 IMF 的 upward zero crossing

## 新規則

### 1. IMF 拆解規則
- 主規則：
	- 先對原始訊號做 `0.6–3.0 Hz` bandpass
	- 對 bandpassed signal 做 EMD
	- 逐條抽取 IMF，並計算每條 IMF 的主頻
	- 若新增 IMF 與前一條 IMF 的主頻差異已經很小，
	  且下一條 IMF 也維持在相近主頻層次，
	  則視為後續分解已進入低頻平台區，停止往下抽取
- 執行規則：
	- 對每條新 IMF 計算與前一條 IMF 的主頻差比例：
	  - `gap(i) = |f_i - f_{i-1}| / f_{i-1}`
	- 若連續兩個相鄰 gap 都小於或等於 `25%` (根據我的數據測試出來25%最合理)
	  則視為後續 IMF 已進入同一個主頻層次，停止往下抽取


### 2. `f_target` 定義
- `f_target` 定義為：當前訊號片段中最主要的步態節奏頻率
- 實際做法：
  1. 先對原始訊號做 gait-band bandpass
  2. 取 `4 秒` 的時間窗
  3. 在這個時間窗內計算頻率能量分布
  4. 只看 gait band (0.6-3.0Hz)內的頻率  
  5. 取能量最大的頻率作為 `f_target`
- 理由：
  - 文獻比較 `2 / 4 / 8 秒` 後，建議最少使用 `4 秒`
	  - [Accuracy of Estimates of Step Frequency From a Wearable Gait Monitor](https://www.journalmtm.com/2015/accuracy-of-estimates-of-step-frequency-from-a-wearable-gait-monitor/)
	 - 文中結論直接寫：**recommend a minimum TW length of 4 seconds**


### 3. frequency window 定義
- 候選 IMF 條件：
  - `f_imf` 必須落在 `f_target ± 25%` 範圍內
- 理由：
  - 根據目前 slow / normal / fast 資料，
    - `IMF1 -> IMF2` 的主頻差大約在 `43%~50%`
    - `IMF2 -> IMF3` 的主頻差大約在 `0%~25%`
  - 因此用 `25%` 可作為「仍屬於同一主節奏層」的保守上限，
    同時避免把明顯已掉到下一層的 IMF 收進候選池


### 4. 候選 IMF 選擇規則

- 實際執行規則：
  1. 對每條候選 IMF 抓出 upward zero crossing
     - upward zero crossing 定義：
       - `x_i < 0` 且 `x_{i+1} >= 0`
  2. 若某條候選 IMF 抓出的事件點少於 `3` 個，則不納入比較
  2. 計算相鄰事件點之間的時間間隔：
     - `interval_i = t_{i+1} - t_i`
  3. 計算這些時間間隔的變異程度：
     - `variation = std(interval) / mean(interval)`
  4. 選擇變異程度最小的那條 IMF
  5. 如果兩條 IMF 的變異程度相同，則選主頻更接近 `f_target` 的 IMF



### 5. fallback rule
- 如果沒有 IMF 落在候選 window 內，
  則選擇主頻最接近 `f_target` 的 IMF
