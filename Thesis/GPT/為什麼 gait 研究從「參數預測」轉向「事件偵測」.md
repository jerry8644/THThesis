# 為什麼 gait 研究從「參數預測」轉向「事件偵測」
^research-topic-swich

## 一、早期 gait 研究為什麼以「參數預測」為核心？

在早期（約 2000s–2015）的 gait research 中，主流研究目標是預測或計算一組連續的步態參數，例如：
- Cadence（步頻）
- Stride length（步長）
- Symmetry
- Variability

### 隱含假設
這類研究其實建立在幾個未被明說、但被廣泛接受的前提之上：

1. **Gait event 已經是可靠且穩定的**
   - Heel strike、toe off 被視為「已知事件」
   - 通常由 force plate 或 rule-based heuristic 偵測
2. **Event 只是中介，不是研究主體**
   - Event detection 被當作 preprocessing
   - 真正有價值的是最終的數值參數
3. **資料來自受控環境**
   - Lab setting
   - 直線行走、速度穩定、sensor 位置固定

在這樣的條件下，event detection 的誤差不明顯，因此研究者自然把焦點放在「參數建模」。


## 二、問題開始浮現：event 錯誤被參數模型「掩蓋」

隨著 gait sensing 從實驗室走向真實世界（手機、穿戴裝置、自由活動），一個關鍵問題逐漸顯現：

> 許多 gait parameter 的不穩定，並非來自模型本身，而是源於 event detection 的誤差。

### 真實世界情境帶來的挑戰
- 轉彎、停走、變速
- 拖步、不對稱步態
- 手機位置不固定（口袋、手持、背包）

在這些情況下：
- Heel strike timing 容易偏移
- Event 偵測錯誤會被「放大」成參數錯誤
- 最終導致 cadence、stride length、symmetry 失真

然而，若研究只回報最終參數，這些錯誤來源是不可見的。


## 三、關鍵轉折：event error 對參數的「非線性放大」

約在 2016–2020 年間，越來越多研究指出：

> Event timing 的微小誤差，會被非線性地放大為 gait parameter 的顯著誤差。

### 例子
- Heel strike 偏移 30–50 ms  
→ stride time error  
→ stride length error  
→ symmetry 指標失真  
→ clinical interpretation 錯誤

這使研究者開始意識到：
- **參數準確度的上限，受限於 event detection 的可靠度**
- 若 event 本身不穩，後續所有數值分析都不可信


## 四、研究重心下移：event 成為核心研究目標

因此，gait research 開始出現一個結構性的轉向：

> 從「預測參數」  
> →「直接研究 gait event detection 的準確性」

### 帶來的三個關鍵改變

#### 1️⃣ Event 不再只是 preprocessing
- Heel strike / toe off 本身成為 prediction target
- 評估指標轉向 timing error、precision、recall

#### 2️⃣ 問題形式改變
- 從 continuous regression
- 轉為 temporal event detection / sequence labeling / change-point detection

#### 3️⃣ 評估標準更透明
- 不只報 RMSE
- 明確量化 event 對齊誤差


## 五、這個轉向如何影響 self-supervised / self-training 的可行性？

### 為什麼「參數預測」時代幾乎無法做 self-training？
- Gait parameter 缺乏 ground truth
- Event 錯誤會被隱藏在參數結果中
- Pseudo label 的錯誤來源不可追蹤
- 錯誤會在訓練中被持續放大


### Event detection 為什麼更適合自我監督？

Gait event 具備多個對 self-supervised learning 極為有利的特性：

1. **強結構性**
   - 左右腳交替
   - 近似週期性
   - 生理時間範圍約束
2. **局部錯誤可檢查**
   - 不合理的 event 間距可被自動剔除
   - Cadence 不可能瞬間劇變
3. **可利用 consistency 作為監督訊號**
   - 多感測器一致性
   - 時間反轉
   - 速度或尺度增強

這些特性使得：
- 即使沒有 ground truth
- 仍能建立穩定的 pseudo label 過濾與演化機制

## 六、總結（可直接用於論文背景）

Gait research shifted from parameter-centric modeling to event-centric modeling because parameter accuracy is fundamentally bounded by event detection reliability.  
As gait sensing moved to unconstrained, real-world settings, errors in event timing became the dominant source of downstream parameter instability, making event detection itself a critical research target rather than a preprocessing step.

---