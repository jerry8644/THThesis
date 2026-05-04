# FAIR-Q 可以怎麼轉成我的論文版本

這份筆記要回答一個問題：

> FAIR-Q 這篇論文裡，有哪些東西我可以拿來用？哪些要改寫？哪些不適合直接搬？

重點先講清楚：  
我不是要把自己的 thesis 變成 FAIR-Q 第二版。  
我真正要做的是：

> 借 FAIR-Q 的評估邏輯和流程規範，補強我自己的 smartphone gait anchor / time-basis 論文。

我的論文主線還是：

> 在沒有完整 ground-truth labels、而且手機位置會變的情況下，找出一個穩定、可學、跨位置還能用的 gait timing reference。

所以 FAIR-Q 不是拿來取代我的方法，而是拿來提醒我：

> 不要只說我抓到 event，要證明這個 event 真的能算出有用的 gait parameters。

---

## 一句話版本

FAIR-Q 值得我學的是：

- 先做好資料品質檢查
- 先看局部步頻，不要一開始就硬找 HS/TO
- 用 adaptive 的方式處理不同步頻
- 抓候選 events 後再慢慢刪 false positives
- 最後用 step duration、stride duration、cadence 來評估
- 用 Bland-Altman 和 ICC 證明 agreement

但我不應該照搬的是：

- 它是比較偏 `IC detection` 的論文
- 我的論文不是要證明 `我的 anchor = IC/HS/TO`
- 我的論文重點是 `這個 anchor 是否足夠支撐 gait timing analysis`

---

## 1. 我會直接採用的部分

### A. 不只報 event，要報 derived gait metrics

FAIR-Q 不是只說「我抓到 event」。  
它還用 event 去算：

- step duration
- stride duration
- cadence

這點很重要，因為口委比較在意的通常不是 event 名字本身，而是：

> 你抓到這個時間點之後，到底能不能穩定算出 gait parameter？

所以我的論文也要改成這樣：

- event detection 不是最終答案
- event-derived gait metrics 才是主結果

我的主輸出會變成：

- refined one-per-step anchor
- step duration
- stride duration
- cadence

這個部分是直接採用 FAIR-Q 的精神。

---

### B. 資料品質檢查要正式寫出來

FAIR-Q 很重視資料品質。  
這點我也應該學，因為手機資料很容易有：

- 掉點
- sampling 不穩
- 開頭或結尾不是正常走路
- 某一段突然有異常晃動

所以我的 thesis 要多一層：

> Layer 0: Data QA

這一層會檢查：

- missing values
- timestamp 有沒有倒退或重複
- sampling rate 穩不穩
- 錄音長度夠不夠
- 有沒有明顯異常段落

而且 QA 結果要正式報告，不可以只在程式裡默默處理。

也就是結果裡要看得到：

- 總共有幾段資料
- 幾段被保留
- 幾段因為 missing 被排除
- 幾段因為 sampling instability 被排除
- 幾段因為 abnormal segment 被排除

---

### C. Agreement analysis 要正式納入

FAIR-Q 不只看平均誤差，也看 agreement。

這點很適合我的論文，因為我不是要打 event detection leaderboard，而是要證明：

> 我的 anchor 算出來的 gait parameters，跟 reference 算出來的值是否一致？

所以我會正式加入：

- Bland-Altman
- ICC

Bland-Altman 用來看：

- 有沒有固定 bias
- 誤差範圍有多寬
- 誤差會不會隨著走路快慢改變

ICC 用來看：

- predicted value 和 reference value 的一致性強不強

這兩個會放在 Layer 3A，也就是我的主要 sufficiency evaluation 裡。

---

## 2. 我會採用，但要改成我的版本

### A. 先估 local cadence / local frequency

這是 FAIR-Q 最值得學的技術決策。

對 proximal smartphone signal 來說，尤其是口袋、手持、包包這種位置，訊號峰值不一定直接對應 HS/TO。

所以如果一開始就硬找：

- heel-strike peak
- toe-off peak

很容易找錯。

比較穩的做法是先問：

> 這一小段走路的局部步頻大概是多少？

因為步頻是比較穩的結構資訊。

我的 thesis 版本會這樣寫：

> 在 proximal smartphone IMU 中，local cadence 比單一 physiological landmark 更穩定，因此 local cadence 先被用來約束 refinement 和 pruning。

注意：  
我不會說我照 FAIR-Q 找 IC。  
我會說我用 local cadence 幫助 refined gait anchor 更穩。

---

### B. Adaptive filtering / smoothing

FAIR-Q 的概念是：

> 不同人、不同速度、不同 gait severity，步頻都會變，所以 smoothing window 和 threshold 不應該固定。

這點我也採用，但放的位置不同。

我的版本是：

- Phase2D 還是負責 proxy discovery
- Phase3 refinement 才加入 adaptive smoothing

也就是說，FAIR-Q 的 adaptive idea 不取代我的方法，只是補強 refinement。

我現在的設計會有兩個模式：

- `fixed refinement`
- `adaptive refinement`

這樣如果我自己的 fixed 版本其實已經表現很好，就可以保留它；adaptive 只作為比較或 stress condition 補強。

---

### C. 先抓候選 events，再 pruning

FAIR-Q 的流程不是一開始就很硬地決定 event，而是：

1. 先寬鬆抓候選點
2. 再用規則刪掉不合理的點

這個非常適合我的題目。

因為 proximal smartphone signal 裡面假峰值很多，例如：

- 手晃
- 包包晃
- 口袋裡手機旋轉
- 走路之外的小震動

所以我的版本會是：

1. 先產生 candidate gait anchors
2. 再根據這些條件 pruning：
   - prominence 夠不夠
   - 跟上一個 event 距離是否太近
   - interval 是否符合 local cadence
   - 是否造成一步多點

我不會把它叫做 HS/TO candidate。  
我會叫它：

> candidate gait anchors

這樣比較符合我的 thesis claim。

---

### D. Bias correction

FAIR-Q 有做 bias correction。  
這件事可以學，但我的版本要更嚴格。

我不能在主測試集上看完結果後直接調 bias。  
這樣會被質疑 overfitting。

所以我的 thesis 版本是：

- 只有 labeled validation track 可以做 bias correction
- bias 只能從 calibration set 估
- 估完後固定
- 再套到 locked test set
- 結果要同時報：
  - uncorrected
  - calibration-corrected

這樣比 FAIR-Q 更乾淨，也比較容易防守。

---

## 3. 我不會直接採用的部分

### A. 不採用 FAIR-Q 的 IC-centric 主問題

FAIR-Q 的核心比較像：

> 怎麼準確偵測 initial contact？

但我的 thesis 不是要回答這個。

我的問題是：

> 在 smartphone 多位置、缺少 labels 的情境下，我能不能找出一個穩定的 timing basis，並用它算出足夠可靠的 gait parameters？

所以我不能把論文寫成：

> 我的方法就是新的 IC detector。

這會把 thesis 帶偏。

---

### B. 不採用「我的 anchor 等於 HS/TO」這種說法

我現在的 Candidate 1 比較接近一個穩定 waveform landmark。  
它可以當 gait anchor，但我不能直接說：

> Candidate 1 = HS

或：

> Candidate 1 = TO

正確說法應該是：

> Candidate 1 是一個穩定、可學、跨位置仍可用的 one-per-step timing anchor。它不必等於 HS/TO，但它算出的 temporal gait metrics 要和 HS-derived reference 足夠一致。

---

### C. 不照搬 FAIR-Q 的參數

FAIR-Q 的 window、threshold、bias 數值，不能直接拿來用。

原因很簡單：

- 它的 sensor setting 不完全一樣
- 它的 reference system 不一樣
- 它的任務是 IC detection
- 我的任務是 smartphone time-basis sufficiency

所以我只借它的決策邏輯，不借它的數字。

---

## 4. 我的方案比 FAIR-Q 更強，所以要保留的部分

這點很重要：  
不是 FAIR-Q 有的東西都比我好。

有些地方我的 thesis 其實比 FAIR-Q 更適合這個題目。

---

### A. Label-free proxy discovery

FAIR-Q 是有 reference system 的。  
但我的問題更難：

> 如果沒有 labels，我怎麼先找出一個可用的 gait anchor？

這是我的主線，不能被 FAIR-Q 取代。

---

### B. Null-calibrated falsification

我的方法裡有一個很重要的想法：

> gait 本來就是週期訊號，所以 random alignment 也可能看起來很像 event。

因此我用 null calibration 去檢查：

- 這個 proxy 是不是真的比 random alignment 好
- 還是只是 gait periodicity 造成的假象

這點 FAIR-Q 沒有像我這樣處理。  
所以這是我的優勢。

---

### C. Cross-placement robustness

FAIR-Q 有測不同 smartphone positions。  
但在我的 thesis 裡，cross-placement 不是附加測試，而是核心問題。

我的重點是：

> 手機在右口袋、左口袋、手持、包包時，這個 anchor / time basis 還能不能用？

所以 cross-placement robustness 要保留為我的主要貢獻之一。

---

### D. Learnability gate

我的方法還有一層：

> 這個 proxy 不只要看起來穩，還要能被簡單模型學起來。

也就是 learnability gate。

這一點 FAIR-Q 沒有，但對我的 thesis 很重要。

因為我的後續 Phase3 / Phase4 都需要這個 anchor 能當 training target。

---

## 5. 最後我的論文版本長這樣

整理起來，我的流程會是：

1. 先做資料 QA
2. 如果有 reference，先定義 alignment
3. 用我自己的 Phase2D 做 label-free proxy discovery
4. 用 local cadence 幫助 refinement
5. 用 adaptive smoothing / pruning 產生 refined anchors
6. 用 refined anchors 算：
   - step duration
   - stride duration
   - cadence
7. 在 labeled data 上做：
   - event-level diagnostic
   - derived metric agreement
   - Bland-Altman
   - ICC
8. 如果需要 bias correction，只能用 calibration set 做

---

## 最終定位

最精簡的說法是：

> FAIR-Q 幫我補強「怎麼把 event 變成可被口委接受的 gait metric evidence」。  
> 但我的 thesis 核心仍然是「如何在 label-free、多手機位置情境下找出可用的 timing basis」。

所以我採用 FAIR-Q 的：

- QA
- local cadence
- adaptive refinement
- derived metrics
- agreement analysis

但保留我自己的：

- label-free proxy discovery
- null calibration
- cross-placement robustness
- learnability gate
