# FAIR-Q 版評估流程，要怎麼放進我的論文

這份筆記比較像是「我要怎麼評估」的口語版。

核心想法是：

> 我不要只證明我抓到 event。  
> 我要證明這些 event / anchors 可以穩定算出 gait parameters。

也就是說，我的評估重點要從：

> event detection 好不好？

往後推到：

> event 算出來的 step duration、stride duration、cadence 準不準、穩不穩？

---

## 先講結論

我的論文評估要分成兩條線：

### Track A：沒有 ground truth 的 smartphone 資料

這條線不能亂報 event accuracy。  
因為沒有 reference，就不能假裝知道 HS/TO 對不對。

所以它要回答的是：

- 這個 proxy 是否穩定？
- 是否一步一點？
- cadence 是否合理？
- 不同速度下是否一致？
- 不同手機位置下是否還能用？
- 能不能被模型學起來？

這條線支撐的是：

> 我的 anchor / time basis 在真實 smartphone 情境下是可用的。

---

### Track B：有 reference 的資料

這條線才可以做比較正式的 validation。

它要回答的是：

- 我的 refined anchors 跟 HS/TO 的時間位置差多少？
- 雖然不一定等於 HS/TO，但算出來的 step duration 對不對？
- stride duration 對不對？
- cadence 對不對？
- 整段 walking test 的結果是否跟 reference 一致？

這條線支撐的是：

> 我的 anchor 不一定是 gold event，但它算出來的 gait parameters 足夠可靠。

---

## 整體 Layer 設計

我把整個評估拆成五層。

---

## Layer 0：資料品質檢查

這是進入任何分析之前的第一關。

如果資料本身有問題，後面 event 抓得再漂亮也不可信。

所以每段 recording 都要先檢查：

- 有沒有 missing values
- timestamp 有沒有倒退或重複
- sampling rate 穩不穩
- recording 是否太短
- 是否有明顯異常晃動或壞掉的區段

這層的輸出要很清楚：

- `qa_status`
- `qa_reason`
- `qa_summary`

也就是說，每段資料最後都要能回答：

> 這段資料有沒有被保留？如果被排除，是為什麼？

---

## Layer 1：Basis quality

這一層看的是：

> Candidate 1 本身是不是一個穩定的 timing basis？

要看的不是它是不是 HS/TO，而是：

- 它是不是固定出現在 waveform 的某個穩定位置？
- 它是不是大致一步一點？
- 慢走、正常走、快走時，它還是不是同一種點？
- 它在訊號上能不能被解釋？

這層是在保護我的主張：

> 我不是抓到隨機峰值，我抓到的是穩定的 gait timing anchor。

---

## Layer 2：Generalization utility

這一層看的是：

> 這個 anchor 能不能真的拿來用？

所以要看：

- learnability
- cross-placement utility
- cross-speed robustness

換句話說，它要回答：

> 這個 proxy 不是只在單一資料上看起來漂亮，而是真的能當 training target。

這是我比 FAIR-Q 更強的地方之一。

---

## Layer 3A：Derived gait metric sufficiency

這是最重要的一層。

這層要回答：

> 用我的 refined anchors 算出來的 gait parameters，跟 reference 算出來的值是否足夠接近？

主結果固定是：

- step duration
- stride duration
- cadence

每個 metric 都要報：

- signed error
- absolute error
- relative error
- absolute relative error

而且分析單位要以 walking test 為主，不只是單一步。

也就是說，重點是：

> 這整段 walk 算出來的 gait value 對不對？

這會比單一 event error 更符合口委想看的東西。

---

## Layer 3B：Event-level diagnostic

這層還是要做，但它不是主判準。

它的用途是：

- 幫我描述 anchor 比較接近 HS 還是 TO
- 看 timing bias 是早還是晚
- 看 false positives / false negatives 多不多

要報的指標是：

- sensitivity
- PPV
- F1
- median absolute timing error
- p95 absolute timing error
- mean signed timing error

但要注意：

> event-level 成績不是 thesis 主 verdict。  
> 只要 derived metrics 穩，event 不完全等於 HS/TO 仍然可以支持我的 claim。

---

## 評估指標怎麼解讀

我的主判準順序應該是：

1. derived gait metrics 是否穩
2. test-level agreement 是否好
3. Bland-Altman / ICC 是否支持一致性
4. event-level diagnostic 用來解釋原因

也就是說：

> event-level 是輔助說明，不是最後裁判。

---

## Bland-Altman 要看什麼

Bland-Altman 主要回答：

> 我的預測值跟 reference 之間，有沒有系統性偏差？

要看三件事：

- bias 是不是接近 0
- limits of agreement 會不會太寬
- 誤差會不會隨著 gait value 變大或變小而改變

這對我的論文很重要，因為它可以說明：

> 我的 anchor-derived metrics 不是只有平均看起來還可以，而是在 test-level 上有一致性。

---

## ICC 要看什麼

ICC 主要回答：

> 我的 predicted gait parameter 跟 reference gait parameter 的一致性有多高？

它不是單純 correlation。

Correlation 高只代表趨勢像。  
ICC 更像是在問：

> 數值本身是否真的夠一致？

所以 thesis 裡要把 ICC 當作 agreement 指標。

---

## Bias correction 怎麼處理

如果發現 event timing 有固定偏移，可以做 correction。  
但一定要比 FAIR-Q 更嚴格。

我的規則是：

- 只能在有 reference 的 validation track 做
- 只能用 calibration set 估 bias
- 估完後固定
- 再套用到 locked test set
- 不可以在主測試集上看完結果再調

結果要同時保留：

- uncorrected
- calibration-corrected

這樣才不會被質疑是用測試集調參數。

---

## 最終報告要長什麼樣子

最後論文裡至少要有這幾種輸出：

- QA summary
- event-level diagnostics table
- derived metrics 主表
- per-test agreement summary
- Bland-Altman plots
- ICC summary table

這些東西各自回答不同問題。

---

## QA summary 回答什麼

它回答：

> 我的資料是不是乾淨？有多少被排除？排除原因是什麼？

---

## Event-level diagnostics table 回答什麼

它回答：

> 我的 anchor 跟 HS/TO 的時間關係是什麼？

但它不決定 thesis 成敗。

---

## Derived metrics 主表回答什麼

它回答：

> 用我的 anchor 算出來的 step duration、stride duration、cadence，是否足夠接近 reference？

這是 thesis 最重要的結果表。

---

## Bland-Altman plots 回答什麼

它回答：

> 我的誤差有沒有固定偏差？誤差範圍是否可接受？

---

## ICC summary table 回答什麼

它回答：

> predicted value 和 reference value 是否有足夠高的一致性？

---

## 成功時我可以怎麼說

如果結果支持，我可以這樣寫：

> Although the proposed anchor is not claimed to be a physiological HS/TO event, the anchor-derived temporal gait parameters showed strong agreement with HS-derived reference metrics at the walking-test level.

中文意思是：

> 雖然我不主張這個 anchor 就是 HS/TO，但用它算出來的 temporal gait parameters，和 HS reference 算出來的結果有很高一致性。

這就是我的 thesis 最穩的 claim。

---

## 失敗時要怎麼解釋

如果 event F1 普通，但 derived metrics 還是穩：

> 這不一定是失敗，因為我的 thesis 不是 event identity，而是 time-basis sufficiency。

如果 event 看起來不錯，但 derived metrics 不穩：

> 這才是比較嚴重的失敗，因為代表這個 event 對 gait analysis 沒有足夠實用價值。

如果只有 correction 後才變好：

> 要明確說這是 calibration-corrected sensitivity result，不能把它當 uncorrected main result。

---

## 最後總結

我的 FAIR-Q 對齊版評估流程是：

1. 先確認資料品質
2. 再確認 anchor 本身穩不穩
3. 再確認 anchor 是否跨位置、跨速度可用
4. 最後用 step duration、stride duration、cadence 來判斷它是否真的有用
5. event-level 只用來解釋 timing 位置，不作主判準

一句話：

> 我的論文不是要贏 HS/TO detector，而是要證明在 smartphone 多位置情境下，一個 label-free discovered timing anchor 已經足以支撐 temporal gait analysis。
