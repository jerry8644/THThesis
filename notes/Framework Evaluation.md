# Framework Evaluation

這個 framework 的目標不是證明 `Candidate 1 = HS/TO`。

這個 framework 要回答的是：

> 就算 Candidate 1 不是明確的 HS/TO，它是否已經是一個足夠好的 time basis，可以支撐 HS/TO 在 gait analysis 裡常扮演的 timing role？

---

## Layer 1：Basis Quality

這一層先不管後面的模型，只看這個 candidate 自己是不是一個像樣的 time basis。

- `Landmark stability`
  - 這個點是不是每一步都在差不多同一個位置

- `One-per-step sanity`
  - 抓出來的 time anchor 是不是一步一個點
  - 如果一步很多個點，則不適用

- `Speed consistency`
  - 不同速度之下能不能找到同一性質的點
  - 如果慢走是一個點、快走變成另一種點，則不合用

- `Interpretability`
  - 能不能客觀地講出這個點是什麼
  - 例如：正波峰前幾毫秒

這一層回答：

1. 這是不是一個真的存在的時間基準？
2. 它是不是足夠穩、足夠可解釋？

---

## Layer 2：Generalization Utility

這一層才開始看它能不能泛用。

- `Learnability`
  - 模型能不能學起來

- `Cross-placement utility`
  - 換位置後這個 basis 還有沒有用

這一層回答：

1. 這個 basis 是不是不只存在，而且可學？
2. 它是不是不只在單一位置有效？

---

## Layer 3：Downstream Value Sufficiency + Physiological Diagnostic

Layer 3 要拆成兩部分：

- `Layer 3A: Downstream value agreement`
  - 主判準
  - 用 refined / one-per-step-constrained final anchor sequence
- `Layer 3B: Physiological diagnostic`
  - 輔助診斷
  - 用 raw Candidate 1 描述它在 gait cycle 裡比較接近哪個位置

Layer 3 的主結論不是主看 `Candidate 1` 像不像 HS/TO 本身。

這一層要問的是：

> 對 thesis 真正需要的 timing-based value，final refined anchor 路線算出來的結果，和 HS/TO 路線算出來的結果差多少？

### Layer 3A：Downstream value agreement

這一層主看的是 `value agreement`，不是 event identity。

- `Cadence agreement`
  - `cadence_refined` 和 `cadence_HS_ref` 差多少

- `Step-interval agreement`
  - `step_interval_refined` 和 `step_interval_HS_ref` 差多少

每一個 primary value 的主要判準：

- `median absolute relative error (%)`
- `IQR of relative error`
- `mean signed error / bias`
- `correlation`

第一版 verdict rule：

- `supported`
  - median absolute relative error `<= 5%`
  - correlation `>= 0.90`

- `partially supported`
  - median absolute relative error `<= 10%`
  - correlation `>= 0.80`

- `not supported`
  - 其他情況

### Layer 3B：Physiological alignment diagnostic

- 看 raw Candidate 1 的：
  - HS / TO timing offset
  - HS / TO 的 F1、median absolute error、signed offsets
  - 比較接近 HS-like 還是 TO-like
- 這一項只幫忙描述 raw landmark 在 gait cycle 裡的位置，不是 Layer 3A 主判準

這一層回答：

1. 就算沒有直接用 HS/TO，final refined anchor 算出來的 timing-based value 是否已足夠接近 HS/TO reference？
2. raw Candidate 1 在 gait cycle 裡更像哪一個生理位置？

---

## Thesis Framing Rule

這篇 thesis 的 claim 不應該寫成：

- `HS/TO 不重要`
- `Candidate 1 比 HS/TO 更真`

比較合理的寫法是：

- `HS/TO` 在生理上仍然重要
- 但在 smartphone 多位置情境下，研究的第一個 target 不一定要先是 HS/TO identity
- 如果一個穩定的 time basis 已能支撐下游 timing role，那它就是合理的第一層研究目標

---

## Why time basis, not HS/TO?

這一段最後應該用三個問題來檢查：

1. 下游分析真正需要的是事件身份，還是穩定 timing reference？
2. 在目標 smartphone 情境下，HS/TO supervision 是否現實可得？
3. Candidate 1 的 refined downstream values，是否已足夠接近 HS/TO reference？

如果第 3 題答案是 yes，而且第 1 題偏向 timing reference，那你的 framing 就站得住。
