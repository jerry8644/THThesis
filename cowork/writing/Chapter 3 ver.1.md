# 第三章 研究方法

## 3.1 問題定義與研究目標

本研究關注於在缺乏或完全沒有 ground truth 標註資料的情境下，進行步態事件偵測（Gait Event Detection）的問題。給定由穿戴式裝置所蒐集之慣性量測資料（IMU signals），本研究目標為在自由生活場景中，自動估計具步態結構的**事件代理（event proxy）**時間點，並在無需人工標註的前提下，逐步提升模型在跨條件（例如速度變動）下的穩定性與泛化能力。

需要強調的是：在沒有 ground truth 的前提下，本研究不直接宣稱 proxy 等同於生理事件（如 Heel Strike / Toe Off）；HS/TO 在本論文中主要作為文獻對照的術語，而非無標註下的身份宣稱。

相較於傳統以完整標註資料進行監督式訓練的方法，本研究更關注於如何利用步態事件本身所具有的結構性特徵，建立可行的自我監督學習與自訓練（self-training）流程。

---

## 3.2 整體系統架構概述

本研究提出一套面向「無標註」情境的 **Phase2D → Phase3** 流程；其核心不是先選一個模型就訓練，而是先把「訓練目標（event proxy）」用可否證的門檻做成可信，避免週期性訊號造成的巧合對齊假象。

整體流程可分為四個階段：

1. **候選事件代理產生（proxy generators）**  
   使用多種候選方法在 IMU 訊號上產生「事件時間點」：包含啟發式規則、相位/振盪方法、以及訊號分解/能量變化等方法（詳見 [[Phase2D-Alternative-Event-Proxy-Catalog]] 與 [[Phase3-Proxy-Methods-Explainer-Notes]]）。
2. **Phase2D：否證式篩選（falsification gates）**  
   將候選 proxy 視為假說，以三個硬門檻淘汰不可信 proxy：
   - Cross-condition invariance gate（至少跨速度）
   - Cadence / IPI sanity gate（節奏合理性）
   - Multi-seed null calibration gate（以 P99/P05 的保守尾端統計校準巧合風險；詳見 [[Phase2D-Decision-Thresholds-and-Justifications]]）
3. **Phase3：learnability gate（訓練目標可學性檢查）**  
   即使 proxy 看起來穩定，也必須先確認「在嚴格 held-out session/dataset 切分下，簡單模型是否能學到 proxy labels」，否則不將其作為訓練目標投入更複雜模型。
4. **Phase3：學習式修正與迭代（learning-based refinement）**  
   只有通過 Phase2D + learnability gate 的 proxy，才會被用於後續模型訓練與必要的迭代更新；此時 proxy labels 扮演的是「可用訓練目標」，而非生理事件身份宣稱。

---

## 3.3 資料前處理與訊號表示

本研究使用穿戴式裝置所蒐集之 IMU 資料，包含加速度與角速度訊號。原始感測資料首先經過以下前處理流程：

1. 去除明顯異常值與感測器飽和區段  
2. 進行必要的濾波以降低高頻雜訊  
3. 將連續訊號切分為固定長度之時間視窗（sliding window）  

切分後的時間視窗作為模型輸入，每一視窗對應一段連續的步態訊號，使模型能同時考量局部時間特徵與事件前後的動態變化。

---

## 3.4 候選事件代理（event proxy）產生

由於本研究不假設任何人工標註之 ground truth，Phase3 若要訓練模型，必須先有一組可用的「事件時間點」作為訓練目標。本研究因此把 event proxy 視為「候選訓練目標」，先用多種方法產生候選事件序列，再交由 Phase2D 的否證門檻做淘汰。

候選 proxy generators 的來源包含：
1) **啟發式規則（heuristics）**：以峰值/零交叉/時間間距等簡單規則產生事件候選；此類方法可解釋、易實作，但對情境敏感，因此本研究不把它當成最終答案，而是當成候選之一。  
2) **相位/振盪類方法**：以相位穿越（phase crossing）或類似節拍器的定義生成穩定節奏點，作為 timing carrier。  
3) **訊號分解或能量變化類方法**：例如先把訊號拆成較純的震盪成分，再以過零點/能量比值等規則產生事件點。  

本研究不預設哪一類方法必勝；相反地，會以 Phase2D 的否證門檻淘汰「看起來合理但其實可能只是週期巧合」的 proxy。

---

## 3.5 Phase3：learnability gate 與模型訓練

在模型設計上，本研究將問題視為「給定一段 IMU 視窗，預測其是否包含 proxy event（或距離 proxy event 的相對位置）」的學習問題。模型輸入為連續 IMU 訊號視窗，輸出為對應視窗的 proxy label。

但在投入較複雜模型前，本研究新增一個關鍵步驟：**learnability gate**。其目的不是追求最高準確率，而是回答「這組 proxy labels 是否是一個可學的訓練目標？」：
- 若簡單模型在嚴格 held-out 切分下也無法學到任何可泛化的訊號，表示 proxy 可能只是視覺上穩定、但不具可學性（或存在資料洩漏/分佈不一致問題），此時不應作為 Phase3 的訓練目標。
- 若通過 learnability gate，才進入後續模型訓練與必要的迭代更新。

---

## 3.6 Phase2D：否證式篩選門檻（falsification gates）

由於步態訊號具有週期性，隨機對齊也可能產生「看起來很像」的模板，因此本研究將 proxy 的驗證視為否證問題：proxy 必須同時通過多個硬門檻，才能被接受。

本研究主要採用下列三類 gates（詳見 [[Phase2D-Related-Work-and-Novelty]] 與 [[Phase2D-Decision-Thresholds-and-Justifications]]）：
1) **Cross-speed / cross-condition invariance gate**  
   以事件對齊後的模板形狀相似度衡量跨條件一致性；本研究把「跨速度一致」當作 proxy 接受門檻，而非事後報告。
2) **Cadence / IPI sanity gate**  
   檢查事件間距（IPI）與 cadence 的合理性，例如不同速度下事件頻率應呈現合理的趨勢（慢 > 正常 > 快），並排除明顯不合理的間距分佈。
3) **Multi-seed null calibration gate（P99/P05）**  
   以多 seed 的隨機事件作為負控制，建立 null 分布，並以保守尾端統計（例如 `corr_random_abs_p99`、`rms_ratio_p05`）校準「巧合對齊」的最壞情況，避免接受 spurious proxy。

只有通過上述 gates 的 proxy，才會被視為可用訓練目標，進入 Phase3 的 learnability 與模型訓練。

---

## 3.7 Phase3：迭代更新（可選）與風險控管

在通過 Phase2D + learnability gate 後，Phase3 才允許進一步的迭代更新（例如自訓練）。每一輪迭代的核心原則是：**任何更新都不得破壞 Phase2D 的否證結論**，因此會持續監控 proxy 的跨條件一致性、節奏合理性與 null 校準風險指標。

概念上可描述為：
1) 以已接受的 proxy 產生訓練 labels，訓練（或更新）模型  
2) 用模型輸出產生候選更新（若使用自訓練）  
3) 對候選更新重新套用 gates（或其等價檢查），確保不把錯誤逐輪擴大  

如此可在不依賴 ground truth 的前提下，最大限度降低「錯誤 pseudo labels 自我強化」的風險。

---

## 3.8 設計考量與方法特性討論

本研究方法的核心設計理念在於，將步態事件視為具備高度結構性且可檢查的離散事件，而非任意的時間點預測問題。相較於直接預測連續步態參數，事件偵測問題允許透過後處理與一致性檢查修正局部錯誤，使其特別適合應用於自我監督學習架構。

此外，本研究所提出之方法不依賴特定感測器位置或資料蒐集設定，具備應用於自由生活場景的潛力。
更重要的是，本研究將新穎性放在 protocol：透過否證式 gates 與 learnability gate，在投入模型訓練前先確立 proxy 的可信度與可學性，使後續 Phase3 的學習式修正不被 spurious proxy 牽引。

---

## 3.9 本章小結

本章說明本研究所提出之 Phase2D→Phase3 方法流程：先以多種 proxy generators 產生候選 event proxies，再以 Phase2D 的否證式 gates（跨條件一致性、節奏合理性、multi-seed null calibration）淘汰不可信 proxy；通過者再進入 Phase3 的 learnability gate 與模型訓練/迭代更新。透過將「訓練目標可信度」前移為主要設計重點，本研究在無 ground truth 標註情境下建立一套更可防禦、可重現的學習流程。
