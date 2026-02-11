# Phase 3 研究問題 vs 實驗 vs 結論 對照表

> 建立時間：2026-02-09
> 建立者：[Claude]
> 用途：收斂 Phase 3 實驗結果，標記哪些疑慮已解決、哪些仍為 limitation / future work。

---

## 對照表

| # | 研究疑慮 / 審計問題 | 對應實驗 & 報告 | 核心結果 | 狀態 |
|---|---|---|---|---|
| 1 | Gold eval 是否偏樂觀？（greedy matching 可能灌水） | Gold Eval Hungarian matching（`Phase3-Gold-Eval-Hungarian-2026-02-09.md`） | HS F1=0.63, TO F1=0.74, MAE ≈ 50–80 ms。Hungarian 比 greedy 更嚴格，結果顯示 proxy 在「時間對齊」上合理（MAE 小），但 HS/TO 的 class-specific 匹配不對稱。 | ✅ 已解決（結論：proxy 是 timing-accurate 但非 event-type-labeled） |
| 2 | CNN vs LogReg 比較是否公平？（需要統一 window、LOSO CV、統計檢定） | LOSO CV 3-class + McNemar（`Phase3-LOSO-CV-3Class-2026-02-09.md`） | CNN 95.8% vs LogReg 90.2%（mean acc, LOSO）；McNemar χ²=95.44, p≈0。CNN 在每個 fold 都更好且 fold 穩定性更高。 | ✅ 已解決（結論：CNN 顯著優於 LogReg，差異具統計意義） |
| 3 | 擴展到 4-class（含 bag）時 CNN 是否仍然優勢？ | 4-class Placement Comparison（`Phase3-Placement-4Class-Comparison-2026-02-09.md`） | CNN test acc 88.75% vs LogReg 86.81%（+1.94pp）。CNN 大幅改善 left/right pocket 混淆，但 bag-handheld 混淆反而比 LogReg 更嚴重（22 vs 6）。 | ⚠️ 部分解決（CNN 整體更好，但 bag-handheld boundary 是剩餘弱點） |
| 4 | Refine sweep v2 在公眾 dataset 上獨立驗證為何出現 NaN？ | NaN Diagnosis（`Phase3-Refine-Sweep-v2-NaN-Diagnosis-2026-02-09.md`） | 根因：公眾 dataset 沒有速度標籤 → speed bucket 全空 → mean 變 NaN。並非事件偵測失敗（eval_total_events = 8992）。 | ✅ 已解決（根因確認；pilot sweep 仍有效；獨立驗證需改用 speed-agnostic metrics） |
| 5 | Task 7 真實 mid-walk switch 在實際錄音下是否可行？ | Real Switch Results（`Phase3-Task7-Real-Switch-Results-2026-02-09.md`） | 4/4 switches detected、4/4 方向正確，但平均時間誤差 13.93 sec（全部 >8 sec 遲到）。 | ⚠️ 部分解決（方向偵測可行，但延遲過大；需進一步優化或列為 future work） |

---

## 已解決的核心疑慮

1. **Gold eval 誠實度**：Hungarian matching 提供了更嚴格的評估，proxy 的時間精度約 50–80 ms，可以作為 gait anchor 使用，但不應宣稱等於 HS/TO。
2. **模型比較公平性**：LOSO CV + McNemar 檢定確認 CNN 對 LogReg 的優勢具有統計顯著性。
3. **Refine sweep NaN**：已確認為 metric-definition mismatch，不影響 pilot 結果的有效性。

## 仍為 Limitation / Future Work

1. **Proxy ≠ HS/TO**：gold eval 顯示 proxy 是 timing-accurate 但 class-specific 匹配（HS vs TO）不對稱。論文需清楚陳述「我們不宣稱 proxy 等同於 HS/TO，只宣稱它是穩定可學的 gait anchor」。
2. **Bag-handheld 混淆**：4-class 中 CNN 在 bag-handheld boundary 表現不如 LogReg，可能與 bag 的動態耦合噪聲有關。需要更多 bag 資料或特徵工程。
3. **Switch 偵測延遲**：real switch 偵測方向正確但延遲約 14 秒，不足以即時反應。可能的改善方向：縮短 window_steps / confirm_steps、引入姿態特徵、或將此列為 future work。
4. **獨立驗證的 speed-aware metrics**：公眾 dataset 缺乏速度標籤，若要做 speed-resolved 獨立驗證，需要額外的速度映射層。
5. **樣本規模**：目前僅有 pilot data（少量受試者、3 組 session），結論的 generalizability 需要在正式實驗資料上驗證。

---

## 是否需要補實驗？

根據上表評估：

| 補實驗方向 | 必要性 | 理由 |
|---|---|---|
| 更多 bag 資料 & bag-handheld 特徵工程 | 中 | 4-class 的主要弱點，但若論文聚焦在 3-class（pocket+handheld），可暫列 future work |
| Switch detector 參數調整或新特徵 | 低→中 | 方向偵測已可行；延遲問題可先以 discussion 呈現，正式解決列 future work |
| 公眾 dataset speed mapping | 低 | 目前 speed-agnostic metrics 已可報告；speed-resolved 是 nice-to-have |
| 更嚴格的 negative control | 低 | Phase2D 已做過 random/shuffle 負控制；Phase3 的 learnability gate 也有 random label check |
| 正式實驗資料收集 | 高（但非現階段） | 這是整體 thesis 的下一大步，不屬於目前 Phase 3 報告收斂的範圍 |

**建議**：目前不需要急著補跑新實驗。Phase 3 的 5 份報告已足夠支撐論文的 Results 章節。Bag-handheld 混淆和 switch 延遲可以誠實地寫進 Discussion/Limitation，反而增加論文可信度。
