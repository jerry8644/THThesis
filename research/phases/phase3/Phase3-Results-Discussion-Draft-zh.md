# Phase 3 Results & Discussion（中文草稿）

> 建立時間：2026-02-09
> 建立者：[Claude]
> 說明：這是論文 Phase 3 結果與討論章節的中文草稿，供作者（Jerry）審閱、修改、最終轉成英文。
> 這份草稿基於 5 份 Phase 3 實驗報告，以及 research_story_for_me.md 和 Phase3-Experiment-Plan.md 的脈絡。

---

## Results

### 3.1 Proxy 對 Gold Standard 的時間精度（Gold Evaluation）

為了評估 Phase 3 refined events 與臨床 gold standard（HS/TO）之間的一致性，我們在 211 筆公眾臨床步態資料上使用 Hungarian matching（最大容忍 0.15 秒）進行嚴格配對評估。

結果顯示：Heel-Strike（HS）的 F1 為 0.63（precision 0.58, recall 0.71），Toe-Off（TO）的 F1 為 0.74（precision 0.61, recall 0.77），整體 MAE 約 50–80 毫秒。相較於 greedy matching（傾向高估），Hungarian matching 提供了更保守且誠實的評估。

**關鍵觀察**：proxy 在「時間對齊」上表現合理——MAE 落在 50–80 ms，與許多 IMU-based 步態事件偵測系統的報告精度相當。然而，HS 和 TO 的 class-specific 匹配呈現不對稱，這與我們的 proxy 設計一致：我們從未宣稱 proxy 能區分 HS 與 TO，它只是提供「每步一點的穩定對齊基準」。Best-fit 配對（不區分 HS/TO、只看最近的事件）的 MAE 低至 49 ms，進一步支持 proxy 作為 timing anchor 的可用性。

### 3.2 擺放位置分類：CNN vs LogReg（3-class LOSO CV）

為了公平比較 CNN 與 LogReg 在擺放位置分類上的表現，我們採用 Leave-One-Session-Out（LOSO）交叉驗證，在 3 個 class（handheld, left pocket, right pocket）上進行。

CNN（2-layer, raw xyz 輸入）的平均準確率為 95.8%（std=0.71%），LogReg（engineered xyz features）為 90.2%（std=2.01%）。CNN 在所有三個 fold 上皆優於 LogReg，且 fold 間變異更小。McNemar 檢定（pooled folds）確認差異具有高度統計顯著性（χ²=95.44, p≈0；b=206, c=49），即 LogReg 答錯但 CNN 答對的案例數遠多於反向案例。

**意義**：這回應了先前審計中「CNN 是否只是因為更多參數才贏」的疑慮。在 session-level 分割下，CNN 確實學到了比手工特徵更有用的 raw signal 結構，且優勢不是 overfitting 的假象。

### 3.3 擴展到 4-class（含 bag）的擺放位置分類

將分類擴展到 4 個 class（加入 bag），我們使用 Data1+Data2 訓練、Data3 holdout test 的分割方式。CNN v2 的 test accuracy 為 88.75%，LogReg 為 86.81%（差距 +1.94pp）。

混淆矩陣分析揭示了一個有意義的結構差異：CNN 大幅改善了 left pocket 與 right pocket 之間的混淆（從 28+34 降到 6+7），但在 bag-handheld boundary 上反而比 LogReg 更容易混淆（true handheld→pred bag：CNN 22 vs LogReg 6）。

**解讀**：CNN 更能捕捉 raw window 中的結構差異（特別是 pocket 的 left/right 對稱性問題），但 bag 的動態變異性高（因為 bag 的運動與身體的耦合方式不固定），使得 CNN 在沒有足夠 bag 訓練樣本的情況下更容易被 bag 的類 handheld 模式所誤導。

### 3.4 Refine Sweep v2 獨立驗證的 NaN 問題

在公眾臨床 dataset 上跑 refine sweep v2 的獨立驗證時，`corr_mean` 和 `ipi_cv_mean` 均報告 NaN。經診斷，根因為：公眾 dataset 的檔案名稱不含速度標籤，因此 `_speed_from_dataset()` 對全部 211 筆資料回傳 `unknown`，導致 slow/normal/fast 三個 speed bucket 全部為空集合，取均值時產生 NaN。

這不代表事件偵測失敗（`eval_total_events = 8992` 顯示事件仍被正常偵測到），而是 metric 的定義在跨 dataset 時不相容。

**處理方式**：pilot sweep 的參數選擇仍然有效（因為 pilot 資料有速度標籤）。對於獨立驗證，改用 speed-agnostic metrics（事件數、事件時間誤差 vs gold labels）報告即可。

### 3.5 Task 7：真實 Mid-Walk 擺放切換偵測

在 4 組真實錄音（right_pocket→handheld、handheld→right_pocket、right_pocket→bag、bag→handheld）上測試 placement switch detector（window_steps=12, confirm_steps=5, margin=0.25, init_steps=20）。

結果：4/4 次切換均被偵測到，且 4/4 次切換方向判斷正確。然而，平均絕對時間誤差為 13.93 秒，全部 4 次的偵測時間均晚於預期切換點超過 8 秒。

**解讀**：pipeline 能「知道有切換發生、也知道切換方向」，但反應速度不足。這主要受限於 confirm_steps=5 的保守設定（需要連續 5 個 step window 確認才觸發），以及 step-synchronous 特徵在切換瞬間的過渡期模糊性。

---

## Discussion

### 核心貢獻的定位

Phase 3 的實驗結果支持以下核心主張：

1. **Proxy 作為 gait anchor 的可用性**：gold eval 顯示 proxy 的時間精度約 50–80 ms MAE，雖然不等同於 HS/TO，但足以作為 pipeline 中的步態時鐘（step-clock），為後續切段、對齊、訓練提供穩定基準。

2. **Proxy 的可學性（learnability）**：CNN 在 LOSO CV 下達到 95.8% 的 3-class accuracy，且在 4-class 擴展中仍維持 88.75%，確認了 Phase2D proxy 標籤確實攜帶可被模型學到的結構化資訊，而非隨機噪聲。

3. **跨擺放位置的適用性**：3-class 和 4-class 結果顯示同一套 pipeline 可以在不同擺放位置下運作，且 CNN 對 raw signal 的建模能力在 pocket 類別上帶來顯著改善。

### Limitations

1. **Proxy ≠ HS/TO**：gold eval 中 HS 和 TO 的 class-specific F1 不對稱，反映了 proxy 本質上是 timing anchor 而非 physiological event label。論文不應 overclaim proxy 等同於 gold standard 步態事件。

2. **Bag-handheld 混淆**：4-class 中 bag 與 handheld 的混淆率偏高，可能因為 bag 的動態與身體耦合方式不穩定，且目前 bag 的訓練樣本較少。

3. **Switch 偵測延遲**：real switch 偵測平均延遲約 14 秒，對於即時應用場景不夠理想。這部分受限於保守的確認窗口設定與 step-synchronous 特徵的過渡期模糊。

4. **樣本規模**：目前所有實驗均基於 pilot data（少量受試者、3 組 session），結論的 generalizability 需要在正式實驗資料上進一步驗證。

5. **Speed-aware 獨立驗證**：公眾 dataset 缺乏速度標籤，限制了 speed-resolved metrics 的獨立驗證能力。

### 與 Phase2D 的銜接

Phase 3 的結果回溯支持了 Phase2D 的 proxy 設計決策：
- Phase2D 的三道 gate（跨條件模板一致性、cadence/IPI sanity、負控制）成功篩選出了穩定且可學的 proxy。
- Phase 3 證實 `derivative_phase_magnitude` 在跨擺放泛化中表現最一致（參見 cross-placement generalization grid），驗證了 Phase2D 選擇此 proxy 作為主線的合理性。

### Future Work

1. **Bag 資料擴充與特徵工程**：增加 bag 的訓練樣本並探索 bag-specific 特徵（例如耦合噪聲的頻率特性），預期可以改善 bag-handheld 混淆。
2. **Switch 偵測加速**：探索更靈敏的 detector 設定（如縮短 confirm_steps）、引入姿態特徵（站立時的重力方向估計）、或使用 change-point detection 方法。
3. **正式實驗資料收集與驗證**：在更多受試者、更多擺放情境、更長錄音時間下驗證整體 pipeline 的穩健性。
4. **Speed mapping for independent eval**：為公眾 dataset 加入速度映射層（例如基於 cadence 的自動速度估計），使 speed-aware metrics 的獨立驗證成為可能。
