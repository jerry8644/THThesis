# Contribution & Novelty vs Related Work (Master’s Thesis)

> 這份筆記的目的：把「我們到底解決了什麼工程問題」以及「跟既有研究差在哪裡」講清楚，並避免過度宣稱（特別是 HS/TO）。

## A) Problem statement（工程問題一句話）
手機真實使用時 **擺放位置與方向不固定**（左/右口袋、手持、包包…），而且通常 **沒有 HS/TO 標註**；但我們仍需要產生可用的步態事件訊號，才能進行後續切段、對齊與學習（Phase3/Phase4）。

## B) Key constraints（我們面對的限制）
- **無標註**：沒有力板/鞋墊/足底壓力，也沒有人工 HS/TO labels 可大量使用。
- **跨位置/方向**：手機軸向會翻轉/旋轉，方法若依賴固定座標軸容易失效。
- **部署導向**：如果只在單一固定位置有效（例如右口袋），部署價值會大幅下降。

## C) Our approach（方法流程，用圖像化 bullet）
**Phase2D：label-free proxy discovery（先定義“可用的事件代理”）**
1) 提出多個候選 proxy（不同表示法/不同事件產生器）
2) 用 “三個 gate” 做 falsification（不只是跑指標排名）
   - Cross-condition template gate（目前是跨速度；後續擴到跨擺放）
   - Cadence/IPI sanity（慢 > 中 > 快）
   - Null-calibrated negative controls（many seeds：P99/P05）
3) 產出：少數可用的 proxy（不宣稱等於 HS/TO）

**Phase3：learnability → p(t) → refined events（把 proxy 變成可學、可用的 anchor）**
1) Learnability gate：簡單模型能否在 hold-out 仍學得動（random labels 應學不動）
2) Student model 輸出 `p(t)`（每個時間點像不像事件）
3) Peak picking（smooth + min_sep）把 `p(t)` 轉成 **one-per-step gait anchors**

## D) Thesis contributions（可寫進論文的 3–5 條）
1) **（核心貢獻）Label-free event target definition**：在沒有 HS/TO labels 的前提下，提出一個可重現的流程去「定義並選出」可用的 gait event proxy（不是直接假設事件定義已知）。
2) **Null-calibrated falsification**：用多 seed 的 negative-control 分佈（P99/P05）把「週期訊號的巧合對齊」量化，並把它變成明確的淘汰規則，而不是一次性 random shuffle。
3) **Learnability gate（Phase3 readiness）**：在進入更重的模型之前，先驗證 proxy 真的能被簡單模型學到（且 random labels 學不動），避免把“看起來漂亮的圖”當訓練目標。
4) **Proxy→anchor（工程可用的輸出）**：將 proxy 蒸餾成 `p(t)` 再精煉成每步一點的 anchors，讓結果可直接用於切段/對齊/下游任務。
5) **部署導向的擴展目標（跨擺放位置）**：把「跨位置可用」明確列為研究目標：不是只在右口袋有效，而是建立可擴展到多位置的 expert/selector 流程（B 路線）。

## E) Comparison table vs recent related work（2019–2026，含 URL）

| Work | Fixed placement assumed? | Needs HS/TO labels for training? | Axis flip handled? | Uses strong negative controls? | Our delta |
|---|---|---|---|---|---|
| Smartphone SSL GED (Applied Sciences 2025) — https://doi.org/10.3390/app152211974 | Often yes (dataset-specific) | **Yes** (HS/TO still defines target & evaluation) | Sometimes via aug; not the core | No explicit multi-seed null calibration | 我們把重點放在「先把 target（proxy）變可信」再談學習；並加入 learnability gate + null calibration。 |
| “Phone realism” supervised GED (CMBBE 2024) — https://doi.org/10.1080/10255842.2024.2423252 | Multi-carry in experiments, but still label-driven | **Yes** | Partially (depends on setup) | Not our style of falsification | 我們不靠 HS/TO labels 啟動訓練；把跨條件一致性與 anti-self-deception 當成前置 gate。 |
| Single waist IMU GED (Sensors 2025) — https://doi.org/10.3390/s25206463 | **Yes** (waist) | Yes (GT) | Not the focus | No | 我們解的是“沒有 GT 時如何找訓練目標”，並以跨速度/未來跨擺放做 gate。 |
| Terrain benchmark (IEEE TNSRE 2025) — https://doi.org/10.1109/TNSRE.2025.3596319 | Wearable multi-IMU | N/A (benchmarking) | Not the focus | No | 他們證明條件改變會讓 GED 掉；我們把條件改變（速度/擺放）變成 **淘汰 gate**。 |
| Robust real-time GED (IEEE TIM 2025) — https://doi.org/10.1109/TIM.2025.3643042 | Foot/instep IMU (strong signal) | Yes | Not the focus | No | 他們做的是 GT 下的 robust detector；我們做的是 GT 缺席時的 target discovery + learnability。 |
| Variability / reliability emphasis (Sensors 2025) — https://doi.org/10.3390/s25247652 | Controlled lab setup | Yes (GT) | Not the focus | No | 我們採用相同的「保守/變異」精神，但用在 label-free proxy discovery（P99/P05）而不是 timing RMSE。 |

> 參考我們自己的總結文件（已整理成 thesis-friendly wording）：  
> - `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/50_RelatedWork/Novelty-Check-Against-RelatedWork.md`  
> - `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/50_RelatedWork/RelatedWork-Recent-2024-2026-Curated.md`

## F) “Why better / what they don’t solve”（我們比他們多解了什麼）
多數 GED 研究在一開始就假設「事件定義（HS/TO）已知」且可大量取得（或至少可用 tolerance window 評估），因此他們主要解的是「模型/規則如何在既定事件定義下更準」。  
我們解的是 **更上游** 的問題：在真實部署更常見的限制（無 labels、位置不固定）下，如何先產生可信、可學、可用的事件代理，讓後續 learning pipeline 能啟動並可擴展到多位置。

## G) Evaluation story（我們已驗證什麼／下一步驗證什麼／不宣稱什麼）

### 已完成（目前能講的）
- **右口袋 baseline 已跑通**（Phase0→Phase2D→Phase3）：teacher proxy 可學、random control 不可學，並能輸出穩定的 one-per-step anchors。
- **Route A（外部 reference）只用來校準/對應，不當作訓練目標**：  
  FDA smartphone IMU + walkway contact edges 的 pilot 觀察（避免 over-claim HS/TO）：  
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_routeA_fda_pilot_report.md`  
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_routeA_fda_phase_mapping_report.md`

### 下一步（跨擺放位置，才有資格宣稱 deployment value）
- 補錄左口袋/包包/手持（慢/中/快），跑同一套 Phase2D→Phase3，檢查：
  - anchors 的 cadence sanity 是否仍成立
  - template consistency 是否仍成立（跨擺放 gate）
  - 是否需要 per-placement expert（B 路線）或可用單一模型（A 路線）

### 我們不宣稱（避免被審查打臉）
- 不宣稱「我們已經找到 gold HS/TO」；若需要 HS/TO，只能以 **silver reference**（walkway contact edges / shank IMU）方式呈現，並明確寫出限制。
