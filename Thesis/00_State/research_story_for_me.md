# Research story (for me) — what we are doing and why

> 這份筆記不是寫給論文審查委員看的，是寫給我自己「隨時回來都能跟上進度」用的。

## 0) 我們到底在解什麼問題（一句話）
在真實部署中「手機擺放位置/方向可能變、而且沒有 HS/TO 標註」的前提下，我們要能持續產生一個**穩定的 gait anchor（每步一點的時間基準）**，讓後續切段/對齊/訓練都能啟動。

## 1) 重要名詞（用最直覺的方式記）
- **HS/TO**：Heel-Strike / Toe-Off（腳跟落地 / 腳尖離地），傳統 gait event 的「標準答案」通常需要力板/鞋墊等儀器。
- **proxy（事件代理）**：我們先不宣稱是 HS/TO；只要它能在資料裡提供「每一步的穩定對齊點」，就能當訓練目標。
- **gait anchor**：proxy 經過 Phase3 變成「每一步一點」，可以用來切段/對齊（像步態時鐘 step-clock）。
- **p(t)**：模型對每個時間點輸出「像不像事件」的分數（event probability trace）。
- **refined events**：從 p(t) 找出每一步的峰值（加上平滑 smooth + 最小間隔 min_sep），得到更乾淨的事件點序列。

## 2) 我們的研究主線（Phase2D → Phase3）
### Phase2D：先把“訓練目標”做可信（不是先做大模型）
目標：從多種候選方法中選出「不容易被週期巧合騙到」的 proxy。

我們用三個 gate 來否證（falsification）：
1) **跨條件模板一致性**：至少跨速度（慢/中/快），模板形狀要相似。
2) **cadence / IPI sanity**：慢的步間距應該 > 中 > 快（步頻要合理）。
3) **負控制（避免自我欺騙）**：random / shuffled 也能對齊出模板就危險。

關鍵輸出（proxy catalog + 決策基準）：
- `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/30_Phase2/Phase2D/30_Phase2/Phase2D/Phase2D-Alternative-Event-Proxy-Catalog.md`
- `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/30_Phase2/Phase2D/30_Phase2/Phase2D/Phase2D-Related-Work-and-Novelty.md`

### Phase3：把 proxy 變成“可學、可用”的 anchor
Phase3 做兩件事：
1) **learnability gate（可學性檢查）**：用最簡單模型（logreg）測「proxy 標籤是否真的可被資料學到」，並用 random labels 當負對照。
2) **refinement（精煉）**：訓練 student 模型輸出 p(t)，再把 p(t) 轉成 refined events（每步一點）。

核心想法：我們不是先追求 gold HS/TO；先把“步態時鐘”做穩，讓 pipeline 能運作且可擴展。

## 3) 右口袋 baseline（已完成、可重現）
資料來源（phyphox）：
- `/Users/jerry/Desktop/THThesis/data/raw/iphone_walk_{slow,normal,fast}_60_sec/Data {1,2,3}/Raw Data.csv`

Phase3 已定案的一組（示例）：
- `half_window_sec=0.30`, `smooth_sec=0.05`, `min_sep_sec=0.40`

## 4) 最新：左口袋 + 手持（已跑完 Phase2D→Phase3，包包待補）
### 4.1 先把 zip 轉成 Raw Data.csv（已自動完成）
- extractor：`/Users/jerry/Desktop/THThesis/scripts/phyphox_extract_zips_to_raw_data.py`
- report：`/Users/jerry/Desktop/THThesis/results/dataset_cache/reports/phyphox_extract_left_handheld.md`

資料落點（現在都已有 Raw Data.csv）：
- Left pocket：`/Users/jerry/Desktop/THThesis/data/raw/iphone_walk_left_pocket_{slow,normal,fast}_60_sec/Data {1,2,3}/Raw Data.csv`
- Handheld：`/Users/jerry/Desktop/THThesis/data/raw/iphone_walk_handheld_{slow,normal,fast}_60_sec/Data {1,2,3}/Raw Data.csv`

### 4.2 Phase2D：在兩個擺放位置上快速驗證候選 proxy（magnitude）
Left pocket：
- `/Users/jerry/Desktop/THThesis/results/phase2D_proxy_benchmark_left_pocket_20260127_203426/summary.md`

Handheld：
- `/Users/jerry/Desktop/THThesis/results/phase2D_proxy_benchmark_handheld_20260127_203426/summary.md`

觀察（用人話）：  
在 left pocket 與 handheld 下，`emd_zero_crossing`、`derivative_phase` 都能維持跨速度模板一致性與合理步頻；而 energy 類方法在 handheld 更容易出現負控制也很像（風險較高）。

### 4.3 Phase3：可學性（learnability）與 refinement 結果（重點）
事件標籤輸出（供 Phase3 訓練）：
- `/Users/jerry/Desktop/THThesis/results/phase3_event_labels_crossplacement_20260127_203512/`

Learnability（logreg, tol=0.07, win=0.30）：
- `/Users/jerry/Desktop/THThesis/results/phase3_crossplacement_learnability_20260127_203533/`

Refined events（p(t) → events；含跨速度模板 corr + IPI 統計）：
- `/Users/jerry/Desktop/THThesis/results/phase3_crossplacement_refined_20260127_203644/`

最重要結論（可直接用在論文“結果/討論”）：
- left pocket / handheld / right pocket baseline 三者下：
  - IPI 都維持 **slow > normal > fast**
  - refined events 的跨速度模板相關（`template_corr_by_speed.csv`）都在高水準（約 0.94–0.98）
  - 代表「同一套 proxy→Phase3 pipeline」在這兩個新擺放位置上仍然能輸出穩定 gait anchor（至少在我們的資料與速度條件下）。

## 5) 下一步（還沒做）
1) **包包資料補齊**（bag：slow/normal/fast，各 3 組）。
2) 將 “跨擺放” 擴展到 “擺放可能中途切換”的情境：
   - 做 **placement switch detection** + **auto expert switching**
   - 目的：避免 pseudo-label 在擺放切換時污染 Phase3（長期運作必需的 safety）。
3) 把 “擺放切換偵測” 的相關工作整理進論文（概念上存在於 activity/placement recognition，但 gait event pipeline 通常不內建這種 mode switching）。

### 5.1（補充）單一模型是否需要 per-placement expert？（已先做一個答案）
我們另外做了一個「跨擺放泛化」實驗：**只用右口袋 baseline 訓練**，直接去 **test 左口袋 / 手持**。

結果（很重要的 deployability 訊息）：
- 右口袋 → 左口袋：AUC 約 0.96–0.97（兩個主線 proxy 都可以）
- 右口袋 → 手持：AUC 約 0.94–0.96（仍然很可學）

報告在：
- `/Users/jerry/Desktop/THThesis/results/phase3_crossplacement_generalization_summary.md`

這代表：至少在 left pocket / handheld 下，我們不一定需要「每個擺放位置一個 student」才能讓 Phase3 動起來；
但「擺放切換偵測」仍然是必要的 safety（避免中途換位置把 pseudo-label 汙染掉）。

另外，我們也把 train/test 做成一個小型 grid（train: right/left/handheld → test: 另外兩個）：
- `/Users/jerry/Desktop/THThesis/results/phase3_crossplacement_generalization_grid_20260128_091017/summary.md`

這個 grid 的結論更清楚：
- `derivative_phase_magnitude` 在所有方向都最穩（transfer 最一致）→ 很適合作為 Phase3 的 **global student** 候選。
- `emd_zero_crossing_magnitude` 大多也行，但在某些方向（例如 train handheld → test right）會掉得比較多 → 比較適合當備援。

另外我們也開始做 “mid-run switch” 的監控特徵探索（還在早期）：
- `/Users/jerry/Desktop/THThesis/results/phase3_switch_monitoring_takeaways_20260128.md`

目前結論是：
- 單看 `p_peak`（模型信心）對 left/right pocket 的切換不夠敏感
- 單看 step-template corr 也未必能穩定分辨 left vs right
→ 若要真的做 switch detector，可能要引入 “站立 2 秒” 估計重力/姿態的特徵，或更穩健的 step-synchronous 統計。

### 5.2（補充）我們已經做了「placement switch + auto expert」的最小可行版（先用來說故事/驗證可行性）
我們新增了一個 *部署加值* 的最小實作：用 step-synchronous window 直接做 **擺放位置分類**（right/left/handheld），
再用一個簡單的 hysteresis 規則做 “switch detection”。

這不是核心 thesis method，但它可以解決「中途換位置 → pseudo-label 可能被污染」的工程問題。

結果與說法整理在：
- `/Users/jerry/Desktop/THThesis/results/phase3_placement_switch_expert_story_20260128.md`

重點結果（目前資料）：
- placement classifier（features=xyz）：Data3 holdout accuracy 約 0.87（handheld 很好分；left/right 仍會混）
- synthetic switch simulation：大多能抓到切換（但仍有少量假切換，表示要再強化/或以 future work 呈現）

## 6) 相關工作 & 新穎性（我現在的定位）
- 我們不主張「已經解出 gold HS/TO」。
- 我們主張的是：
  1) 無標註下，如何先找到可信的 proxy（含負控制與跨條件 gate）
  2) 再用 learnability gate 驗證“可學”
  3) 最後輸出可用的 gait anchor（p(t)→refined events）
  4) 並以跨擺放（及未來擺放切換）作為部署導向的核心目標

這段在：
- `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/10_Problem/10_Problem/Research-Problem-and-Contribution.md`
- `/Users/jerry/Desktop/THThesis/Thesis/GPT/創新性分析：步態自我訓練方法的新穎程度.md`
