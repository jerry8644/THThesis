# Phase3 Cross-Placement Mainline Results (Right pocket + Left pocket + Handheld)

> Legacy note：這份是舊的 label-free gait-anchor / event-proxy 主線整理，保留作為歷史背景。2026-04-27 起，目前 Phase 3 已改為 `Task pipeline scaffold`，入口請看 `notes/08_Phase3_task_pipeline_scaffold_gap_table.md`。不要把這份文件當成現在的 thesis mainline。

這份文件把目前 **Phase3 主線**（可用於論文主結果）整理成「一套固定設定 + 一套固定輸出」，避免每次討論都要回頭翻不同的 results 資料夾。

## Mainline decision（主線定案）

- 主線 proxy（teacher / anchor source）：`derivative_phase_magnitude`
- 備選 proxy（若主線遇到反例）：`emd_zero_crossing_magnitude`
- 目標輸出：`p(t)`（event probability trace）→ peak picking → `refined events`（one-per-step gait anchors）

> 注意：這裡的 gait anchors **不宣稱是 gold HS/TO**；它是工程上可用的「每步一點」事件代理（可切段、可對齊、可當 Phase3/Phase4 的訓練目標）。

## Fixed Phase3 parameters（目前採用的一組固定參數）

- `label_tol_sec = 0.07`
  - learnability gate 的正樣本容忍窗（teacher proxy 附近多近算正例）
- `half_window_sec = 0.30`
  - 取樣本小窗長度（事件前後各 0.30s）
- `smooth_sec = 0.05`
  - 對 `p(t)` 做移動平均（去掉小抖動、保留主峰）
- `min_sep_sec = 0.40`
  - peak picking 最小間距（避免同一步被抓兩次）
- `template_window_sec = 0.30`
  - 事件模板計算視窗（用於 cross-speed template correlation 報表）

## What we have already validated (with your data)

### 1) Cross-placement learnability is stable (Right pocket → Left pocket / Handheld / Bag)

一個只用右口袋訓練出的最簡單學生模型（logreg），在左口袋/手持仍學得動：

- Summary: `/Users/jerry/Desktop/THThesis/results/phase3/phase3_crossplacement_generalization_summary.md`
- Detailed grid: `/Users/jerry/Desktop/THThesis/results/phase3/phase3_crossplacement_generalization_grid_20260128_091017/summary.md`

結論（目前的 evidence）：
- `derivative_phase_magnitude` 的跨擺放泛化最穩，適合作為 Phase3 主線 proxy（包含 bag）。

### 2) Refined events already computed (Right pocket + Left pocket + Handheld) + bag results now available

我們已用 **固定參數**（`smooth=0.05`, `min_sep=0.40`, `win=0.30`）把學生模型輸出轉成 `refined events`，並產生跨速度 template correlation 報表：

- Derivative mainline refined run:
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_refined_global_20260128_091322__derivative_phase_magnitude/README.md`
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_refined_global_20260128_091322__derivative_phase_magnitude/refined_events_summary.csv`
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_refined_global_20260128_091322__derivative_phase_magnitude/template_corr_by_speed.csv`

Bag placement update (2026-01-31):
- Bag is now recorded and included; the quickest bag-focused digest is:
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_crossplacement_bag_summary.md`
- Full cross-placement rerun (Phase2D + Phase3 per placement):
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_crossplacement_20260131_212428/summary.md`
- Stronger deployability check (train right pocket → test bag):
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_crossplacement_bag_generalization_20260131_2125/summary.md`

## Deployment add-on (cross-placement becomes a “core selling point”)

如果我們把「跨擺放」當主賣點，光證明 proxy 可學/可 refine 還不夠，還需要處理：
- 使用者走到一半換位置（右口袋→手持/包包）時，系統不要崩
- 要能判斷「現在是哪種擺放」或至少偵測到“狀態切換”

目前已有一個可工作的 MVP：
- placement classifier（step-window softmax, xyz features）：
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_placement_classifier_20260128_153631_xyz/summary.md`
- switch 模擬（synthetic concatenation）：
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_placement_classifier_20260128_153631_xyz/switch_sim_v3/summary.md`

Bag update (2026-01-31):
- We reran the deployment add-on including **bag** as a 4th placement class:
  - `/Users/jerry/Desktop/THThesis/results/phase3/phase3_placement_switch_expert_story_bag_20260131.md`

## What’s missing (next stress tests)

- **Bag** placement（弱耦合/高自由度）：這會是跨擺放主張最有說服力的 stress test。
- **Real mid-run switch recording**（非合成）：同一段錄製中途換擺放，用於驗證 switch delay / false positives。
