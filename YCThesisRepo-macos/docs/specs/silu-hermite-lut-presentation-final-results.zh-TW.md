# SiLU Hermite-LUT 最終成果簡報更新規格

## Problem Statement

目前的 Markdown 簡報已具備清楚的進度與研究敘事，也正確呈現最終
model-quality gate；但其中仍混有較早實驗批次的單一 corpus up-branch
比例、sensitivity 數字與 proof timing。這會讓老師在會議中看到和最終
audited bundle 不一致的數字，也會弱化「Hermite-LUT 不只在 GELU 有效」的
主要證據。簡報還缺少三種 budget 的用途式解讀，因此容易把「全部通過」
誤讀成「三種 budget 沒有差別」。

## Solution

以 final matched-study bundle 為唯一數據來源，更新所有過期數字，將
up-branch 結果改成三語料與 pooled observation，補充 activation error
無法單獨解釋 corpus-conditioned ΔPPL 的觀察，並新增一頁
budget transferability／Pareto 選擇。整份簡報維持一頁一個訊息、白話、
可直接作為 PPT base 的形式，主線依序為可移植性、品質證據、誤差機制、
proof 成本、budget 選擇與下一步研究。

## User Stories

1. 身為報告者，我希望第一頁直接回答 Hermite-LUT 是否能從 GELU 移植到 SiLU／SwiGLU，以便老師先掌握研究結論。
2. 身為老師，我希望知道為什麼選 SiLU，以便理解這個 activation 對通用性驗證的價值。
3. 身為老師，我希望知道 SiLU 為何能沿用 Hermite-LUT，以便分清 proof 架構可重用與數值行為需重驗的差異。
4. 身為研究者，我希望受控函數比較與完整模型比較被分開，以免把 activation effect 和跨模型 confounders 混在一起。
5. 身為研究者，我希望所有品質結果都以各模型自己的 baseline 表示，以免直接比較不同 tokenizer 的 raw PPL。
6. 身為老師，我希望看到每個 budget 的 GPT-2 3/3 與 LLaMA-2 3/3，以便確認 transferability 證據涵蓋三個 corpora。
7. 身為老師，我希望 negative ΔPPL 的解讀被限制為變化方向，以免把 non-degradation 說成模型改善。
8. 身為研究者，我希望三語料的 ΔPPL 方向都保留，以便討論 corpus-conditioned behavior。
9. 身為研究者，我希望 activation error 與 ΔNLL 的小相關性被呈現為觀察，以便下一步不只追 activation RMSE。
10. 身為老師，我希望 normalized propagation gain 有分母效應警語，以免把較高 gain 直接解讀成較差 absolute error。
11. 身為研究者，我希望真實 SwiGLU trace 同時呈現 LAMBADA、PTB、WikiText-2 與 pooled ratio，以免單一 corpus 代表全部。
12. 身為研究者，我希望 up-scale、shuffle 與 alignment sensitivity 使用 pooled 最終數字，以便說明 SwiGLU 可抑制也可放大。
13. 身為老師，我希望 factorial interaction 同時呈現代表值與跨 numerical regimes 的穩健性，以免只看一個 point estimate。
14. 身為老師，我希望 proof 秒數同時呈現 matched GELU 與 SiLU，以便秒數具有比較意義。
15. 身為研究者，我希望 proof timing 使用 final warm medians，以免簡報和 audited artifacts 不一致。
16. 身為老師，我希望知道 proof 成本主要由 activation 還是 budget 決定，以便理解移植成本。
17. 身為研究者，我希望 512、8,192、32,768 的用途分開說明，以便討論成本敏感、中間折衷與最高 fidelity。
18. 身為老師，我希望知道三種 budget 都是 Pareto non-dominated，以免被迫選出沒有根據的 universal winner。
19. 身為報告者，我希望每頁只保留一個主要訊息，以便直接轉成 PPT 而不需再次大量刪文。
20. 身為會議參與者，我希望結尾列出下一步研究決策，以便把實驗觀察轉成可討論的研究方向。
21. 身為審查者，我希望附錄保存 model × corpus × budget 的精確 ΔPPL／Top-1，以便需要時追查主張。
22. 身為審查者，我希望所有簡報數字能回查 final machine-readable artifacts，以便避免手動轉錄漂移。

## Implementation Decisions

- final matched-study bundle 是簡報數據的唯一 source of truth。
- 簡報主張使用 Cross-Model Transferability，不宣稱 activation、model 或 MLP architecture 的普遍優劣。
- Model-Quality Non-Degradation Gate 使用 signed relative ΔPPL 單邊門檻與 Top-1 下限；負 ΔPPL 不作改善主張。
- 真實 up-branch 頁以三語料各八筆 trace 與 pooled result 為主要單位，不再用 PTB 單一 ratio 代表全部。
- Up-Branch Sensitivity 使用 pooled observed、shuffle、magnitude-aligned、magnitude-anti-aligned 與 4× scale conditions。
- Factorial 頁保留 parameter-matched、1× input 的代表值，並增加所有 matching design × input scale 的 CI 方向摘要。
- Proof 頁使用 matched production benchmark 的 warm prove median，GELU 與 SiLU 並列。
- 新增 Budget Transferability Analysis 頁，分開表達 smallest stable、middle trade-off 與 highest fidelity，不指定 universal winner。
- activation-error correlation 以範圍與「弱相關」白話呈現，不加入逐層詳細表。
- 主簡報維持短句與小表格；精確 model-quality 和 factorial intervals 留在附錄。
- 不新增研究背景、GELU-only 歷史成果、ZKTorch-style SiLU 或 full-model proof 主張。

## Testing Decisions

- 最高 public seam 是最終 Markdown deck；驗證一頁一個二級標題、頁碼連續且敘事順序完整。
- 所有更新數字直接和 final up-branch、factorial、proof-cost、budget-frontier 與 model-quality machine-readable summaries 核對。
- 驗證舊的 PTB-only `0.427×` 主張與舊 proof medians 不再作為整體結論出現。
- 驗證 gate 仍為 signed `relative ΔPPL ≤ +0.1%` 且 `Top-1 ≥ 0.99`，三個 budget 均為 GPT-2 3/3、LLaMA-2 3/3。
- 驗證負 ΔPPL、normalized gain、cross-model raw metrics 與 standalone proof boundary 的限制仍保留。
- 驗證 Markdown 沒有空白錯誤，並檢查本次 diff 只包含簡報工作流文件與目標簡報。

## Out of Scope

- 重跑或修改任何模型、activation、factorial、up-branch 或 proof 實驗。
- 修改 final bundle、raw records、圖表或 machine-readable summary。
- 製作實際 `.pptx`、設計投影片視覺主題或加入動畫。
- 加入新的研究背景、GELU-only 已知發現或技術實作細節。
- 宣稱 SiLU 優於 GELU、SwiGLU 固定抑制誤差、negative ΔPPL 代表模型改善，或 standalone activation proof 等同 full-model proof。
- 選出所有用途通用的最佳 budget。

## Further Notes

- 最終 protocol SHA-256 為 `76e421eadc01c98a17b618728f1af82f87fc3a0b4eee37c4dbf21355ece36605`。
- 最終 pipeline 驗證為 Python 104/104、Rust release 9/9。
- 本規格沿用專案 glossary 中的 Cross-Model Transferability、Corpus-Conditioned Signed Bias、Gated Error-Scaling Identity、Up-Branch Sensitivity Analysis、Matched Activation Proof-Cost Benchmark 與 Budget Transferability Analysis。
