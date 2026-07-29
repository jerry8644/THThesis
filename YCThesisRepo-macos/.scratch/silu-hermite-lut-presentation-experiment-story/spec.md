# SiLU Hermite-LUT 實驗敘事重寫規格

Status: ready-for-agent

## Problem Statement

目前簡報第 5–15 頁有正確數據與研究觀察，但內容從 metric 名稱與結果開始，
缺少實驗動機、最小設定與前後因果。沒有參與實作的老師難以理解每個實驗在
比較什麼、為什麼上一個結果會導向下一個實驗，以及做完後究竟回答了哪個
疑問。大量未翻譯的專業術語也讓主頁更接近技術文件，而不是會議簡報。

## Solution

把第 5–15 頁改寫成一條逐步排除疑問的研究故事。每頁固定以「為什麼做、
怎麼測、看到什麼、得到的答案／下一個問題」組織，第一次出現的 metric 或
mechanism 必須用一句白話解釋。第 4 頁先提供整體實驗路線，讓聽眾知道研究
會先找差異、再追原因、接著檢查模型品質與 error mechanism，最後回到 proof
cost 與 budget decision。主頁維持簡報密度，完整數據繼續留在一對一附錄。

## User Stories

1. 身為老師，我希望第 4 頁先看到完整實驗路線，以便知道後續 11 個實驗為何按這個順序進行。
2. 身為老師，我希望每個觀察頁先說上一個實驗留下的疑問，以便理解下一個實驗不是任意增加的。
3. 身為老師，我希望每頁都說明實驗目的，以便知道這個實驗要排除哪一種可能解釋。
4. 身為老師，我希望每頁都用一至兩句交代比較組與控制條件，以便不用閱讀技術文件也能理解設定。
5. 身為老師，我希望每頁只保留一個主要 observation，以便在口頭報告時快速抓到重點。
6. 身為老師，我希望每頁明確說出實驗回答了什麼，以便分清數據與研究結論。
7. 身為老師，我希望每頁最後帶出下一個仍未解決的問題，以便自然進入下一頁。
8. 身為非實作者，我希望 RMSE 第一次出現時被解釋為 approximation output 的平均誤差大小。
9. 身為非實作者，我希望 fixed-point 被解釋為 circuit 真正使用的整數化與 rounding，而不是只看到英文術語。
10. 身為非實作者，我希望 relative L2 被解釋為相對於原輸出尺度的整體誤差，以便理解它和 absolute RMSE 不同。
11. 身為非實作者，我希望 ΔPPL 與 Top-1 gate 被解釋為模型品質是否退化的判斷，而不是只看到門檻公式。
12. 身為非實作者，我希望 normalized propagation gain 被解釋為 error 從 activation 傳到 downstream boundary 的相對倍率。
13. 身為非實作者，我希望 up branch 被解釋為 SwiGLU 中和 SiLU output 相乘的另一條訊號。
14. 身為非實作者，我希望 factorial experiment 被解釋為用四種受控 MLP 組合分開 activation 與 gating effect。
15. 身為老師，我希望先看到相同 LUT 資源下 GELU／SiLU 的差異，再討論完整模型，以免把 model architecture confounder 當作 activation effect。
16. 身為老師，我希望 total error 較高後立即拆開 floating interpolation 與 circuit rounding，以便知道差異從哪裡來。
17. 身為老師，我希望 function-level 結果之後先進入受控 MLP，再進入 pretrained model，以便研究層級逐步擴大。
18. 身為老師，我希望模型品質全部通過後仍保留 corpus-conditioned direction，以便討論下一階段研究問題。
19. 身為老師，我希望 propagation observation 能自然導向 SwiGLU up-branch mechanism，而不是突然出現一個新實驗。
20. 身為老師，我希望 observed attenuation 後緊接 controlled interventions，以便知道為什麼不能把 0.445× 當成固定折扣。
21. 身為老師，我希望 trace intervention 後再用 matched four-arm MLP 檢查 robustness，以便分清單一模型 observation 與一般 mechanism。
22. 身為老師，我希望 mechanism 研究結束時標示敘事轉折，再開始 proof-cost 問題，以便理解兩條研究問題線的關係。
23. 身為老師，我希望 proof-cost comparison 只改 activation-specific LUT／witness，以便秒數能回答移植是否額外昂貴。
24. 身為老師，我希望 budget 頁整合前面的 quality、error 與 cost，以便形成實際選擇，而不是再報一張獨立表格。
25. 身為報告者，我希望主頁不出現完整 18-cell matrices，以便維持投影片可讀性。
26. 身為審查者，我希望每個 data-bearing 主頁仍指向自己的完整附錄，以便需要時追查每個 corpus、budget、seed 或 timing run。
27. 身為審查者，我希望所有數值保持來自現有 final evidence，以免敘事重寫改變研究結果。
28. 身為報告者，我希望第 16–18 頁能承接新的實驗故事，以便結論與下一步不會退回術語清單。

## Implementation Decisions

- 第 4 頁改成「實驗路線與公平比較」頁，使用五階段白話流程呈現 controlled function、numerical source、model quality、mechanism 與 proof-cost／budget。
- 第 5–15 頁使用一致的四段式語言：為什麼做、怎麼測、看到什麼、得到的答案／下一個問題。
- 頁面標題優先描述研究問題或已得到的答案，不用 metric 名稱單獨充當標題。
- 每頁的「怎麼測」只保留比較 arms、關鍵控制條件、資料範圍與主要 metric；implementation details 留在附錄或來源文件。
- 第 5–7 頁形成 activation-level → numerical source → controlled MLP 的遞進。
- 第 8–10 頁形成 model-quality gate → corpus-conditioned direction → architecture-conditioned propagation 的遞進。
- 第 11–13 頁形成 observed up-branch behavior → controlled up intervention → matched factorial robustness 的遞進。
- 第 14–15 頁形成 matched activation proof cost → quality／fidelity／cost budget decision 的遞進。
- 專業術語第一次出現時使用括號或短句翻成白話，但保留 canonical term 方便和附錄、論文及程式輸出對照。
- 所有既有一對一附錄及其完整數據保留；若主頁用詞改變，附錄標題與數據不需同步改成白話，只需維持對應關係。
- 不新增 ADR 或 glossary term，因為這次是可逆的簡報敘事更新，既有 domain language 足以描述研究。

## Testing Decisions

- 最高 public seam 是最終 Markdown deck；測試讀者看得到的頁面結構與敘事，不測文字產生過程。
- 驗證第 5–15 頁各自包含「為什麼做」「怎麼測」「得到的答案」三個明示標記。
- 驗證第 5–14 頁各自明確帶出下一個研究疑問，第 15 頁則收束為 budget decision。
- 驗證第 4 頁包含從 controlled comparison 到 budget decision 的完整研究路線。
- 驗證第 5–15 頁仍各有且只有一個專屬附錄引用，附錄 5–15 仍完整存在。
- 驗證主要數值、gate definition、standalone proof boundary 與負 ΔPPL 限制沒有因白話改寫而改變。
- 驗證 Markdown tables 每個 contiguous table 的 column count 一致，且 diff 沒有 whitespace errors。
- 以簡報重寫前的 commit 為 fixed point 執行 Standards 與 Spec 兩軸 review。

## Out of Scope

- 重跑、重新分析或修改任何實驗。
- 修改 final machine-readable evidence、raw traces、proof artifacts 或 protocol。
- 製作 PPTX、視覺設計、動畫或講者逐字稿。
- 新增研究背景或重述 GELU-only 的既有研究發現。
- 移除完整附錄、合併多個主頁到同一附錄，或把完整矩陣搬回主頁。
- 宣稱 SiLU 優於 GELU、SwiGLU 固定抑制 error、negative ΔPPL 表示模型改善，或 standalone activation proof 等同 full-model proof。
- 改變既有研究結論、品質門檻或 budget recommendation。

## Further Notes

- 主頁的目標讀者是知道語言模型與研究方法、但沒有參與此實驗實作的老師與實驗室成員。
- 「白話」代表補足研究因果與詞義，不代表刪除可回查的 canonical term。
- 完整數據繼續採用主頁與附錄一對一方式；本次重點是讓主頁先建立理解，再讓附錄提供查證。
- 使用者已預先同意本規格的 testing seam 與敘事決策，不需再次等待確認。
