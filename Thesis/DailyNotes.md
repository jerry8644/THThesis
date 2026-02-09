---
color: "linear-gradient(45deg, #23d4fd 0%, #3a98f0 50%, #b721ff 100%)"
---
##### 0209
自從上次做了不同擺放位置的實驗之後就沒有後續了，今天開始重新啟動，早上獲得一些啟發，如果筆記都給AI做，完全沒有用，筆記應該要是我自己的輸出，這樣整理出來的東西才有用。
##### 0114
MCP一直有問題，之前的對話還可以使用MCP，但是只要開啟新對話後就沒辦法使用，codex也一直修不好，現在修好了。
發現跟GPT對話他都一直在告訴我他怎麼做，這樣我自己沒有思考，所以我寫了[[多模式研究對話 Prompt（含 Mode 規範）|GPT Coach prompt]] 以後都用這些mode跟gpt討論論文。
重新定義了Phase 1的目標，明天跟GPT討論要怎麼達到Phase 1目標，用mode 2。
##### 0112
架好論文開發的MCP
##### 0111
大致上看過[[Heuristic-based Gait Event Candidate Generation]]，目前沒什麼想法關於要修正的部分，先放著。
今天發現花太多時間在跟GPT對話，大部分時間都只是在叫他下一步or檢查看看，這樣時間花費的沒有價值，直接叫他做完一大段再來思考比較有用，or叫他生成的同時開啟新對話跟他討論想法。
GPT完成了phase 1&2，code都沒有看過，我有叫他整理了他做了什麼，已經做成筆記放在[[Phase1-Heuristic-Baseline]]＆[[Phase2-Pseudo-Label-Filtering]]。
next step-><mark style="background: #FF5582A6;"> check 他實際上做了什麼 ＆ 提出自己的idea</mark>
##### 0109
製作[[Heuristic-based Gait Event Candidate Generation]] 還沒檢查內容。
next step-> <mark style="background: #FF5582A6;">check [[Heuristic-based Gait Event Candidate Generation]] 內容
</mark>
##### 0108
把所有的筆記入口整理成[[Efforts/Thesis/Index]]，以後更方便總覽所有內容了。
開始處理資料，畫完圖片，接下來分析圖片差異，觀察完趨勢差異，並以記錄在[[Phase0-Data-Collection]]。
next step-><mark style="background: #FF5582A6;">把觀察到的規則轉為機器可以執行的規則</mark>
##### 0107
進入實作部分，與GPT討論，對話在[這邊](https://chatgpt.com/share/695dffde-be60-8011-977f-5c7ee91c5dfb) ，先從收資料開始做起，已收集資料完畢。
##### 0106
閱讀完[[Gait Partitioning Methods A Systematic Review]]，也把Related Work寫在這個頁面了，接下來進入實作部分
##### 0105
讀完了GPT分析的[[為什麼 Gait Analysis 很少使用 Self-Training 方法？|背景知識]]，還有[[創新性分析：步態自我訓練方法的新穎程度|回應]]，整理出[[為什麼 gait 研究從「參數預測」轉向「事件偵測」|步態研究的主流方向變更脈絡]]，接下來往我的論文題目研究方法的細節做更深入的整理。
開始整理我的論文資料，目前有[[Chater 1 ver.1]]、[[Chapter 3 ver.1]]、[[Chapter 4 ver.1]]。
GPT有幫我整理了必讀的[[必讀論文清單與閱讀順序|論文清單]]，還有[[閱讀 × 實作行動策略|讀論文與實際行動的策略]]（下次開始做論文前先看這篇了解怎麼行動）
開始閱讀論文[[Assessment of spatio-temporal gait parameters from trunk accelerations]]，這篇論文說明了因為步態事件是結構性的，所以步態事件在缺乏量測的狀態下估計還是可以值得參考的，我把這篇文章可以放在related work的段落寫在[[Related Work]]。

**接下來閱讀[[Gait Partitioning Methods A Systematic Review||這一篇]]，一樣需要寫這篇在related work可以怎麼寫。** 

##### 0102
上次有叫chatgpt幫我找了幾篇文章，閱讀他們，幫助自己補充一些背景知識，在沒有背景知識之下，我很難做出自己的決策，先從閱讀開始，才能夠延伸東西。
閱讀chatgpt的回應
	看起來他給我的回應還是卡在跟前面我想的差不多，都是優化各個位置，但是實際上我一直不知道要怎麼樣做才能找到一個方式可以優化這件事，而且要用不同的研究方法，不能只是優化他們的數據，這對於目前的我來說，是研究上最為困難的點
可以先整理目前已知的觀念[[GPT對話]]
GPT推薦我做「自我優化步態事件檢測器」，這是他分析的[[GPT對話#^background-research|優點]]，為了怕他亂回答我，我把它貼給我的優點重新開啟新的對話，問他這個題目當作論文題目好不好，這是他的[[GPT對話#^response|回應]]
##### 1230
以個人化自我監督式訓練的角度切入看看
##### 1229
chatgpt給我的創新點不夠，我需要自己整理資訊融會貫通一下
##### 1225
延續昨天做的	
	整理related info
		- [[問題定義]]
		- [[最終目標]]
		- [[前人解決方法]]
		- [[相關論文]]
		- [[小結]]


##### 1224
把我的思路整理清楚
我之前的題目是什麼？
根據步態的差異，測量出人的恢復時間，總覺得這個東西有點問題，因為老師確實說得沒錯，每天測也可以，而且如果我是要預測的話，那會變成我在找哪些東西標籤是有相關的
-> 再跟chatgpt聊一下這個東西，說不定會有其他的想法
*New Idea:* 步態在不同擺放位置的差異，已經被證明出資訊相當不穩定，但是這些資訊不是不可辨識的，只是需要相對應的處理，就一樣可以有效辨識出使用者的步態。
TODO: 
	整理related info
		- [[問題定義]]
		- [[最終目標]]
		- [[前人解決方法]]
		- [[相關論文]]驗證我的這個[[前人解決方法]]有效
## 2026-02-09 研究工作交接系統
- 在 Cursor 和 GPT 設計並實作了一套跨 AI handoff 機制（ai-handoff.md + 專用 instructions + commands），目標是讓 Cursor / Codex / Claude Code 可以共用同一份研究狀態，隨時切換工具都不用重新解釋上下文。
- [Claude] Handoff 驗證完成：Claude 成功依照 `ai-handoff-claude-instructions.md` 讀取狀態、產生接手摘要、更新 `ai-handoff.md`。Cursor → Claude 單向接力確認可運作，等 Cursor 回來檢查即完成完整往返。
## 2026-01-20 00:12
2026-01-20
Phase 2-A kickoff (chosen): test whether preserving directional info (single-axis) improves label-free structural stability vs acceleration magnitude.
Scope: no ground truth, no physiological event definition, no turning removal unless explicitly added later.
Plan:
1) Representations: (a) |a| magnitude, (b) ax, ay, az (device axes), optionally (c) gyro axes if available.
2) Minimal event proxy: fixed peak picking on each representation with minimal params (e.g., prominence or z-score threshold); keep identical across reps as much as possible.
3) Metrics (label-free):
   - Temporal regularity: inter-peak interval CV, IQR/median.
   - Within-record consistency: segment into equal windows; compare Δt distributions (e.g., Wasserstein distance / KS) across segments.
   - Cross-speed consistency: compare metric stability across slow/normal/fast; look for systematic improvement of any axis over magnitude.
Success: systematic, parameter-insensitive improvement for some axis across all criteria and speeds.
Kill: improvement only via tuning, only at one speed, or no axis differs meaningfully from magnitude.
Next actions: implement analysis script + produce summary plots/tables per recording and aggregate.

