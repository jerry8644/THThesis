# MCP Usage Guide

> 專案導航見 [INDEX.md](INDEX.md)。  
> **Workflow Optimizer**：持續優化所有 workflow（含 agent 使用方式）→ 見 [INDEX.md#常用指令](INDEX.md) 與 [Thesis/00_State/agent_usage.md](Thesis/00_State/agent_usage.md)。啟動：`python3 scripts/workflow_optimizer.py --daemon`；停止：建立 `configs/workflow_optimizer_stop`。

[adn](##adn) → 記錄當下還沒想清楚、可能會被推翻的原始想法`Daily Notes`
[aml](##aml) → 紀錄這個 session 實際做了哪些事（事實，不是想法）`90_MCPLogs/`  
[atk](##atk) → 把 AI 工具對話記錄到 Thesis Kanban（寫入指定 lane）  
[psu](##psu) → 把已經確定的結論寫進專案狀態，之後不能假裝沒發生 `state.md` `decisions.md` `backlog.md`
[prpn](##prpn) → 檢查一段研究想法是否已成熟到「可以寫成論文段落」 "不寫入檔案"
[prpnc](##prpnc) → 檢查一段研究想法是否已成熟到「可以寫成論文段落」`20_Research_Phase/`
[lws](##lws) → 讀取目前整個專案的狀態  
[gns](##gns) → 讀取 state.md 的 Next State (Tentative)  
[as](##as) → 搜尋相關學術論文  
[af](##af) → 抓取指定學術論文內容  
[cr](##cr) → 讀取專案內的程式碼檔案  
[cep](##cep) → 提出程式碼修改建議（不寫檔）  
[cec](##cec) → 實際修改並寫入程式碼  
[rt](##rt) → 執行指定的實驗或任務  
[sr](##sr) → 列出目前的實驗結果或輸出
[gcs](##gcs) → 產生 Codex Cloud 狀態檢查 prompt  
[gcb](##gcb) → 產生 Codex Cloud backlog 執行 prompt

> 討論與思考在 ChatGPT，實際執行與狀態記錄在 Codex。

---

## Telegram Bridge (Codex ↔ Telegram)

用途：把 Telegram 當成「遠端版 Codex 對話介面」：你在手機送一句話，bridge 會接續你本機的 Codex session 回你一段回答（包含成功送出的 ACK）。

快速開始（一次性）：

1. 用 Telegram 的 @BotFather 建立 bot，拿到 token。
2. `./tools/codex_telegram_bridge/once.sh`（會提示輸入 token、建立 config，然後前景啟動；用完 Ctrl-C 結束）
3. 在 Telegram 對 bot 發 `/bind`

手機端常用：

- 直接送一段文字＝送出一個 inbox job（等同 `/job <intent>`）
- `/toggle off` 暫停推送（仍可收指令）
- `/cat results/xxx.md` 或 `/tail .codex/mcp_server.log 200` 讀檔

## adn

用途：  
記錄當下還在思考、可能是錯的、尚未形成結論的想法。

寫入位置：  
`DailyNotes.md`

使用方式：
adn
content: <你的原始想法>

什麼時候用：

- 我在懷疑一個設計
- 我有靈感但還沒驗證
- 我不想讓這個想法約束未來

---

## aml

用途：  
記錄這個 session 實際做了哪些事（客觀事實）。

寫入位置：  
`90_MCPLogs/`

使用方式：
aml
content: <這個 session 做了什麼>

原則：

- 不寫推理
- 不下結論
- 像研究版的 commit message

---

## atk

用途：  
把不同 AI 工具的對話記錄寫進 Thesis Kanban 的對應 lane。

寫入位置：  
預設：`/Users/jerry/Desktop/THThesis/Thesis/Thesis Kanban.md`  
（可用 path 覆蓋）

使用方式：
atk
lane: <欄位名稱，例如 ChatGPT/MCP/Codex Cloud RA>
title: <卡片標題（對話主題或任務）>
notes: <重點摘要，可省略>
checked: <true/false，可省略>
link: <對話連結，可省略>
date: <時間字串，可省略>
path: <自訂檔案路徑，可省略>

補充：

- 會自動建立對應的 `## {lane}` heading（若不存在）
- 會用 kanban 卡片格式追加一行記錄：`- [ ] **title**<br><br>...`

---

## psu

用途：  
把已經確定的結論寫進專案狀態，會約束未來設計與實作。

可更新檔案：

- `state.md`
- `decisions.md`
- `backlog.md`

使用方式：
psu
file: decisions.md
append: <確定的結論>
rationale: <為什麼這樣做>
confidence: 0.85

補充：若要更新 `state.md` 的某個區塊（例如 Next State），可用：
psu
file: state.md
section_title: Next State (Tentative)
replace_content: |
...

什麼時候用：

- 我已經接受這個結論
- 之後不想再重複討論

---

## prpn

用途：  
檢查一段研究想法是否已成熟到「可以寫成論文段落」。

是否寫檔：  
不會（proposal only）

使用方式：
prpn
title: ...
motivation: ...
what_was_done: ...
why_this_approach: ...
alternatives_considered: ...
outcome: ...

---

## prpnc

用途：  
把研究段落正式寫進 `20_Research_Phase/`。

使用方式：
prpnc
title: ...
motivation: ...
what_was_done: ...
why_this_approach: ...
alternatives_considered: ...
outcome: ...

---

## lws

用途：  
讀取目前整個 workspace 的狀態（state / decisions / backlog / constraints）。

使用方式：
lws

使用時機：

- 每個討論 session 的一開始

---

## gns

用途：  
讀取 `state.md` 的 Next State (Tentative) 區塊。

使用方式：
gns

---

## as

用途：  
搜尋相關學術論文。

使用方式：
as
query: <關鍵字>
max_results: 5

---

## af

用途：  
抓取指定學術論文的內容。

使用方式：
af
url: <doi 或 url>

---

## cr

用途：  
讀取專案內的程式碼檔案。

使用方式：
cr
path: src/xxx.py

---

## cep

用途：  
提出程式碼修改建議（只顯示 diff，不寫檔）。

使用方式：
cep
path: src/xxx.py
new_content: |
...

---

## cec

用途：  
實際修改並寫入程式碼。

使用方式：
cec
path: src/xxx.py
new_content: |
...
approval: APPROVE_CODE_EDIT

---

## rt

用途：  
執行實驗或任務。

使用方式：
rt
task: ...
args: [...]
timeout: 900

---

## sr

用途：  
列出目前的實驗結果或輸出。

使用方式：
sr
path: results

---

## gcs

用途：  
產生給 Codex Cloud 的「研究狀態 sanity check」prompt。

使用方式：
gcs
research_background: <研究背景>
what_we_think: <目前想法>
assumptions: <假設>
extra_context: <補充內容>

---

## gcb

用途：  
產生給 Codex Cloud 的「backlog 實驗執行」prompt。

使用方式：
gcb
backlog_item: <要執行的 backlog item>
overall_goal: <研究總目標>
purpose: <這個 backlog 的目的>
repo: <repo URL 或 snapshot>
papers: <參考論文或方法>
metrics: <評估指標>
extra_constraints: <其他限制>
