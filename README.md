# THThesis

> 專案導航見 [INDEX.md](INDEX.md)。

## 工具分工

| 工具 | 用途 |
|------|------|
| **Code** | brainstorm（討論實驗設計、判斷結果）＋ 動手做（跑實驗、改 code、讀數據） |
| **Cowork** | 大型交付（文獻查找、多檔綜整 → 產出報告/對照表/下一步清單） |
| **Codex** | brainstorm 時的第二大腦（並行或接力思考） |

## 目錄結構

```
THThesis/
├── research/             # 研究知識庫（.md 為主）
│   ├── state/            # 專案狀態、決策、handoff
│   ├── phases/           # 各階段研究紀錄
│   ├── writing/          # 論文草稿
│   ├── notes/            # 日記、GPT 對話、個人筆記
│   ├── reports/          # 綜整報告、風險分析
│   └── specs/            # 實驗規格（brainstorm → 執行的橋樑）
├── code/                 # 程式碼
│   ├── src/              # 核心 pipeline 模組
│   ├── scripts/          # 執行腳本
│   └── configs/          # 設定檔
├── data/                 # 原始資料
├── results/              # 實驗輸出
├── papers/               # 文獻 PDF
├── tools/                # 輔助工具
└── archive/              # 歸檔
```

---

## MCP Shorthand

[adn](##adn) → 記錄想法 `research/notes/daily-notes.md`
[aml](##aml) → 紀錄 session 做了什麼 `archive/mcp-logs/`
[atk](##atk) → AI 工具對話記錄 `research/state/kanban.md`
[psu](##psu) → 確定結論寫進狀態 `research/state/`
[prpn](##prpn) → 檢查想法是否成熟（不寫入）
[prpnc](##prpnc) → 研究段落寫入 `research/phases/`
[lws](##lws) → 讀取專案狀態
[gns](##gns) → 讀取 Next State
[as](##as) → 搜尋學術論文
[af](##af) → 抓取學術論文內容
[cr](##cr) → 讀取程式碼
[cep](##cep) → 提出 code 修改建議
[cec](##cec) → 修改並寫入 code
[rt](##rt) → 執行實驗
[sr](##sr) → 列出實驗結果
[gcs](##gcs) → Codex Cloud 狀態檢查 prompt
[gcb](##gcb) → Codex Cloud backlog 執行 prompt

---

## Telegram Bridge (Codex ↔ Telegram)

用途：把 Telegram 當成「遠端版 Codex 對話介面」。

快速開始：
1. 用 @BotFather 建立 bot，拿到 token
2. `./tools/codex_telegram_bridge/once.sh`
3. 在 Telegram 對 bot 發 `/bind`

---

## adn

用途：記錄當下還在思考、可能是錯的、尚未形成結論的想法。
寫入位置：`research/notes/daily-notes.md`

使用方式：
adn
content: <你的原始想法>

---

## aml

用途：記錄這個 session 實際做了哪些事（客觀事實）。
寫入位置：`archive/mcp-logs/`

使用方式：
aml
content: <這個 session 做了什麼>

---

## atk

用途：把不同 AI 工具的對話記錄寫進 Kanban 的對應 lane。
寫入位置：`research/state/kanban.md`

使用方式：
atk
lane: <欄位名稱>
title: <卡片標題>
notes: <重點摘要，可省略>

---

## psu

用途：把已確定結論寫進專案狀態。
可更新檔案：`research/state/state.md`、`research/state/decisions.md`、`research/state/backlog.md`

使用方式：
psu
file: decisions.md
append: <確定的結論>
rationale: <為什麼>
confidence: 0.85

---

## prpn

用途：檢查研究想法是否成熟到可以寫成論文段落（不寫檔）。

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

用途：把研究段落正式寫進 `research/phases/`。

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

用途：讀取目前整個 workspace 的狀態。

使用方式：
lws

---

## gns

用途：讀取 `state.md` 的 Next State (Tentative) 區塊。

使用方式：
gns

---

## as

用途：搜尋相關學術論文。

使用方式：
as
query: <關鍵字>
max_results: 5

---

## af

用途：抓取指定學術論文的內容。

使用方式：
af
url: <doi 或 url>

---

## cr

用途：讀取專案內的程式碼檔案。

使用方式：
cr
path: code/src/xxx.py

---

## cep

用途：提出程式碼修改建議（只顯示 diff，不寫檔）。

使用方式：
cep
path: code/src/xxx.py
new_content: |
...

---

## cec

用途：實際修改並寫入程式碼。

使用方式：
cec
path: code/src/xxx.py
new_content: |
...
approval: APPROVE_CODE_EDIT

---

## rt

用途：執行實驗或任務。

使用方式：
rt
task: ...
args: [...]
timeout: 900

---

## sr

用途：列出目前的實驗結果或輸出。

使用方式：
sr
path: results

---

## gcs

用途：產生給 Codex Cloud 的「研究狀態 sanity check」prompt。

使用方式：
gcs
research_background: <研究背景>
what_we_think: <目前想法>
assumptions: <假設>

---

## gcb

用途：產生給 Codex Cloud 的「backlog 實驗執行」prompt。

使用方式：
gcb
backlog_item: <要執行的 backlog item>
overall_goal: <研究總目標>
purpose: <這個 backlog 的目的>
