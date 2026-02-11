# THThesis 專案導航

按內容性質分類，讓 Code / Cowork / Codex 都能快速找到需要的東西。

---

## 研究知識庫 `research/`

| 連結 | 說明 |
|------|------|
| [state.md](research/state/state.md) | 目前做到哪、下一步 |
| [decisions.md](research/state/decisions.md) | 已定案決策 |
| [ai-handoff.md](research/state/ai-handoff.md) | 跨工具接力狀態 |
| [backlog.md](research/state/backlog.md) | 想做但還沒做 |
| [kanban.md](research/state/kanban.md) | 各 AI 工具進行中任務 |
| [research_story_for_me.md](research/state/research_story_for_me.md) | 研究故事（非正式敘述） |
| [daily-notes.md](research/notes/daily-notes.md) | 整體脈絡與即時想法 |

### 研究階段 `research/phases/`

| 連結 | 說明 |
|------|------|
| [overview/](research/phases/overview/) | 進度總覽 |
| [phase0-1/](research/phases/phase0-1/) | 資料收集 + Heuristic baseline |
| [phase2/](research/phases/phase2/) | Pseudo label 篩選 |
| [phase3/](research/phases/phase3/) | 學習式精修 |
| [related-work/](research/phases/related-work/) | 相關工作比較 |
| [problem/](research/phases/problem/) | 研究問題定義 |

### 其他研究資料

| 連結 | 說明 |
|------|------|
| [writing/](research/writing/) | 論文章節草稿 |
| [reports/](research/reports/) | Phase review、風險分析、規劃 |
| [specs/](research/specs/) | 實驗規格（brainstorm → 執行的橋樑） |
| [notes/gpt/](research/notes/gpt/) | 與 GPT 對話、創新性分析 |
| [notes/personal/](research/notes/personal/) | 個人工作流程筆記 |

---

## 程式碼 `code/`

| 位置 | 內容 |
|------|------|
| `code/src/` | 核心 pipeline 模組 |
| `code/scripts/` | 可執行腳本，見 [scripts/README.md](code/scripts/README.md) |
| `code/configs/` | 實驗 + MCP 設定檔 |

---

## 資料 & 結果

| 位置 | 內容 |
|------|------|
| `data/` | 原始資料（Phyphox、Route A、公開資料集） |
| `results/phase1/` `phase2/` `phase3/` | 實驗輸出 |
| `results/dataset_cache/` | 處理後資料快取 |
| `papers/` | 文獻 PDF |

---

## 工具 & 基礎設施

| 位置 | 內容 |
|------|------|
| `thesis_mcp_server.py` | MCP 主程式 |
| `start-thesis-mcp.sh` | 啟動 MCP |
| `shorthand.md` | MCP 縮寫對照表 |
| `tools/` | Telegram bridge 等輔助工具 |
| `requirements.txt` | Python 依賴 |

---

## 歸檔 `archive/`

舊東西保留但不礙事，平常不必看。

---

## 常用指令

- 啟動 MCP：`./start-thesis-mcp.sh`
- Research Supervisor：`python3 code/scripts/thesis_research_supervisor.py --hours 6`
- Workflow Optimizer：`python3 code/scripts/workflow_optimizer.py --daemon`
- shorthand：見 [README.md](README.md)

---

## 目錄樹

```
THThesis/
├── research/             # 研究知識庫（.md 為主）
│   ├── state/            # 專案狀態、決策、handoff
│   ├── phases/           # 各階段研究紀錄
│   ├── writing/          # 論文草稿
│   ├── notes/            # 日記、GPT 對話、個人筆記
│   ├── reports/          # 綜整報告、風險分析
│   └── specs/            # 實驗規格
├── code/                 # 程式碼
│   ├── src/              # 核心模組
│   ├── scripts/          # 執行腳本
│   └── configs/          # 設定檔
├── data/                 # 原始資料
├── results/              # 實驗輸出
├── papers/               # 文獻 PDF
├── tools/                # 輔助工具
├── archive/              # 歸檔
└── (MCP 相關根目錄檔案)
```
