# Agent 使用方式（Cursor / Codex / MCP）

本文件描述在此 repo 中如何與各類 Agent 協作，供人與優化器參考。  
**Workflow Optimizer** 會持續監督並建議改進此文件與實際使用方式的一致性。

---

## 角色分工

| 角色                    | 用途                                    | 典型觸發                                                           |
| ----------------------- | --------------------------------------- | ------------------------------------------------------------------ |
| **Cursor (本機)**       | 寫碼、改檔、跑腳本、讀寫 repo           | 開 Cursor 直接下指令、用 Rules/Skills                              |
| **Codex Cloud**         | 非阻塞任務、外部審閱、長時間實驗        | 透過 MCP inbox 或 Kanban 標 `#codexcloud`                          |
| **MCP**                 | 唯一寫入 state/decisions/backlog 的管道 | 由 ChatGPT/Cursor 產出 MCP 指令，人類批准後執行                    |
| **Research Supervisor** | N 小時自動迭代：critic → action tasks   | `python3 scripts/thesis_research_supervisor.py --hours 6`          |
| **Workflow Optimizer**  | 持續優化所有 workflow 與本文件          | `python3 scripts/workflow_optimizer.py --daemon`，建立 stop 檔即停 |

---

## 何時用 Cursor Agent

- 改 `src/`、`scripts/`、config、`.vscode/`、`.cursor/`
- 跑 pipeline：`run_pipeline.py`、單次腳本
- 查 results、讀 state/backlog（唯讀）
- **不要**用 Cursor 直接改 `state.md` / `decisions.md` / `backlog.md` → 一律經 MCP

---

## 何時用 MCP

- 更新研究事實：`psu` → state.md / backlog.md
- 記錄動作：`aml`、`adn`
- 研究階段正式化：`prpnc`
- 任務執行：`rt`、inbox jobs（local 或 cloud）

見 [workflow.md](workflow.md) 與 [README.md](../../README.md) shorthand。

---

## 何時用 Workflow Optimizer

- 希望**持續**有人（程式）監督並產出優化建議時：`--daemon`
- 單次檢查：`--once`
- 驗證設定與 stop 檔：`--smoke`
- **停止優化**：建立 `configs/workflow_optimizer_stop`，刪除即恢復可跑。

---

## 優化器會監督的項目

- workflow.md、本文件 (agent_usage.md)、Cursor 規則、.vscode tasks
- Research Supervisor、MCP jobs/inbox、run_pipeline、copilot-instructions

詳見 `configs/workflow_registry.json`。建議產出在 `results/workflow_optimizer/proposals/`。
