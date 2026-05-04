# Agent 使用方式（Cursor / Codex）

本文件描述在此 repo 中如何與各類 Agent 協作，供人與優化器參考。  
**Workflow Optimizer** 會持續監督並建議改進此文件與實際使用方式的一致性。

---

## 角色分工

| 角色                    | 用途                                    | 典型觸發                                                           |
| ----------------------- | --------------------------------------- | ------------------------------------------------------------------ |
| **Cursor (本機)**       | 寫碼、改檔、跑腳本、讀寫 repo           | 開 Cursor 直接下指令、用 Rules/Skills                              |
| **Codex Cloud**         | 非阻塞任務、外部審閱、長時間實驗        | 透過 Kanban 標 `#codexcloud`                                       |
| **Research Supervisor** | N 小時自動迭代：critic → action tasks   | `python3 scripts/thesis_research_supervisor.py --hours 6`          |
| **Workflow Optimizer**  | 持續優化所有 workflow 與本文件          | `python3 scripts/workflow_optimizer.py --daemon`，建立 stop 檔即停 |

---

## 何時用 Cursor Agent

- 改 `src/`、`scripts/`、config、`.vscode/`、`.cursor/`
- 跑 pipeline：`run_pipeline.py`、單次腳本
- 查 results、讀 state/backlog（唯讀）
- Ground-truth 筆記（`state.md` / `decisions.md` / `backlog.md`）請維持人工審閱後再更新

---

## 何時用 Workflow Optimizer

- 希望**持續**有人（程式）監督並產出優化建議時：`--daemon`
- 單次檢查：`--once`
- 驗證設定與 stop 檔：`--smoke`
- **停止優化**：建立 `configs/workflow_optimizer_stop`，刪除即恢復可跑。

---

## 優化器會監督的項目

- workflow.md、本文件 (agent_usage.md)、Cursor 規則、.vscode tasks
- Research Supervisor、run_pipeline、copilot-instructions

詳見 `configs/workflow_registry.json`。建議產出在 `results/workflow_optimizer/proposals/`。
