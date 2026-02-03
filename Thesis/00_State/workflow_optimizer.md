# Workflow Optimizer 使用說明

本機制**持續監督並優化**此 repo 內所有 workflow（含 MCP、Research Supervisor、Cursor/Codex agent 使用方式、.vscode tasks、copilot-instructions 等），直到你**叫他停**為止。

---

## 快速指令

| 指令                                             | 說明                                                         |
| ------------------------------------------------ | ------------------------------------------------------------ |
| `python3 scripts/workflow_optimizer.py --daemon` | 依 profile 間隔持續跑，每次迴圈前檢查 stop 檔                |
| `python3 scripts/workflow_optimizer.py --once`   | 執行一輪並寫入建議到 `results/workflow_optimizer/proposals/` |
| `python3 scripts/workflow_optimizer.py --smoke`  | 煙測：驗證 stop 檔與 registry，不寫入                        |

**停止優化**：建立空檔 `configs/workflow_optimizer_stop`。刪除該檔即可再次啟動 daemon。

---

## 監督範圍

由 `configs/workflow_registry.json` 定義，目前包含：

- MCP 研究流程（workflow.md）
- Agent 使用方式（agent_usage.md）
- Cursor 規則與技能
- .vscode/tasks.json
- Research Supervisor（supervisor_profile.json）
- MCP jobs / inbox / monitor
- run_pipeline、copilot-instructions

---

## 設定

- **Profile**：`configs/workflow_optimizer_profile.json`
  - `stop_file`：建立此檔即停止 daemon
  - `interval_sec`：daemon 每輪間隔（秒）
  - `proposals_dir`：建議輸出目錄
- **Registry**：`configs/workflow_registry.json` — 可增減要監督的 workflow。

---

## 建議產出

每輪會根據 signals（如 monitor.jsonl 錯誤率、缺失文件）產生至多 N 條建議，寫入  
`results/workflow_optimizer/proposals/proposal_YYYYMMDD_HHMMSS.md`。  
狀態寫入 `results/workflow_optimizer/optimizer_state.json`。

---

## 與 Agent 的關係

- **誰來跑 Optimizer**：你可手動跑 `--once`，或長期跑 `--daemon`（本機或背景）。
- **誰來實作建議**：建議為人類或 Cursor Agent 閱讀後手動/半自動實作；Optimizer 只產出建議，不自動改檔。
- **Agent 使用方式**：見 [agent_usage.md](agent_usage.md)，Optimizer 會一併監督該文件與實際用法是否一致。
