# THThesis 專案導航

單一入口，給人看的與收好的分開整理。

---

## 一、給人看的（你要主動看的）

| 連結                                                                                     | 說明                               |
| ---------------------------------------------------------------------------------------- | ---------------------------------- |
| [state.md](Thesis/00_State/state.md)                                                     | 目前做到哪、下一步                 |
| [decisions.md](Thesis/00_State/decisions.md)                                             | 已定案決策                         |
| [backlog.md](Thesis/00_State/backlog.md)                                                 | 想做但還沒做                       |
| [workflow.md](Thesis/00_State/workflow.md)                                               | MCP 工作流程                       |
| [agent_usage.md](Thesis/00_State/agent_usage.md)                                         | Agent 使用方式（Cursor/Codex/MCP） |
| [workflow_optimizer.md](Thesis/00_State/workflow_optimizer.md)                           | Workflow Optimizer 使用說明        |
| [DailyNotes.md](Thesis/DailyNotes.md)                                                    | 整體脈絡與即時想法                 |
| [Thesis Kanban](results/Thesis%20Kanban.md)                                              | 各 AI 工具進行中任務               |
| [00\_我現在做到哪裡](Thesis/20_Research_Phase/00_Overview/00_我現在做到哪裡.md)          | 進度總覽                           |
| [Phase1](Thesis/20_Research_Phase/20_Phase0-1/Phase1-Heuristic-Baseline.md)              | Heuristic baseline                 |
| [Phase2](Thesis/20_Research_Phase/30_Phase2/Phase2-Pseudo-Label-Filtering.md)            | Pseudo label 篩選                  |
| [Phase3](Thesis/20_Research_Phase/40_Phase3/Phase3-Learning-Based-Refinement.md)         | 學習式精修                         |
| [Related Work](Thesis/20_Research_Phase/50_RelatedWork/RelatedWork-Comparison-Matrix.md) | 相關工作比較                       |
| [10_Writing](Thesis/10_Writing/)                                                         | 章節草稿                           |
| [reports/](results/reports/)                                                             | Phase review、風險分析、規劃       |
| [GPT/](Thesis/GPT/)                                                                      | 與 GPT 對話、創新性分析            |
| [Personal Notes](Thesis/Personal%20Notes/)                                               | 個人工作流程筆記                   |

---

## 二、收好的（程式、資料、log，平常不必看）

| 位置                                            | 內容                                                  |
| ----------------------------------------------- | ----------------------------------------------------- |
| `configs/`                                      | 設定檔                                                |
| `data/`                                         | 原始與處理後資料                                      |
| `scripts/`                                      | 可執行程式，見 [scripts/README.md](scripts/README.md) |
| `src/`                                          | 核心程式碼                                            |
| `tools/`                                        | Telegram bridge 等                                    |
| `results/phase1/` `phase2/` `phase3/`           | 實驗輸出（大量檔案）                                  |
| `results/jobs/` `inbox/` `logs/` `cloud/`       | MCP job、log                                          |
| `results/supervisor/`                           | Research Supervisor 每輪 report、critic、state        |
| `results/workflow_optimizer/`                   | Workflow Optimizer 狀態與優化建議 proposals           |
| `results/dataset_cache/` `tmp/` `related_work/` | cache、暫存、論文 intake 產出                         |
| `Thesis/90_Archive/`                            | 已淘汰（如陀螺儀＆加速度計交叉運算）                  |
| `Thesis/20_Research_Phase/90_Archive/`          | 研究階段備份                                          |
| `Thesis/90_MCPLogs/`                            | MCP 執行紀錄                                          |

---

## 三、歸類規則（新增內容時）

- **給人看的** → 放在一、的對應位置，並在此檔加上連結
- **收好的** → 放在二、的對應位置，不必在此檔列出

---

## 四、根目錄檔案

| 檔案                   | 用途                                                         |
| ---------------------- | ------------------------------------------------------------ |
| `README.md`            | MCP 指令與 shorthand                                         |
| `shorthand.md`         | 縮寫對照表                                                   |
| `start-thesis-mcp.sh`  | 啟動 MCP：`./start-thesis-mcp.sh` / `selftest` / `cloudtest` |
| `thesis_mcp_server.py` | MCP 主程式                                                   |
| `requirements.txt`     | Python 依賴                                                  |

---

## 五、目錄樹

```
THThesis/
├── configs/          # 設定檔
├── data/             # 原始資料（Phyphox、Route A）
│   ├── raw/
│   └── routeA/
├── results/          # 實驗與 MCP 產出
│   ├── reports/      # 給人看的
│   ├── Thesis Kanban.md
│   ├── phase1/ phase2/ phase3/ jobs/ inbox/ logs/ tmp/ ...
├── scripts/          # 可執行腳本，見 scripts/README.md
├── src/              # 核心 pipeline 模組
├── Thesis/           # 論文撰寫、研究階段
│   ├── 00_State/ 10_Writing/ 20_Research_Phase/ 30_Research_Papers/
│   ├── GPT/ Personal Notes/
│   ├── 90_Archive/ 90_MCPLogs/
│   └── DailyNotes.md Index.md
└── tools/            # Telegram bridge
```

---

## 六、常用指令

- 啟動 MCP：`./start-thesis-mcp.sh`
- Research Supervisor（N 小時自動迭代）：`python3 scripts/thesis_research_supervisor.py --hours 6`；煙測：`--smoke`
- Workflow Optimizer（持續優化所有 workflow 直到叫停）：`python3 scripts/workflow_optimizer.py --daemon`；單次：`--once`；煙測：`--smoke`。停止：建立 `configs/workflow_optimizer_stop`
- shorthand：見 [README.md](README.md#adn)
- 論文下載／整理：見 [scripts/README.md](scripts/README.md) Related Work 區塊
- 結果：`sr` 或瀏覽 `results/`
