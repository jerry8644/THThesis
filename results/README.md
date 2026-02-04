# Results 目錄說明

> 專案導航見根目錄 [INDEX.md](../INDEX.md)。此檔僅列 results 結構。

## 主要子目錄

| 目錄             | 用途                                                    |
| ---------------- | ------------------------------------------------------- |
| `phase1/`        | Phase 1 輸出（heuristic、peak、event 等）               |
| `phase2/`        | Phase 2 輸出（pseudo label、stability、event proxy 等） |
| `phase3/`        | Phase 3 輸出（learning、placement、crossplacement 等）  |
| `related_work/`  | 論文 intake、deep snippets、下載狀態                    |
| `dataset_cache/` | 單一 recording 的處理 cache                             |
| `jobs/`          | MCP job 產出                                            |
| `inbox/`         | MCP inbox（processed / error）                          |
| `logs/`          | 執行 log                                                |
| `cloud/`         | Cloud task 相關 patch、log                              |
| `tmp/`           | 暫存（`_tmp_*`、`_smoke_*`、night run 等）              |

## 根目錄檔案

- `last_run.json` / `last_phase2d_bpzc_refine_run.txt`：最近執行紀錄
- `monitor.jsonl`：monitor 輸出
- `reports/`：phase review、risk analysis 等報告

## 清理建議

- `tmp/` 內以 `_tmp_`、`_smoke_` 開頭的目錄可依需要手動刪除
- `results_reorg_map_*.json` 為重組產生的對照表，可視情況清理
