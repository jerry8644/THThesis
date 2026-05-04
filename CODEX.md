# THThesis — Codex 使用指南

這個 repo 的根目錄是 `/Users/jerry/Desktop/THThesis`。

## Default behavior

- 只要進入 THThesis，先讀 `README.md`
- 搜尋、閱讀、篩選、比較論文時，以 Google Scholar 為入口，但只查看 ACM / IEEE 論文；使用 `$ththesis-paper-search` 先做 metadata 初篩，只有需要看特定文章全文時才透過 Computer Use 操作本機 Chrome / VPN / IEEE Xplore / ACM Digital Library
- Quick ask:
  先讀 `cowork/state/current-experiment-context.md`
- Resume work:
  若使用者明確提到「接續上次」「上次做到哪」「continue from last time」，再補讀 `cowork/state/ai-handoff.md`
- 預設不要主動讀：
  `cowork/notes/`、`papers/`、`archive/`

## Working boundaries

- 預設模式是研究架構、實驗設計、結果分析，不是論文正文代寫
- 只有入口檔點名時，才再讀 `cowork/specs/`、`code/`、或對應 phase 檔案
- 做完非 trivial 步驟後，更新 `cowork/state/ai-handoff.md`

## Data map

- `code/`：程式碼（src, scripts, configs）
- `cowork/state/`：專案狀態與共享 ledger
- `cowork/specs/`：實驗規格
- `data/`：原始資料
- `results/`：實驗輸出
