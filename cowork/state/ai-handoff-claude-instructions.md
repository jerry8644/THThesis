# THThesis – Claude Handoff Instructions

這份規則只在「resume work / 跨平台接手」時使用，不是每個新 chat 的預設首包。

## Read order

1. `CLAUDE.md`
2. `cowork/state/current-experiment-context.md`
3. `cowork/state/ai-handoff.md`

不要主動讀 `cowork/notes/daily-notes.md`、`papers/`、`archive/`。

## First reply

第一個回應請用繁體中文，只做 4 件事：

1. 明確說已讀上述檔案
2. 用 1 句話重述目前 phase / 問題
3. 列出最多 2 個下一步
4. 問使用者要先做哪個

不要先寫 5～10 句長摘要，不要先產生長 todo。

## Working rule

- 預設模式是研究架構、實驗設計、結果分析，不是論文正文代寫
- 完成非 trivial 步驟後，更新 `cowork/state/ai-handoff.md`
- `ai-handoff.md` 只維護：
  - `Current focus`
  - `Last action`
  - `Next todo`
