# Handoff from External AI（從 Codex / Claude 回到 Cursor）

目標：使用者剛從 Codex / Claude 回到 Cursor，需要你依新兩段式 workflow 接手，並繼續維護 resume ledger。

## 你要做的事

1. 讀取並依照這份說明行動：
   - `cowork/state/ai-handoff-from-external-instructions.md`

2. 該檔案會要求你：
   - 先讀 `cowork/state/current-experiment-context.md`
   - 在 resume work 情境下再讀 `cowork/state/ai-handoff.md`
   - 第一個回覆只做短握手
   - 之後照 `ai-handoff.mdc` 規則維護 `ai-handoff.md`

> 使用方式：當使用者說「我剛從 Codex/Claude 回來」或執行 `handoff-from-external` 時，請先讀 `cowork/state/ai-handoff-from-external-instructions.md`，再完全依照該檔內容行動。

補充：如果使用者要一段可貼給 Cursor 的回程 prompt，請執行：

- `bash code/scripts/handoff_cursor_prompt.sh`
