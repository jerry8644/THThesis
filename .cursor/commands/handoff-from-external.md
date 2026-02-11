# Handoff from External AI（從 Codex / Claude 回到 Cursor）

目標：使用者剛從 Codex / Claude 回到 Cursor，需要你接手並照既有規則繼續維護 handoff。  
所有步驟與規則都寫在 repo 裡的說明檔，你只要讀它並照做即可。

## 你要做的事

1. 讀取並依照這份說明行動：
   - `research/state/ai-handoff-from-external-instructions.md`
   - `research/state/cross-agent-session-contract.md`

2. 該檔案會要求你：
   - 先讀 `ai-handoff.md`（必要時 state.md / daily-notes.md）
   - 做接手總結 + 下一步清單
   - 之後照 `ai-handoff.mdc` 規則維護 `ai-handoff.md` 與 `daily-notes.md`

> 使用方式：當使用者說「我剛從 Codex/Claude 回來」或執行 `handoff-from-external` 時，請先讀 `research/state/ai-handoff-from-external-instructions.md`，再完全依照該檔內容行動。

補充：如果使用者要一段可貼給 Cursor 的回程 prompt，請執行：

- `bash scripts/handoff_cursor_prompt.sh`
