# Handoff to Claude（產生貼給 Claude 的 resume-work 指令）

目標：當使用者要從 Cursor 切換到 Claude Code / Claude Desktop 時，
輸出一段可直接貼上的 resume-work prompt，讓 Claude 依新兩段式 workflow 接手。

## 你要做的事

1. 確認以下檔案存在：
   - `CLAUDE.md`
   - `cowork/state/ai-handoff-claude-instructions.md`
   - `code/scripts/handoff_claude_prompt.sh`

2. 直接執行：

   - `bash code/scripts/handoff_claude_prompt.sh`

3. 把腳本輸出的完整內容原樣回傳給使用者，讓他直接貼到 Claude。

## 這段 prompt 預期會要求 Claude

- 先讀 `cowork/state/current-experiment-context.md`
- 在 resume work 情境下再讀 `cowork/state/ai-handoff.md`
- 第一個回覆只做短握手：
  - 明確說已讀必讀檔案
  - 用 1 句話重述目前 phase / 問題
  - 列最多 2 個下一步
  - 回問先做哪個

> 使用方式：當使用者手動呼叫你「handoff-claude」指令時，請優先回傳腳本輸出內容，不要自行重寫提示詞。
