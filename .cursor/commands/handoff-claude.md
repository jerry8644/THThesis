# Handoff to Claude（產生貼給 Claude 的簡短指令）

目標：當使用者要從 Cursor 切換到 Claude Code / Claude Desktop 時，  
輸出一段「可直接貼上」的動態 handoff prompt，內容包含：
- 當前 `ai-handoff.md` 狀態快照
- 研究模式定位鎖（避免漂移到代寫）
- 第一回合握手格式

## 你要做的事

1. 確認以下檔案存在：
   - `CLAUDE.md`
   - `cowork/state/ai-handoff-claude-instructions.md`
   - `cowork/state/cross-agent-session-contract.md`
   - `code/scripts/handoff_claude_prompt.sh`

2. 直接執行：

   - `bash code/scripts/handoff_claude_prompt.sh`

3. 把腳本輸出的完整內容原樣回傳給使用者，讓他直接貼到 Claude。

> 使用方式：當使用者手動呼叫你「handoff-claude」指令時，請優先回傳腳本輸出內容，不要自行重寫提示詞。
