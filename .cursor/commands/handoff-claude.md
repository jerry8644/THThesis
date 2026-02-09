# Handoff to Claude（產生貼給 Claude 的簡短指令）

目標：當使用者要從 Cursor 切換到 Claude Code / Claude Desktop 時，  
自動產生一段「很短的指令」，只叫 Claude 去讀專門的說明檔，  
所有細節規則都寫在 repo 裡的 `.md` 檔中維護。

## 你要做的事

1. 確認這個說明檔存在：
   - `Thesis/00_State/ai-handoff-claude-instructions.md`

2. 產生一段可以「直接貼給 Claude 使用」的中文指令，內容大致是：

   - 說明這是 THThesis 專案。
   - 請 Claude 先完整閱讀 `Thesis/00_State/ai-handoff-claude-instructions.md`。
   - 要求它之後在這個 repo 內工作時，完全遵守那個檔案裡的所有規則行動。

3. 指令要足夠短，整段大約 2～4 句話，讓使用者貼起來不痛苦。

> 使用方式：當使用者手動呼叫你「handoff-claude」指令時，請輸出上述那段**簡短**指令，讓他可以直接貼進 Claude。不要在這裡重複說明所有規則，細節全部交給 `ai-handoff-claude-instructions.md`。


