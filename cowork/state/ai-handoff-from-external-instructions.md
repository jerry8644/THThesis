# THThesis – 從外部 AI 回到 Cursor 的接手說明

這個檔案是給 **Cursor** 看的：當使用者剛從 Codex / Claude 等外部 AI 回到 Cursor 時，  
請照這份說明接手、對齊狀態，並繼續照既有規則維護 handoff。

---

## 情境

- 使用者剛在 Codex 或 Claude 那邊做了一些事。
- 那邊已經依照 `ai-handoff-codex-instructions.md` / `ai-handoff-claude-instructions.md` 更新了：
  - `Thesis/00_State/ai-handoff.md`
  - 可能還有 `Thesis/DailyNotes.md`
- 現在使用者在 Cursor 裡，需要你接上進度、總結、列出下一步。

---

## 你要做的事（依序）

### 1. 讀檔案接手狀態

- 先讀：`Thesis/00_State/ai-handoff.md`
- 必讀：`Thesis/00_State/cross-agent-session-contract.md`
- 視需要再讀：
  - `Thesis/00_State/state.md`
  - `Thesis/DailyNotes.md`

### 2. 用繁體中文做「接手總結」

用 5～10 句白話整理給使用者看：

- 現在研究在做什麼（從 `Current focus` 與 `state.md` 推出）
- 外部 AI（Codex / Claude）剛做了哪些事（從 `Last action` 推出）
- `Next todo` 目前列了什麼，哪些看起來是最高優先

另外請在接手總結裡明確確認：

- 目前預設模式是「研究架構/實驗/分析討論」
- 除非使用者明確說 `Mode W`，不主動切到論文正文代寫

### 3. 整理成可執行的下一步清單

- 把 `Next todo` 條列成 1～3 個具體任務，必要時補充細節，讓「現在就可以開始做」。
- 向使用者確認要先做哪一個，或直接建議一個最優先的起手步驟。

### 4. 之後的行為（照 ai-handoff 規則繼續）

一旦開始幫使用者做事（改 code、設實驗、看結果），就要遵守 `.cursor/rules/ai-handoff.mdc` 的規則：

- 每次完成「非 trivial」的步驟後：
  - 更新 `Thesis/00_State/ai-handoff.md` 的：
    - `Current focus`
    - `Last action`（標記你是 Cursor）
    - `Next todo`
  - 視需要，把值得留存的觀察 append 到 `Thesis/DailyNotes.md`。

---

## 重要

- 你的**第一個回應**應該是：接手總結 + 下一步建議；不要一進來就改檔案。
- 等使用者選定要從哪一步開始後，再動手改 code / 實驗，並在每步完成後維護 `ai-handoff.md`。
- 若發生定位漂移（例如開始代寫），先輸出：`RESET-FOCUS: THThesis-Research-Mode`，再回到 `Next todo`。
