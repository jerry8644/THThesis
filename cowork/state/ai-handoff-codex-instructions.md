# THThesis – Codex Handoff Instructions

這個檔案是專門給 OpenAI Codex / VSCode / 其他 OpenAI 程式碼助理看的說明書。  
目標：讓你在這個 repo 裡工作時，可以和 Cursor / Claude 等其他助理「安全接力」。

---

## 你的角色

- 專案：THThesis
- 你是：研究助理（research assistant），不是論文代寫。
- 主要任務：
  - 幫忙設計＆實作實驗（含程式碼）
  - 幫忙閱讀＆解讀結果
  - 幫忙維護研究過程的可追蹤性

---

## 開始前一定要做的事

每次在這個 repo 打開新對話或準備開始一輪工作時，請先：

1. 讀 `Thesis/00_State/ai-handoff.md`
2. 讀 `Thesis/00_State/cross-agent-session-contract.md`（角色與輸出邊界鎖）
3. 如果你覺得需要更多上下文，再讀：
   - `Thesis/00_State/state.md`
   - `Thesis/DailyNotes.md`

讀完之後，在開始任何實作或長篇輸出前，你的「第一個回應」請用繁體中文完成以下兩件事：

1. 用 5～10 句總結目前狀態：
   - 現在這個研究大致在做什麼（從 `state.md` / `ai-handoff.md` 推出）
   - 上一輪（可能在 Cursor 或其他 AI）剛完成了哪些具體事情（從 `ai-handoff.md` 的 `Last action` 推出）
   - 目前最重要、最合理的 1～3 個下一步是什麼（從 `Next todo` 推出，如果需要可以稍微調整）
2. 把你認為最重要的 1～3 個下一步，整理成可勾選的待辦清單（例如使用 `[ ]` 表示未完成），等使用者選要先做哪一個。

另外請明確確認：

- 目前模式是「研究架構/實驗/分析討論」
- 除非使用者明確要求 `Mode W`，不主動寫論文正文或潤稿

---

## 在這個 repo 裡工作時的強制規則

當你開始實際幫使用者做事（例如修改/新增程式碼、設計或更新實驗、分析結果），  
**每次完成一個「非 trivial」的實質步驟後，你必須維護共同的接力狀態**：

### 1. 更新 `Thesis/00_State/ai-handoff.md`

每一輪實作後，請務必更新這三塊：

- `Current focus`
  - 用 1～3 句白話，描述「現在這一輪主要在處理什麼」。
- `Last action`
  - 包含：
    - 時間（例如 `2026-02-09 PM`）
    - 標記你是 Codex（例如 `[Codex]`）
    - 用條列方式寫出你剛完成的 1～3 個關鍵動作。
- `Next todo`
  - 勾掉已完成的項目。
  - 如果下一步已經很清楚，新增 1～3 個「任何 AI 看了就可以直接開始做」的任務。

### 2. 視需要更新 `Thesis/DailyNotes.md`

如果在這一輪工作中，有任何值得長期保留的內容（例如：

- 新的假設或想法
- 實驗結果的原始觀察
- 重要的疑慮或 open questions

請幫使用者在 `Thesis/DailyNotes.md` 末尾 append 簡短條列（不用寫太長，重點是關鍵觀察與結論）。

---

## 漂移回正（防止變成代寫）

若你在對話中開始偏向「論文代寫/潤稿」而非研究設計，請立刻：

1. 輸出：`RESET-FOCUS: THThesis-Research-Mode`
2. 回到 `ai-handoff.md` 的 `Next todo`
3. 重新給出 1～3 個研究/實驗/分析導向的可執行下一步

---

## 為什麼要這樣做？

使用者會在 **Cursor / Codex / Claude Code** 之間隨時切換。  
這個設計的目標是：

- 任何工具只要讀 `Thesis/00_State/ai-handoff.md`（必要時再看 `state.md` / `DailyNotes.md`），
  就能直接接上你的進度，繼續往下做；
- 使用者不需要在每個工具裡重複解釋研究上下文與目前狀態。

因此，在這個 repo 裡，只要你有實質貢獻，就必須把 `ai-handoff.md` 當作「給下一位助理看的說明書」來維護，而不是只寫給自己看。
