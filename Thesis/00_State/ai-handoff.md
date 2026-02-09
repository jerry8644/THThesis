# AI Handoff（跨工具接力狀態）

> 單一真相來源給所有 AI（Cursor / Codex / Claude Code）。  
> 任何一個助理在這個專案裡動手做事，都必須維護這個檔。

---

## Current focus（目前專注中）

- Handoff 機制驗證中：Claude 已成功讀取 `ai-handoff.md` 並產生接手摘要，等待 Cursor 回來確認往返更新是否正確。驗證完成後，focus 應轉回 Phase 3 研究內容。

---

## Last action（上一個具體動作）

- 時間：2026-02-09 PM
- 由誰執行：[Claude]
- 做了什麼：
  - 依照 `ai-handoff-claude-instructions.md` 讀取 `ai-handoff.md`、`state.md`、`DailyNotes.md`，成功產生接手摘要（含研究進度、上一輪動作、建議下一步）。
  - 驗證 handoff 機制可運作：Claude 能正確辨識 Cursor 留下的狀態並接力。
  - 更新本檔（`ai-handoff.md`）與 `DailyNotes.md`，完成 Cursor → Claude 單向接力的驗證。

---

## Next todo（可以被任何 AI 接手的下一步）

- [x] 實際用 Codex 或 Claude Code 在當前 repo 啟動一次 session，確認它們能依說明檔正確讀取 `ai-handoff.md` 並產生接手摘要。（Claude 已於 2026-02-09 完成驗證）
- [ ] 在一次完整往返（Cursor → 外部 AI → Cursor）後，檢查 `ai-handoff.md` / `DailyNotes.md` 是否都有被雙方正確更新，必要時微調說明檔與 commands。
- [ ] Phase 3 最小可行實驗：用主線 proxy `derivative_phase_magnitude` 對 right / left / handheld / bag 四種擺放跑同一套設定（含 negative control + ablation）。

> 原則：
> - 保持列表短小（通常 1～3 個）
> - 任務要寫到「任何一個 AI 看了就知道怎麼開始」的程度

---

## Notes for next assistant（給下一位助理的提醒）

- Handoff 機制已通過 Cursor → Claude 單向驗證。下一步是讓 Cursor 回來確認本檔更新是否符合預期（完成完整往返）。
- 驗證完畢後，focus 應轉回 Phase 3 研究內容（主線 proxy: `derivative_phase_magnitude`）。
- 研究狀態的完整上下文見 `state.md` 與 `Thesis/20_Research_Phase/00_Overview/00_我現在做到哪裡.md`。

---

## How other tools should use this file（給非 Cursor 的助理看）

- 打開這個專案時，請**先讀這個檔**，再視需要讀：
  - `Thesis/00_State/state.md`
  - `Thesis/DailyNotes.md`
- 幫我做完一個非 trivial 步驟（改 code、設實驗、看結果）後，請：
  - 更新 `Current focus`
  - 覆蓋最新的 `Last action`
  - 勾選 / 更新 `Next todo`，讓下一個助理可以直接接力

