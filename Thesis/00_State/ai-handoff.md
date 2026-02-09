# AI Handoff（跨工具接力狀態）

> 單一真相來源給所有 AI（Cursor / Codex / Claude Code）。  
> 任何一個助理在這個專案裡動手做事，都必須維護這個檔。

---

## Current focus（目前專注中）

- Phase 3 的關鍵實驗（gold eval、CNN vs LogReg、3-class LOSO CV、4-class 比較、refine sweep v2、公眾 dataset eval、Task 7 真實 switch）已由 Codex 跑完並寫成 5 份報告在 `Thesis/20_Research_Phase/40_Phase3/`。
- 現在的重點是：把這些結果整理進論文的 Results / Discussion，並用「研究問題 vs 實驗 vs 結論」的方式收斂 Phase 3。

---

## Last action（上一個具體動作）

- 時間：2026-02-09 PM
- 由誰執行：[Cursor]
- 做了什麼：
  - 確認 Codex 產生的 5 份 Phase3 報告：
    - `Phase3-Gold-Eval-Hungarian-2026-02-09.md`
    - `Phase3-LOSO-CV-3Class-2026-02-09.md`
    - `Phase3-Placement-4Class-Comparison-2026-02-09.md`
    - `Phase3-Refine-Sweep-v2-NaN-Diagnosis-2026-02-09.md`
    - `Phase3-Task7-Real-Switch-Results-2026-02-09.md`
  - 說明這些結果各自解決了原本 research audit plan 中：
    - gold eval 是否偏樂觀（Hungarian vs greedy）  
    - CNN vs LogReg 是否公平比較（統一 window、3/4-class）  
    - 有沒有 LOSO CV + 統計檢定（McNemar）  
    - refine sweep v2 在公眾 dataset 上 NaN 的真正原因（speed bucket 空集合）  
    - Task 7 真實 mid-walk switch 在實際錄音下的表現（方向正確但時間點偏晚）
  - 把「為什麼 Cursor 做的事沒有出現在 ai-handoff」的原因釐清：之前只改 worktree 版本、沒同步到 repo；現在已改成直接改 repo 裡的這個檔，並 commit 到 `main`。

---

## Next todo（可以被任何 AI 接手的下一步）

- [ ] 由下一位助理（推薦用 Claude）閱讀上述 5 份 Phase3 報告，草擬論文中 Phase 3 的 Results + Discussion（可以先用中文，之後再轉英文）。
- [ ] 幫我整理一張「研究問題 vs 實驗 vs 結論」對照表，寫回 `Thesis/00_State/`（或 Phase3 專用 state 檔），標記哪些疑慮已被解決、哪些仍是 limitation / future work。
- [ ] 若需要補實驗，再依照這張表決定是否要加跑新的 Phase3 任務（例如更嚴格的 negative control 或其他 placement scenario）。

> 原則：
> - 保持列表短小（通常 1～3 個）
> - 任務要寫到「任何一個 AI 看了就知道怎麼開始」的程度

---

## Notes for next assistant（給下一位助理的提醒）

- 這個檔案是 **所有 AI 的單一真相來源**：Cursor / Codex / Claude 在這個 repo 動手做事後，都必須更新 `Current focus`、`Last action`、`Next todo`。
- Phase 3 目前的技術結果集中在 `Thesis/20_Research_Phase/40_Phase3/*.md`；如果只看一個檔開始，建議先看 LOSO CV + CNN vs LogReg 比較，再回頭看 gold eval 和 Task 7。
- 想快速理解整體故事，可以先讀 `Thesis/00_State/research_story_for_me.md`，再回來看本檔和 Phase3 報告。

---

## How other tools should use this file（給非 Cursor 的助理看）

- 打開這個專案時，請**先讀這個檔**，再視需要讀：
  - `Thesis/00_State/state.md`
  - `Thesis/DailyNotes.md`
- 幫我做完一個非 trivial 步驟（改 code、設實驗、看結果）後，請：
  - 更新 `Current focus`
  - 覆蓋最新的 `Last action`
  - 勾選 / 更新 `Next todo`，讓下一個助理可以直接接力

