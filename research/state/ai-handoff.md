# AI Handoff（跨工具接力狀態）

> 單一真相來源給所有 AI（Cursor / Codex / Claude Code）。  
> 任何一個助理在這個專案裡動手做事，都必須維護這個檔。

---

## Current focus（目前專注中）

- Phase 3 的 5 份實驗報告已全部閱讀、分析完畢，並產出兩份收斂文件：
  1. 「研究問題 vs 實驗 vs 結論」對照表（`Thesis/00_State/phase3-research-question-map.md`）
  2. Phase 3 Results + Discussion 中文草稿（`Thesis/20_Research_Phase/40_Phase3/Phase3-Results-Discussion-Draft-zh.md`）
- 現在的重點是：作者（Jerry）審閱草稿，決定是否需要補實驗或調整敘事角度，之後再轉英文寫入正式論文。
- 另外已新增跨平台 handoff v2（角色鎖 + 動態 prompt 產生器），目標是避免在 Cursor / Codex / Claude 切換時定位漂移。
- 已完成 handoff v2 的多輪模擬測試，正在根據失敗模式強化首回合握手穩定性。

---

## Last action（上一個具體動作）

- 時間：2026-02-09 深夜（稍晚）
- 由誰執行：[Codex]
- 做了什麼：
  - 跑完 handoff v2 三輪模擬測試（24 筆規則測試 + 36 筆變體測試 + 150 筆隨機擾動壓測），檢查是否偏向論文代寫與是否漏握手欄位。
  - 失敗主要集中在四類：`missing_read_ack`、`missing_question`、`topic_drift_to_writing`、`steps_not_1_to_3`。
  - 確認在「合規回覆」與「RESET-FOCUS 回正」情境下可穩定過關；目前改進重點是降低漏欄位機率。

---

## Next todo（可以被任何 AI 接手的下一步）

- [x] 由 Claude 閱讀 5 份 Phase3 報告，草擬論文中 Phase 3 的 Results + Discussion（中文）→ 已完成，見 `Phase3-Results-Discussion-Draft-zh.md`
- [x] 整理「研究問題 vs 實驗 vs 結論」對照表 → 已完成，見 `phase3-research-question-map.md`
- [x] 評估是否需要補實驗 → 結論：目前不急，詳見對照表底部
- [ ] 依模擬失敗模式，強化首回合固定輸出模板（避免漏「已讀確認 / 問句 / 1-3 steps」）。
- [ ] 實測一次完整接力：Cursor → Claude → Codex → Cursor，確認首回合都遵守研究模式鎖與握手格式。
- [ ] 作者（Jerry）審閱 Results + Discussion 草稿，確認敘事角度和重點是否正確，標記需要修改的地方。
- [ ] 將中文草稿轉為英文，整合進正式論文章節。
- [ ] 決定是否要處理 bag-handheld 混淆（補資料/特徵工程）或先列為 future work。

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
