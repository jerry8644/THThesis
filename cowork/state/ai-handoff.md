# AI Handoff

只在 resume work / 跨平台接手時讀這份檔案。

## Current focus

- Phase 3 的 5 份報告已讀完，已產出研究問題對照表與 Results + Discussion 中文草稿。
- 目前主要工作是審閱草稿、決定是否補實驗，以及把新的零記憶負擔 bootstrap workflow 穩定下來。

## Last action

- 時間：2026-03-06
- 由誰執行：[Codex]
- 做了什麼：
  - 修正 `code/scripts/generate_handoff_prompt.py`，讓 handoff prompt 只列非空必讀檔案，排除 Cursor 回程 prompt 的空白條目。
  - 對齊 `.cursor/commands/handoff-*` 的描述，移除把 `cross-agent-session-contract.md` 當作主入口的舊說法。
  - 新增 `cowork/state/workflow-validation-matrix.md`，收斂 quick ask / resume work / 回 Cursor 的驗收矩陣。
  - 已靜態驗證三個 handoff wrapper 輸出都含四點短握手要求，且無空白必讀檔案條目。

## Next todo

- [ ] 人工實測 Claude quick ask：確認只讀 `current-experiment-context.md`
- [ ] 人工實測 Codex / Claude / Cursor resume work：確認首回合符合四點短握手
- [ ] Jerry 審閱 Phase 3 草稿，決定先補實驗、轉英文，或只調整敘事
