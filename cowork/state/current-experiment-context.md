# Current Experiment Context

## Current phase
Phase 3：Task pipeline scaffold

## Current question
F0 event-score route 已經從 phase-bin route 轉成 `event-score head -> peak decoder -> IC/HS timing`。目前要決定 decoder 的 `min_sep_sec` 初始化策略：不要再用手寫公式，而是測試能否用 source-learned support-conditioned regression initializer，並進一步把 feature set 精簡到最容易解釋的 minimal5。

## Do now
- Cloud 接手 `cowork/state/cloud_minsep_initializer_task_2026-05-01.md`
- 在 `code/scripts/run_fda_event_score_learned_minsep_initializer.py` 新增 `--feature-set minimal5`
- 重跑 minimal5 learned `min_sep_sec` initializer，與 fixed / hand_p05 / compact learned initializer 比較
- 回報時用中文說明：問題、改了什麼、結果、意義、下一步

## Read next only if needed
- `notes/研究主線.md`
- `cowork/state/cloud_minsep_initializer_task_2026-05-01.md`
- `code/scripts/run_fda_event_score_learned_minsep_initializer.py`
- `results/fda_experiments/event_score_learned_minsep_initializer_compact_multiseed_20260501/multiseed_summary.md`

## Mode lock
預設是研究架構、實驗設計、結果分析與下一步規劃。
除非使用者明確要求，否則不要主動切到論文正文代寫或潤稿。
