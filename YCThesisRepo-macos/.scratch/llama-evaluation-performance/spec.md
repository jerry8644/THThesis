# LLaMA SiLU/SwiGLU 正式評估效能最佳化規格

**Status:** ready-for-agent

正式規格發布於 `docs/specs/llama-evaluation-performance-optimization.zh-TW.md`。該文件的 Problem Statement、Solution、User Stories、Implementation Decisions、Testing Decisions、Out of Scope 與 Further Notes 為本 effort 的完整需求來源。

## Tracker summary

- Research Result Data 必須相對 Accepted Research Reference 逐值不變。
- Candidate Formal Result 必須隔離，且只能以相同 Formal Run Identity 續跑。
- Model Activation Value 與 Witness Evaluation Record 共用精確核心但使用不同介面。
- 正式 M4 Pro 路徑固定八 workers，保留 Order-Sensitive Research Metric 累加順序。
- Fast Iteration Path、Performance Qualification 與一次完整 Formal Evidence Run 依序驗收。
- 完整 WikiText-2 + LAMBADA、三 budgets 與 diagnostics 的目標 wall time 為不超過兩小時。
