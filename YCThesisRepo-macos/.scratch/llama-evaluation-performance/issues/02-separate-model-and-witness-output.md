# 02 — 分離 Model Activation Value 與 Witness Evaluation Record

**What to build:** 模型評估只產生 FP32 Model Activation Value，witness 路徑繼續取得完整整數與餘數，兩者由同一 circuit-faithful arithmetic core 計算且無法誤用。

**Blocked by:** 01 — 保護 Accepted Research Reference 與 Candidate Formal Result.

**Status:** completed

- [x] 公開 evaluator API 回傳名稱與型別不同的兩種 domain outputs。
- [x] Model Activation Value 對所有 budgets 與 edge cases 都和 Witness Evaluation Record 的 FP32 output bit-exact。
- [x] model-only native path 不要求或配置 output-int 與 remainder arrays。
- [x] witness generator、family preparation 與既有 witness tests 語意不變。
- [x] 完整模型 hooks 只呼叫 model-facing output。
