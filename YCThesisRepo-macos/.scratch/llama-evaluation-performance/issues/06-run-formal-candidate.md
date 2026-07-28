# 06 — 驗收完整 Candidate Formal Result

**What to build:** 研究者可執行一次完整 WikiText-2 與 LAMBADA 候選評估，得到可稽核的 invariance 與 wall-time 結論，且不接觸原始 Accepted Research Reference。

**Blocked by:** 05 — 建立 Fast Iteration Path 與 Performance Qualification.

**Status:** in progress; qualification and LAMBADA task preflight passed

- [x] 所有局部與完整自動化 tests 通過。
- [x] Real-Model Smoke Check 通過並記錄時間。
- [x] Performance Qualification 報告 reference/candidate effect 與 95% 信賴區間。
- [x] LAMBADA 離散 task batching 對完整 1,000 筆、四個 arms 通過 accepted exact-match preflight。
- [x] Formal resume execution checkpoint 累加所有 process segments，避免低估 wall time。
- [ ] 完整 candidate 對兩個 corpora、三 budgets 與 diagnostics 通過 Formal Invariance Gate。
- [ ] 完整 candidate wall time 不超過 7,200 秒；若未達標，留下 CPU-first 證據並建立 MLX/Metal 後續範圍，不以資料近似繞過。
