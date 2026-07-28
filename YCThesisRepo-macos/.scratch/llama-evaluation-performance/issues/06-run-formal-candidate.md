# 06 — 驗收完整 Candidate Formal Result

**What to build:** 研究者可執行一次完整 WikiText-2 與 LAMBADA 候選評估，得到可稽核的 invariance 與 wall-time 結論，且不接觸原始 Accepted Research Reference。

**Blocked by:** 05 — 建立 Fast Iteration Path 與 Performance Qualification.

**Status:** blocked by continuously restarting matched-study workloads; qualification and LAMBADA task preflight passed

- [x] 所有局部與完整自動化 tests 通過。
- [x] Real-Model Smoke Check 通過並記錄時間。
- [x] Performance Qualification 報告 reference/candidate effect 與 95% 信賴區間。
- [x] LAMBADA 離散 task batching 對完整 1,000 筆、四個 arms 通過 accepted exact-match preflight。
- [x] Formal resume execution checkpoint 累加所有 process segments，避免低估 wall time。
- [ ] 完整 candidate 對兩個 corpora、三 budgets 與 diagnostics 通過 Formal Invariance Gate。
- [ ] 完整 candidate wall time 不超過 7,200 秒；若未達標，留下 CPU-first 證據並建立 MLX/Metal 後續範圍，不以資料近似繞過。

Formal candidate 曾在乾淨 worktree 啟動，但同一主機上的 matched-study pipeline 多次自動串接或重啟 7B activation capture、GPT-2 model evaluation、factorial 與 proof-cost stages。v3 在 WikiText 534/2,185 時因新的 7B capture 造成 swap 而停止；該部分結果不作 wall-time acceptance。中斷也促成 execution checkpoint 修正。外部 pipeline 隨後再次從 0 重算 GPT-2 WikiText，因此尚無足夠長的無競爭窗口可完成兩 corpus 正式候選；未經授權不停止或暫停另一項研究。
