# 01 — 建立 provenance-bound causal attribution cohort

**What to build:** 研究者可從六個完整 model × corpus signed-bias populations，以固定規則產生包含 direction drivers、counter-drivers 與 near-zero controls 的 Causal Attribution Cohort，並稽核每個選取項目的來源與 population coverage。

**Blocked by:** None — can start immediately.

**Status:** completed

- [x] cohort selection 對相同 records 永遠產生相同 sample identities 與順序。
- [x] 每個 cell 的三個 strata、label-weighted contribution、source hash 與 selection rule 都寫入 machine-readable artifact。
- [x] ties、單一方向 population、near-zero 不足與 skipped samples 有明確且測試覆蓋的行為。
- [x] cohort 明示為 mechanistic sample，不產生或覆寫 Population Direction Anchor。
