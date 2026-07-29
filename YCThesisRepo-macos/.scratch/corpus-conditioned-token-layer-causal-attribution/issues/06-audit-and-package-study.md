# 06 — Audit 並封裝 causal attribution study

**What to build:** 審查者可用一組固定驗證命令確認 spec、records、summary、報告、provenance 與完整測試一致，並從 artifact bundle 重建所有主張。

**Blocked by:** 05 — 彙整 corpus-conditioned causal explanation。

**Status:** completed

- [x] targeted tests、完整 Python test suite 與 artifact validator 全部通過。
- [x] 六個 cells 的 completeness residual、hash chain、record count 與 cohort identities 全部通過 fail-closed audit。
- [x] 報告中的數值與 machine-readable summary 逐項一致。
- [x] 重建命令、execution metadata、已知限制與所有不利結果均包含在 final bundle。
