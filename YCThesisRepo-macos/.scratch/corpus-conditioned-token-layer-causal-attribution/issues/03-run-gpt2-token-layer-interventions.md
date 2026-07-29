# 03 — 打通 GPT-2／GELU token-layer causal interventions

**What to build:** 研究者可在 GPT-2 exact-erf GELU baseline 與 budget-512 circuit-faithful Hermite evaluator 間選擇 layers，對三個 corpus cohort 產生可續跑的 per-token ordered-path causal records。

**Blocked by:** 01 — 建立 provenance-bound causal attribution cohort；02 — 建立 bidirectional ordered attribution analyzer。

**Status:** completed

- [x] selective layer intervention 只改 exact-erf GELU evaluation，不改 checkpoint、tokenizer、inputs 或其餘 MLP computation。
- [x] 三個 corpus cohort 都保存 baseline、all-layer、forward、reverse token losses 與 decoded token metadata。
- [x] run identity 與 record hashes 支援 safe resume，任一 protocol/model/manifest/LUT/implementation drift 都 fail closed。
- [x] miniature model integration test 與真實 GPT-2 smoke／study run 通過。
