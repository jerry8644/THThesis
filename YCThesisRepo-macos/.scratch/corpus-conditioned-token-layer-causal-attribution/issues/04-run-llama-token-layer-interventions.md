# 04 — 打通 LLaMA-2／SiLU／SwiGLU token-layer causal interventions

**What to build:** 研究者可在 LLaMA-2 native SiLU baseline 與 budget-512 circuit-faithful Hermite evaluator 間選擇 layers，對三個 corpus cohort 產生可續跑的 per-token ordered-path causal records，同時保留原生 SwiGLU path。

**Blocked by:** 01 — 建立 provenance-bound causal attribution cohort；02 — 建立 bidirectional ordered attribution analyzer。

**Status:** completed

- [x] selective layer intervention 只切換 SiLU gate activation evaluator，up branch、multiplication、down projection 與其餘 inference 不變。
- [x] 三個 corpus cohort 都保存 baseline、all-layer、forward、reverse token losses 與 decoded token metadata。
- [x] circuit-faithful output path、model/tokenizer revisions、manifest 與 budget-512 LUT identity 都被驗證。
- [x] miniature model integration test 與真實 LLaMA-2 smoke／study run 通過。
