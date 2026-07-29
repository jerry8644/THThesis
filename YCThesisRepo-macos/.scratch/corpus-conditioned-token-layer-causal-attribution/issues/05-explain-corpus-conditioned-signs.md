# 05 — 彙整 corpus-conditioned causal explanation

**What to build:** 研究者可由 GPT-2 與 LLaMA causal records 重建六個 cells 的 token/layer signed contributions、cancellation、layer regions、order interactions 與 top drivers，並取得一份直接回答三個 corpus 符號差異的繁體中文報告。

**Blocked by:** 03 — 打通 GPT-2／GELU token-layer causal interventions；04 — 打通 LLaMA-2／SiLU／SwiGLU token-layer causal interventions。

**Status:** completed

- [x] summary 分開呈現 Population Direction Anchors 與 cohort causal outcomes。
- [x] 每個 cell 報告正負 token mass、cancellation ratio、early/middle/late contributions、top layers/tokens 與 order disagreement。
- [x] cross-model 解釋限於 activation-dependent error、architecture-conditioned propagation 與 token-specific loss sensitivity 的證據鏈。
- [x] 報告保留 cohort selection、ordered attribution、跨模型 tokenization 與 negative ΔPPL 的限制。
