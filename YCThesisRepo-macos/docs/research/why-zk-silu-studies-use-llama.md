# Why ZK SiLU/SwiGLU Studies Use LLaMA Models

Date: 2026-07-24

## Research question and evidentiary rule

This note asks why zkLLM, ZKTorch, and VeriLoRA evaluate LLaMA-family models, why they use the reported versions and scales, and why they do not use other LLaMA versions.

The papers do **not** contain a direct statement such as “we selected LLaMA because it is the mainstream model.” The analysis therefore separates:

- **Author-stated evidence:** experimental scope, system objective, architecture, model list, and resource measurements explicitly reported by the authors.
- **Conservative inference:** an explanation consistent with release dates, model availability, architecture coverage, benchmark design, and measured cost, but not stated as the authors' motivation.

## Executive conclusion

`LLaMA-2-7B` is the only reliable common model across all three studies. It is also the most defensible canonical model for a thesis experiment on lookup-based SiLU/SwiGLU because:

1. zkLLM evaluates it and explicitly provides a lookup-based construction for Swish/SwiGLU;
2. ZKTorch uses it as its large-LLM end-to-end case, although ZKTorch does not explicitly discuss SiLU;
3. VeriLoRA evaluates it in its SwiGLU protocol and its public implementation supports LLaMA-2 7B/13B;
4. unlike VeriLoRA's reported `LLaMA-3.2 11B`, its identity and reproducibility are not ambiguous.

This conclusion is based on cross-paper reproducibility and architecture fit. It should **not** be rewritten as a claim that all three author teams explicitly called LLaMA-2-7B “mainstream.”

## Comparison

| Study | What the authors explicitly establish | Conservative explanation of model choice | Why not other versions? |
|---|---|---|---|
| zkLLM | Evaluates two open-source LLM families, OPT and LLaMA-2, from 125M to 13B; supports GELU and Swish/SwiGLU | OPT and LLaMA-2 cover two important Transformer/activation branches: OPT/GELU and LLaMA-2/SwiGLU | 7B and 13B are the Llama 2 sizes within the paper's 13B ceiling; 70B is outside it. Llama 3 arrived only six days before the first arXiv submission |
| ZKTorch | Compiles all MLPerf Edge v4.1 models, plus RNNT and LLaMA-2-7B; uses LLaMA-2-7B as a large-LLM case | LLaMA adds a large Transformer stress test to a broad compiler evaluation and demonstrates coverage beyond CNNs | Exact reason for 7B is unstated. It is the smallest standard Llama 2 size and is already expensive for the CPU prover. No evidence establishes why the authors retained Llama 2 rather than a 3.x model |
| VeriLoRA | Targets verifiable LoRA fine-tuning, presents LLaMA/SwiGLU processing, and evaluates several purported LLaMA scales plus OPT | LLaMA directly matches the paper's SwiGLU and LoRA workflow; the implementation also descends from zkLLM and is LLaMA-specific | The paper says “varying scales,” but does not explain each checkpoint. Its `LLaMA-3.2 11B` label is underspecified and conflicts with Meta's official text-only model lineup |

## 1. zkLLM

### Author-stated evidence

zkLLM describes its evaluation as covering “two classes of open-source LLMs,” OPT and LLaMA-2. Its table includes OPT-125M, 350M, 1.3B, 2.7B, 6.7B, and 13B, followed by LLaMA-2-7B and LLaMA-2-13B. The workload uses C4 with sequence length 2048. The largest claimed and measured scale is 13B. [zkLLM §8](https://arxiv.org/html/2404.16109#S8)

The paper also explicitly treats both GELU and Swish/SwiGLU. For SwiGLU, it reduces Swish to multiplication by sigmoid and makes the sigmoid relation verifiable using its lookup-based machinery. Thus the LLaMA branch is technically relevant to a SiLU/SwiGLU study, while the OPT branch supplies a different activation and architecture. [zkLLM §6.1.2](https://arxiv.org/html/2404.16109#S6.SS1.SSS2)

The paper does not state why LLaMA was preferred over every other open LLM, nor why exactly 7B and 13B were chosen.

### Conservative inference

The official Llama 2 family contains 7B, 13B, and 70B parameter models. zkLLM selected exactly the two official sizes that do not exceed its stated 13B evaluation ceiling. [Meta Llama 2 model card](https://github.com/meta-llama/llama-models/blob/main/models/llama2/MODEL_CARD.md)

The resource results support a scale-bound explanation: LLaMA-2-13B already reaches 23.1 GB peak memory and 803 seconds of proving time in the reported environment. It is therefore reasonable to infer that 70B was outside the intended evaluation envelope, but the authors do not explicitly say “we omitted 70B due to memory or time.” [zkLLM §8](https://arxiv.org/html/2404.16109#S8)

Llama 3 was announced on 2024-04-18, whereas zkLLM v1 was submitted on 2024-04-24. A six-day interval is insufficient evidence of deliberate exclusion; the conservative conclusion is simply that Llama 3 arrived too late to be an established target during most of the work. [Meta Llama 3 release](https://ai.meta.com/blog/meta-llama-3/), [zkLLM version history](https://arxiv.org/abs/2404.16109)

The official zkLLM repository only documents LLaMA-2 7B/13B, and its FFN example restricts the size choice to 7 or 13; the README warns that other models have not been tested. This makes the reported LLaMA-2 results reproducible, but does not reveal the original selection motive. [zkLLM repository](https://github.com/jvhs0706/zkllm-ccs2024), [LLaMA FFN script](https://github.com/jvhs0706/zkllm-ccs2024/blob/main/llama-ffn.py)

## 2. ZKTorch

### Author-stated evidence

ZKTorch's explicit selection principle is breadth: the evaluation covers all models in MLPerf Edge v4.1 and additionally includes RNNT and LLaMA-2-7B. The paper says its 61-operation compiler coverage is sufficient for these models. [ZKTorch §2.4](https://arxiv.org/html/2507.07031#S2.SS4), [ZKTorch §6.1](https://arxiv.org/html/2507.07031#S6.SS1)

The introduction presents LLaMA-2-7B as the large-model case and contrasts a general compiler with prior systems specialized for either CNNs or LLMs. This directly supports the interpretation that LLaMA is included to show that a general-purpose system also handles a real large Transformer. [ZKTorch §1](https://arxiv.org/html/2507.07031#S1)

However, ZKTorch never names SiLU or SwiGLU in the paper. Its explicit nonlinear lookup example is ONNX GELU. Therefore ZKTorch is evidence that the compiler can prove an end-to-end LLaMA-2-7B graph, but it is not direct evidence of a dedicated SiLU lookup experiment.

### Conservative inference

The paper gives no explicit reason for selecting 7B rather than 13B or 70B. LLaMA-2-7B is the smallest standard Llama 2 model, yet even a one-token proof takes 2,645.5 seconds, 100.14 seconds to verify, and produces a 22.85 MB proof on the reported 64-thread, 4 TB CPU server. It is therefore reasonable to view 7B as a practical stress point for this CPU-oriented system. Claiming that larger models were omitted specifically because of cost would go beyond the text. [ZKTorch §6](https://arxiv.org/html/2507.07031#S6)

The paper was submitted in July 2025, when Llama 3.x existed, so publication chronology alone cannot explain the continued use of Llama 2. Continuity with zkLLM and implementation maturity are plausible explanations, but neither is stated. ZKTorch itself declines a direct performance comparison with zkLLM because zkLLM is GPU-based while ZKTorch is CPU-intensive; this weakens any stronger claim that LLaMA-2-7B was chosen primarily to benchmark head-to-head against zkLLM. [ZKTorch §6.3](https://arxiv.org/html/2507.07031#S6.SS3), [ZKTorch version history](https://arxiv.org/abs/2507.07031)

## 3. VeriLoRA

### Author-stated evidence

VeriLoRA targets verifiable LoRA fine-tuning. Its system description uses LLaMA as the representative Transformer and explicitly treats SwiGLU through `zkSwiGLU`. The implementation description also includes LLaMA-specific processing, and the public repository says the code was developed from zkLLM. These facts give a stronger architecture and implementation-lineage reason for using LLaMA than a generic popularity argument. [VeriLoRA §3.1](https://arxiv.org/html/2508.21393#S3.SS1), [VeriLoRA §4.1.3](https://arxiv.org/html/2508.21393#S4.SS1.SSS3), [VeriLoRA repository](https://github.com/liaoguofu/VeriLoRA)

The experimental section says the models have “varying scales” and lists:

- LLaMA-3.2 3B and 11B;
- LLaMA-2 7B and 13B;
- OPT 6.7B and 13B.

The authors do not explicitly justify each version or size. A matched-scale comparison is plausible—LLaMA-2-7B versus OPT-6.7B and LLaMA-2-13B versus OPT-13B—but remains an inference. [VeriLoRA §6.1](https://arxiv.org/html/2508.21393#S6.SS1)

### Model-name and reproducibility problems

VeriLoRA's `LLaMA-3.2 11B` entry must not be treated as an unambiguous text-only model:

1. Meta's official Llama 3.2 **text-only** lineup contains 1B and 3B models. [Meta Llama 3.2 text model card](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md)
2. Meta's official 11B entry is **Llama 3.2 Vision**, a multimodal model that adds a vision adapter and cross-attention around a Llama 3.1 text-model core. [Meta Llama 3.2 Vision model card](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD_VISION.md)
3. VeriLoRA writes only `LLaMA-3.2 11B`, supplies no exact checkpoint identifier, uses English C4 text, and does not describe proving the vision encoder, adapter, or multimodal cross-attention. The reported identity is therefore ambiguous and likely mislabeled or materially underspecified. “Likely” is an inference; ambiguity is directly verifiable.
4. The released `llama-ffn.py` and `llama-commit.py` scripts restrict model size to LLaMA-2 7B/13B identifiers. No released path visibly reproduces the claimed Llama 3.2 or Vision case as-is. [VeriLoRA `llama-ffn.py`](https://github.com/liaoguofu/VeriLoRA/blob/main/llama-ffn.py), [VeriLoRA `llama-commit.py`](https://github.com/liaoguofu/VeriLoRA/blob/main/llama-commit.py)

There are additional internal inconsistencies:

- The ZK results list LLaMA-3.2-3B, purported LLaMA-3.2-11B, LLaMA-2-7B/13B, and OPT-6.7B/13B. A later no-ZK baseline passage instead lists LLaMA-3.2-1B, LLaMA-3.2-3B, LLaMA-2-7B, and LLaMA-3.1-8B. These may be different experiment sets, so this is not automatically a contradiction, but they do not supply a matching baseline for every ZK model. [VeriLoRA §6.4](https://arxiv.org/html/2508.21393#S6.SS4)
- The memory discussion says `LLaMA-2-11B`, a model absent from its table; the table instead contains `LLaMA-3.2 11B`. This is a clear naming error.
- The paper cites the Llama 2 reference for the claimed Llama 3.2 models rather than providing a Llama 3.2 source.
- The `LLaMA-3.2 11B` label already appears in the first arXiv version and persists in the later version, so it is not merely a difference between the early and final model lists. [VeriLoRA v1 §6.1](https://arxiv.org/html/2508.21393v1#S6.SS1), [VeriLoRA version history](https://arxiv.org/abs/2508.21393)

Accordingly, VeriLoRA can support the general claim that LLaMA/SwiGLU models are evaluated for verifiable LoRA training, but its claimed LLaMA-3.2-11B result should not support a canonical checkpoint decision unless the authors clarify the exact model and release reproducible code.

## Implication for this thesis

For a mainstream, defensible, and reproducible SiLU/SwiGLU model target, use `LLaMA-2-7B` as the canonical literature-aligned model:

- it is the only exact LLaMA checkpoint shared by zkLLM, ZKTorch, and VeriLoRA;
- it is a genuine text-only causal LLM with native SwiGLU;
- it is the smallest official Llama 2 size and therefore the least costly model that preserves this cross-paper alignment;
- zkLLM and the VeriLoRA code lineage provide concrete LLaMA-2-7B paths.

The claim should be scoped as follows:

> LLaMA-2-7B was selected because it is the common, reproducible LLaMA/SwiGLU model across the reviewed ZK studies and gives stronger literature alignment than a smaller convenience model.

Avoid the stronger unsupported statement:

> The three papers chose LLaMA-2-7B because the authors identified it as the mainstream standard.

The available primary sources do not establish that motivation.
