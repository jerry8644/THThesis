# ZK Research Using Lookup Methods for SiLU/SwiGLU

Date: 2026-07-24

## Research question

Which zero-knowledge ML/LLM studies actually use a lookup table or lookup argument for SiLU, Swish, or SwiGLU, and which models do they evaluate?

This note distinguishes:

1. a direct table for quantized SiLU/SwiGLU input-output pairs;
2. a lookup for sigmoid or exponentiation followed by arithmetic multiplication;
3. a generic lookup framework evaluated on a SiLU model without an isolated SiLU result; and
4. work that mentions SiLU but evaluates only GELU, ReLU, or another component.

## Findings

### 1. zkLLM: strongest established inference precedent

**Method.** zkLLM introduces `tlookup` for non-arithmetic tensor operations. For SwiGLU, the paper treats Swish as an input multiplied by sigmoid; sigmoid is made verifiable through `tlookup` and a reduction to the paper's `zkAttn` exponential machinery. This is a lookup-based SiLU/SwiGLU construction, but it is not a cubic Hermite-LUT.

**Models.** The end-to-end experiments cover:

- OPT-125M, 350M, 1.3B, 2.7B, 6.7B, and 13B;
- LLaMA-2-7B and LLaMA-2-13B.

The experiments use C4 inputs at the models' default sequence length of 2048. Only the LLaMA-2 branch is the relevant SiLU/SwiGLU precedent; OPT uses GELU.

**Evidence.**

- The activation section explicitly discusses SwiGLU, Swish, sigmoid, and the lookup-based reduction: [zkLLM §6.1.2](https://arxiv.org/html/2404.16109#S6.SS1.SSS2).
- The experimental table lists OPT and LLaMA-2 models through 13B: [zkLLM §8](https://arxiv.org/html/2404.16109#S8).
- The Llama 2 paper confirms that the model uses SwiGLU: [Llama 2, §2.2](https://arxiv.org/pdf/2307.09288).
- The authors' implementation is linked by the paper: [zkLLM official repository](https://github.com/jvhs0706/zkllm-ccs2024).

**Interpretation.** For verifiable **inference**, LLaMA-2-7B is the clearest mainstream model precedent for a lookup-based SiLU/SwiGLU study.

### 2. VeriLoRA: clearest direct activation-table construction

**Method.** VeriLoRA's `zkSwiGLU` protocol constructs a predefined set containing valid quantized activation input-output pairs and proves membership with lookup arguments and sumcheck. It separately proves activation correctness, quantization correctness, and residue correctness. This is the clearest direct lookup-table treatment of a SiLU/Swish-family activation found in the reviewed papers.

**Models.** The paper reports experiments across:

- LLaMA-3.2 3B and 11B;
- LLaMA-2 7B and 13B;
- OPT 6.7B and 13B.

The relevant SiLU/SwiGLU models are the LLaMA variants. The OPT results should not be cited as SiLU evidence.

**Workload boundary.** VeriLoRA proves LoRA fine-tuning, including forward propagation, backward propagation, and updates. It is not an inference-only Halo2 study.

**Evidence.**

- `zkSwiGLU` and its lookup relations are specified in [VeriLoRA §IV-A3](https://arxiv.org/html/2508.21393#S4.SS1.SSS3).
- The evaluated model list and C4 workload appear in [VeriLoRA §VI-A](https://arxiv.org/html/2508.21393#S6.SS1).
- The peer-reviewed version is available from [NDSS 2026](https://www.ndss-symposium.org/wp-content/uploads/2026-f2361-paper.pdf).
- The authors provide an [official repository](https://github.com/liaoguofu/VeriLoRA).

**Interpretation.** VeriLoRA supports the statement that direct lookup of quantized SwiGLU activation pairs is an active research approach, but its training-proof objective and hardware requirements are substantially broader than this thesis port.

### 3. ZKTorch: end-to-end LLaMA lookup precedent, but SiLU is not isolated

**Method.** ZKTorch uses the CQ/CQ2 lookup protocols. CQ2 verifies pointwise nonlinearities and scale-factor corrections, and the compiler can collapse a nonlinear subgraph into a direct input-output lookup. The paper explicitly illustrates this for GELU and says the same pointwise mechanism is generic.

**Model.** ZKTorch reports an end-to-end proof for LLaMA-2-7B, using 10-bit quantization and one input token.

**Evidence.**

- CQ2 is used for nonlinearities: [ZKTorch §4.1](https://arxiv.org/html/2507.07031#S4.SS1).
- Pointwise nonlinearities are compiled to CQ2 lookups: [ZKTorch §5.3](https://arxiv.org/html/2507.07031#S5.SS3).
- LLaMA-2-7B appears in the end-to-end evaluation: [ZKTorch §6.1–6.2](https://arxiv.org/html/2507.07031#S6).

**Limitation.** The paper does not explicitly name SiLU in its text or provide an isolated SiLU accuracy/cost measurement. LLaMA-2 uses SwiGLU, so the end-to-end result is supporting evidence for a generic lookup compiler handling a SiLU-family model, but it should not be described as a dedicated SiLU experiment.

### 4. ZK-DeepSeek: SiLU construction described, but not empirically benchmarked

**Method.** The paper describes an integer sigmoid/SiLU approximation using a lookup table for fractional powers of two, followed by arithmetic reconstruction of the exponential, sigmoid, and SiLU.

**Model.** The system targets DeepSeek-V3/DeepSeek-V3-0324.

**Evidence.**

- The SiLU construction is described in [ZK-DeepSeek §3.6](https://arxiv.org/html/2511.19902#S3.SS6).
- The model and implemented components are described in [§4–5](https://arxiv.org/html/2511.19902#S4).

**Limitation.** The evaluation benchmarks selected components, including `sigmoid_gate`; it does not report a SiLU component benchmark or a completed end-to-end proof of all 671B parameters. This is evidence of a proposed SiLU-capable construction, not a direct empirical SiLU precedent.

### 5. Work that should not be used as direct SiLU evidence

- **Jolt Atlas** is lookup-centric, but its reported language-model experiments are nanoGPT and GPT-2; the paper does not identify a SiLU experiment. [Jolt Atlas §6](https://arxiv.org/html/2602.17452#S6)
- **NANOZK** reports lookup approximations for softmax, GELU, and LayerNorm. Even though its model list includes TinyLLaMA, the paper does not establish a dedicated SiLU lookup result in the reported method.
- **ZKML/zkGPT** center their transformer experiments on GPT-2/GELU.
- **zkDL** develops a specialized ReLU proof for training.

These works may be cited as broader ZKML background, but not as evidence that a particular model was used to evaluate a SiLU lookup.

## What is mainstream?

The recurring research pattern is:

1. choose a LLaMA-family model whose MLP natively uses SiLU/Swish inside SwiGLU;
2. quantize activation inputs into a bounded integer domain;
3. verify a nonlinear input-output relation using a lookup argument, sometimes after digit/radix decomposition;
4. prove the remaining multiplications arithmetically;
5. report model-level quality drift together with proving and verification cost.

The most recurrent model anchors are:

1. **LLaMA-2-7B** — used by zkLLM and ZKTorch and also included in VeriLoRA;
2. **LLaMA-2-13B** — used by zkLLM and VeriLoRA;
3. **LLaMA-3.2 variants** — used by the newer VeriLoRA training study.

Therefore, **LLaMA-2-7B is the most defensible mainstream literature anchor** for an inference-oriented SiLU lookup proposal. It has stronger direct ZK precedent than SmolLM2, Qwen, or TinyLlama.

## Implication for this thesis

No reviewed primary source was found that combines **cubic Hermite interpolation, a Halo2 lookup table of endpoint values/slopes, and SiLU**. The proposed engineering port is therefore related to the lookup-based SiLU literature but should not claim to reproduce its exact construction.

For proposal alignment:

- use LLaMA-2-7B as the literature-aligned canonical model if access and runtime are acceptable;
- study the standalone SiLU values at the gate-projection output, consistently with the already agreed proof boundary;
- describe Hermite-LUT as this repository's interpolation-based lookup construction, not as the dominant lookup design in zkLLM or VeriLoRA;
- use a smaller LLaMA-compatible model only as a smoke-test implementation aid, not as the primary literature justification.
