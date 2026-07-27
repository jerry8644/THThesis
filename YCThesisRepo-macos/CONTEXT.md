# ZK-Friendly SiLU Approximation Research

This context defines the language used to design and evaluate a verifiable SiLU approximation study without conflating approximation effects with activation replacement.

## Language

**Native SiLU Model**:
A model whose original architecture and trained weights use SiLU as the activation, so its activation-input distribution and task behavior are valid SiLU study subjects.
_Avoid_: SiLU-patched GELU model, converted GPT-2

**Canonical Activation-Input Model**:
The single Native SiLU Model designated as the reproducible source of gate-projection inputs for the main experiment. For this study, that model is the pretrained base checkpoint `meta-llama/Llama-2-7b-hf`, not its chat-tuned variant.
_Avoid_: model under proof, full-model proof target

**Canonical Activation Precision**:
The numerical precision used by the unquantized model when producing activation inputs for the canonical experiment. This study uses FP32 model execution and stores the captured gate-projection tensor as float32 before any circuit fixed-point conversion.
_Avoid_: 4-bit model quantization, 8-bit model quantization, Halo2 fixed-point scale

**Porting Corpus**:
The text corpus used to exercise the existing extraction, approximation, witness, and proof workflow while moving it to SiLU. The WikiText-2 raw-v1 test split (`wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw`) is both the Porting Corpus and the Canonical Experiment Corpus for the current engineering-port scope. File order is preserved and each non-whitespace line is one sample, matching the existing YCRepo scan.
_Avoid_: LLaMA training corpus, C4

**Canonical Experiment Corpus**:
The fixed, reproducible text source used to generate activation inputs for the experiment that determines whether the SiLU Engineering Port is complete. For the current scope, this is WikiText-2.
_Avoid_: representative LLaMA pretraining distribution, multi-corpus evaluation

**Observed-Range Stress Input**:
The sample-and-layer activation tensor whose observed scalar range, defined as maximum minus minimum, is widest among all candidates scanned from the Canonical Experiment Corpus. It stresses the approximation domain but is not necessarily representative or the input with maximum approximation error.
_Avoid_: typical input, worst approximation-error input

**Observed-Range LUT Domain**:
The symmetric power-of-two interval chosen after input scanning as the smallest such interval that contains the global minimum and maximum observed across the Canonical Experiment Corpus. It is derived from native model observations rather than inherited from the GELU experiment.
_Avoid_: fixed GELU range, unbounded SiLU domain

**Canonical LUT Budget**:
The number of equal Hermite intervals, and therefore Hermite parameter rows, used by the Production Proof Run. The current SiLU Engineering Port uses 32,768 to carry forward YCThesis's principal high-precision setting.
_Avoid_: universally optimal budget, automatically selected budget

**Canonical Proof Layout**:
The row-packing configuration used for the Production Proof Run. The current SiLU Engineering Port uses packed4 to align with YCThesis's principal high-precision comparison.
_Avoid_: universally fastest layout, maximum packing

**Hermite-LUT SiLU Approximation**:
A piecewise cubic Hermite approximation of SiLU whose interval endpoint values and derivatives are supplied by a lookup table for verifiable evaluation.
_Avoid_: exact SiLU, SiLU replacement

**Approximation Error**:
The difference between exact SiLU and the Hermite-LUT SiLU Approximation under the same inputs, excluding any error caused by changing a model's native activation.
_Avoid_: activation-replacement error

**Engineering Error Guard**:
A coarse sanity threshold that warns when the maximum absolute Approximation Error reaches 0.01. Passing it rules out an obviously broken port but does not establish high precision or research superiority.
_Avoid_: accuracy claim, Halo2 constraint, optimal-quality threshold

**Research Trade-off Frontier**:
The non-dominated combinations of model quality, approximation error, and proof cost among Hermite-LUT SiLU configurations. It does not imply comparison with other approximation methods.
_Avoid_: best configuration

**SiLU Engineering Port**:
The adaptation of the existing GELU-oriented Hermite-LUT and Halo2 research pipeline so that it generates, verifies, and evaluates Hermite-LUT SiLU Approximation on Native SiLU Models.
_Avoid_: new SiLU approximation method, state-of-the-art SiLU proof

**Activation-Level Completion**:
Completion of the SiLU Engineering Port at the standalone activation boundary: native input extraction, observed-range selection, Hermite-LUT generation, approximation-error reporting, witness generation, Production Proof Run, and independent verification. Model-level LLaMA evaluation is outside this boundary.
_Avoid_: model-level inference stability, full-model proof

**Production Proof Run**:
The config-driven Halo2 workflow that generates a cryptographic proof, verifies it against public inputs and outputs, and records reproducibility and cost metadata. A successful Production Proof Run is the proof-level completion criterion for the SiLU Engineering Port.
_Avoid_: MockProver run, simulation

**Mock Constraint Check**:
A non-cryptographic Halo2 development check used to diagnose whether lookup, decomposition, interpolation, and remainder constraints are satisfied. It supports debugging but is not a proof artifact or an independent research result.
_Avoid_: proof, production verification

**SiLU Activation**:
The standalone nonlinear function applied to a native model's gate-projection values. It is the computation approximated and verified by this project.
_Avoid_: SwiGLU, gated MLP

**Gated MLP**:
The larger model block that combines a SiLU-activated gate branch with another projected branch, typically by multiplication. Its multiplication and linear projections are outside the proof boundary.
_Avoid_: SiLU Activation
