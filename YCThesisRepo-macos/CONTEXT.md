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

**Model Evaluation Suite**:
The paired corpus set used to measure Model-Level Drift: the complete filtered WikiText-2 test evaluation and a fixed 1,000-sample LAMBADA evaluation, both capped at 64 tokens per sample.
_Avoid_: Canonical Experiment Corpus, activation scan, training data

**Fast Iteration Path**:
The development path that rapidly checks engineering correctness against fixed reference fixtures. Its reduced inputs cannot support model-quality conclusions or replace a Formal Evidence Run.
_Avoid_: smoke test as formal result, reduced formal evaluation

**Tiny Integration Check**:
The first Fast Iteration Path layer, using a deterministic local miniature model and fixed fixtures to exercise the complete evaluation contract without depending on full-model behavior.
_Avoid_: model-quality experiment, real-model validation

**Real-Model Smoke Check**:
The second Fast Iteration Path layer, using the canonical LLaMA checkpoint and one fixed bounded input to validate real-device, all-layer, and formal-configuration integration without producing research evidence.
_Avoid_: Formal Evidence Run, tiny-model test, reduced research result

**Formal Evidence Path**:
The complete, reproducible path whose outputs may support thesis claims and therefore preserve the required datasets, comparison arms, diagnostic boundaries, and circuit-faithful semantics.
_Avoid_: development run, smoke evaluation, best-effort evaluation

**Research Result Data**:
The model-quality, approximation-error, drift, ranking, and acceptance measurements that support the study's findings. Performance optimization must not change these values from the accepted reference result.
_Avoid_: execution timing, peak memory, artifact hash

**Execution Cost Data**:
The runtime and resource measurements that describe the cost of producing a result and are expected to change when the implementation is optimized.
_Avoid_: model-quality result, approximation result, stability outcome

**Performance Qualification**:
A repeated, warmed, paired comparison of the reference and candidate implementations that reports execution-time effect size and uncertainty. It establishes whether acceleration is reproducible but does not relax Research Result Invariance or replace the end-to-end turnaround target.
_Avoid_: fastest observed run, arbitrary percentage gate, model-quality evidence

**Performance Qualification Workload**:
A frozen, representative subset covering both Model Evaluation Suite corpora and all three evaluated LUT budgets with all-layer intervention and formal diagnostics. It uses bounded fixed samples for repeated Performance Qualification, supports timing inference only, and cannot produce or replace Research Result Data.
_Avoid_: reduced formal result, full-suite timing, research sample

**Formal Execution Configuration**:
The explicitly recorded hardware and concurrency settings under which Execution Cost Data for a Formal Evidence Run is measured.
_Avoid_: auto-detected runtime settings, research-result identity

**Formal Run Identity**:
The complete provenance that identifies one Formal Evidence Run, including code, model, datasets, numerical configuration, LUT budget, diagnostics, and Formal Execution Configuration. An interrupted run may resume only when this identity is unchanged.
_Avoid_: result-directory name, partial configuration, research outcome

**Research Result Invariance**:
The requirement that optimizing the Formal Evidence Path leave Research Result Data exactly unchanged while permitting Execution Cost Data and derived artifact hashes to be regenerated.
_Avoid_: tolerance-based result equivalence, unchanged runtime

**Formal Invariance Gate**:
The fail-closed comparison that blocks a Formal Evidence Run when any Research Result Data differs from its accepted reference.
_Avoid_: warning-only comparison, tolerance gate, stability gate

**Accepted Research Reference**:
The immutable, versioned Research Result Data snapshot against which an optimized Formal Evidence Run must pass the Formal Invariance Gate. It excludes Execution Cost Data and cannot be regenerated automatically.
_Avoid_: latest run output, performance baseline, auto-updated snapshot

**Candidate Formal Result**:
The isolated output of a new Formal Evidence Run awaiting comparison with the Accepted Research Reference. It cannot overwrite, append to, or resume inside the accepted reference's storage location.
_Avoid_: updated reference, in-place rerun, accepted result

**Deterministic Exact-Kernel Optimization**:
An evaluation optimization that preserves circuit-faithful integer outputs and Research Result Data exactly by keeping a fixed work partition and result order.
_Avoid_: approximate acceleration, tolerance-based optimization, reduced-precision execution

**Order-Sensitive Research Metric**:
A Research Result Data measurement whose stored value depends on the established floating-point accumulation order. Its reduction order is part of Research Result Invariance.
_Avoid_: order-independent count, execution-cost metric, tolerance-equivalent metric

**Witness Evaluation Record**:
The complete circuit-faithful fixed-point result needed to construct and audit a standalone SiLU witness, including the integer output and division remainder.
_Avoid_: model activation output, model-quality result

**Model Activation Value**:
The circuit-faithful FP32 value consumed by the Hermite-LUT Patched Model after the same fixed-point quotient calculation used for witness evaluation. It is not a witness or proof artifact.
_Avoid_: Witness Evaluation Record, floating-point approximation shortcut

**WikiText-2 Model Evaluation Set**:
All 2,185 non-empty, non-heading WikiText-2 raw-v1 test samples used by the existing YCRepo model comparison.
_Avoid_: 2,891-sample activation scan, WikiText training split

**LAMBADA Model Evaluation Set**:
The fixed 1,000-sample LAMBADA subset used as the second YCRepo-aligned language-model evaluation corpus.
_Avoid_: random LAMBADA sample, full LAMBADA corpus

**Observed-Range Stress Input**:
The sample-and-layer activation tensor whose observed scalar range, defined as maximum minus minimum, is widest among all candidates scanned from the Canonical Experiment Corpus. It stresses the approximation domain but is not necessarily representative or the input with maximum approximation error.
_Avoid_: typical input, worst approximation-error input

**Observed-Range LUT Domain**:
The symmetric power-of-two interval chosen after input scanning as the smallest such interval that contains the global minimum and maximum observed across the Canonical Experiment Corpus. It is derived from native model observations rather than inherited from the GELU experiment.
_Avoid_: fixed GELU range, unbounded SiLU domain

**Evaluation LUT Domain**:
The symmetric power-of-two interval used by the Hermite-LUT Patched Model, accepted only when it covers every observed gate-projection value in the Model Evaluation Suite.
_Avoid_: clamped LUT range, best-effort range

**Evaluation Domain Coverage**:
The measured share of Model Evaluation Suite gate-projection values contained in the Evaluation LUT Domain. A formal evaluation requires complete coverage with no clamping, exact-SiLU fallback, or discarded values.
_Avoid_: approximate coverage, activation accuracy

**Canonical LUT Budget**:
The number of equal Hermite intervals, and therefore Hermite parameter rows, used by the Production Proof Run. The current SiLU Engineering Port uses 32,768 to carry forward YCThesis's principal high-precision setting.
_Avoid_: universally optimal budget, automatically selected budget

**Evaluation Budget Matrix**:
The YCRepo-aligned set of Hermite-LUT configurations with 512, 8,192, and 32,768 intervals used to measure the Research Trade-off Frontier against one shared native baseline.
_Avoid_: three baselines, automatic budget search, canonical budget

**Hermite Effect Comparison**:
The fixed four-arm comparison of one Native SwiGLU Baseline with Hermite-LUT Patched Models at 512, 8,192, and 32,768 intervals, excluding other approximation families.
_Avoid_: ZKTorch comparison, activation-method benchmark

**Cross-Model Transferability**:
Evidence that the same Hermite-LUT method and Model-Quality Non-Degradation Gate remain usable when moving from GPT-2 with exact-erf GELU to LLaMA-2 with native SiLU inside SwiGLU. It does not mean that raw error magnitudes from the two models are directly comparable or that either activation is inherently better.
_Avoid_: cross-model superiority, SiLU beats GELU, architecture-independent behavior

**Architecture-Conditioned Error Propagation**:
The way a local activation-approximation error changes as it passes through the model-specific MLP structure and reaches logits or model-quality outcomes. The GPT-2 GELU MLP and LLaMA SwiGLU gated MLP provide different propagation paths, so equal local error need not produce equal Model-Level Drift.
_Avoid_: activation approximation accuracy, raw logits-RMSE comparison, proof cost

**Matched Cross-Model Evaluation**:
A controlled extension of the existing GPT-2/GELU and LLaMA-2/SiLU/SwiGLU studies that fills the missing GPT-2 model-level budgets, recomputes shared metrics with the same numerical definitions, reports normalized output-drift metrics, and compares standalone activation approximation on a shared grid. Tokenization, parameter count, depth, and native MLP structure remain model-specific and must be treated as limitations rather than controlled variables.
_Avoid_: identical-model comparison, causal activation comparison, raw historical-result comparison

**GPT-2 Baseline Sensitivity Arm**:
An auxiliary comparison between GPT-2's native tanh-approximate GELU path and the exact-erf GELU path used by YCRepo's stored formal evaluation. It measures activation-replacement drift so that this drift is not attributed to the subsequent Hermite approximation. The exact-erf path remains the primary historical baseline.
_Avoid_: Hermite approximation effect, native exact-erf GPT-2, SiLU comparison arm

**Controlled Activation-Function Comparison**:
A standalone GELU-versus-SiLU approximation experiment using the same `[-128, 128]` domain, input grid, budgets, fixed-point scales, and circuit-faithful arithmetic. It isolates approximation behavior under equal numerical resources but does not represent either model's complete inference behavior.
_Avoid_: model-quality comparison, native operating conditions, proof of activation superiority

**Native Operating-Condition Comparison**:
A practical comparison that preserves each model study's coverage-derived activation domain: `[-64, 64]` for GPT-2/GELU and `[-128, 128]` for LLaMA-2/SiLU. It measures the resources and effects required by each actual model setting but does not isolate activation-function identity.
_Avoid_: controlled function comparison, equal interval width, causal activation comparison

**Cross-Model Metric Hierarchy**:
The interpretation order for the Matched Cross-Model Evaluation. Token-weighted NLL, relative perplexity change, Top-1 agreement, Top-10 overlap, FP64 KL divergence, and LAMBADA last-word accuracy describe model behavior; paired bootstrap intervals describe uncertainty; relative L2 and cosine similarity support scale-aware cross-model propagation analysis; raw RMSE supports only within-model and within-boundary diagnosis. Normalized RMSE is not reported separately because, over the same elements, RMSE divided by reference RMS is mathematically identical to relative L2.
_Avoid_: composite score, raw-RMSE model ranking, independent NLL and perplexity evidence

**Normalized Propagation Gain**:
The ratio of a downstream boundary's relative L2 error to the corresponding local activation relative L2 error. It is a dimensionless diagnostic of architecture-conditioned attenuation or amplification, not proof that the architecture alone caused the observed change.
_Avoid_: raw RMSE ratio, causal gain, model-quality metric

**Mechanism Evidence Interpretation**:
Factorial and propagation outcomes are reported as continuous effect sizes with paired-seed confidence intervals and robustness across matching designs, budgets, and up-branch conditions. They do not use an arbitrary percentage pass/fail threshold. The Model-Quality Non-Degradation Gate remains the only model-level stability acceptance criterion.
_Avoid_: ten-percent mechanism gate, significance-only conclusion, replacing the model-quality gate

**Factorial MLP Propagation Experiment**:
A controlled `2 × 2` block-level comparison of activation identity and gating structure: ungated GELU MLP, ungated SiLU MLP, gated GELU MLP (GEGLU), and gated SiLU MLP (SwiGLU). The arms use matched inputs, dimensions, numerical settings, weight treatment, budgets, and repeated seeds so that activation effects, gating effects, and their interaction can be estimated separately. It is not a comparison of four pretrained language models.
_Avoid_: GPT-2 versus LLaMA comparison, four-model benchmark, model-quality evaluation

**Dual MLP Matching Design**:
The Factorial MLP Propagation Experiment's two complementary fairness controls. Its primary parameter-matched design reduces gated intermediate width so gated and ungated arms have approximately equal parameter counts; its width-matched sensitivity design holds intermediate activation width equal while allowing gated arms to contain the additional projection parameters. A mechanism result is considered more robust when its direction persists under both designs.
_Avoid_: single fairness definition, identical parameter count and width, model-capacity conclusion

**Gated Error-Scaling Identity**:
When the native and Hermite paths share the same up-projection value, the SwiGLU Product Error is exactly the SiLU Local Error multiplied elementwise by that up value. Consequently, product-to-local RMSE below one is a property of the error-weighted up-branch distribution in the observed run, not an unconditional property of gating.
_Avoid_: inherent SwiGLU attenuation, empirical coincidence without mechanism, full-MLP error identity

**Up-Branch Sensitivity Analysis**:
The combination of real-model per-layer up-branch statistics and controlled gated-block sweeps over up scale and its alignment with large activation-error locations. It determines the conditions under which gating attenuates or amplifies Hermite error and checks whether the aggregate LLaMA-2 ratio is consistent across layers.
_Avoid_: single aggregate ratio, unconditional attenuation claim, down-projection analysis

**Corpus-Conditioned Signed Bias**:
The possibility that small signed Hermite approximation errors interact with corpus-specific activation and token-loss distributions so aggregate NLL or perplexity moves in different directions across corpora. A negative delta is reported as directional bias, not evidence that approximation improved the pretrained model.
_Avoid_: Hermite model improvement, random-noise dismissal, activation RMSE

**Population Direction Anchor**:
The complete-corpus, all-layer, budget-specific signed change in token-weighted NLL or perplexity that a causal attribution cohort is intended to explain. It fixes the population-level observation but is not itself a layer or token mechanism.
_Avoid_: attribution-cohort estimate, causal mechanism, significance threshold

**Token/Layer Causal Attribution Matrix**:
For a fixed model, corpus sample, and Hermite budget, the matrix whose rows are transformer layers and whose columns are next-token losses, with each cell measuring the loss change assigned to switching that layer from exact activation evaluation to its matching circuit-faithful Hermite evaluation. Its layer sum must reconstruct the observed all-layer delta for every token.
_Avoid_: activation-error correlation, attention attribution, raw layer drift

**Bidirectional Ordered Layer Attribution**:
The average of two telescoping intervention paths: adding Hermite layers from input to output and adding them from output to input. Each path changes only the selected activation layers and exactly reconstructs the all-layer token-loss delta; their disagreement records order-dependent layer interaction rather than being discarded.
_Avoid_: exact Shapley value, independent single-layer effect, gradient attribution

**Causal Attribution Cohort**:
A deterministic, provenance-bound subset of corpus samples on which Token/Layer Causal Attribution is computationally feasible. Its results explain mechanisms within the selected samples and must be checked against, but never substituted for, the Population Direction Anchor.
_Avoid_: full evaluation corpus, random convenience sample, population estimate

**PTB-1000 Validation Set**:
A deterministic 1,000-text subset of the Penn Treebank test split, stored as a versioned manifest with stable order and content hash, used as the third corpus for Corpus-Conditioned Signed Bias evaluation. GPT-2 and LLaMA-2 receive the same source texts under the existing 64-token cap, while tokenizer-specific label counts remain model-specific.
_Avoid_: full Penn Treebank, random PTB sample, cross-model baseline-perplexity comparison

**Aligned Layerwise MLP Output Trace**:
Per-layer measurement of local activation error, accumulated activation drift, MLP output drift, and downstream logits drift using the same metric definitions in the GPT-2/GELU and LLaMA-2/SiLU/SwiGLU evaluators. For GPT-2 this adds the missing post-MLP-projection boundary rather than treating activation drift as MLP output drift.
_Avoid_: final-layer-only error, raw-RMSE model ranking, standalone block benchmark

**Native-Architecture Full-Model Rule**:
Full-model evaluation keeps GPT-2's pretrained GELU MLP and LLaMA-2's pretrained SiLU/SwiGLU architecture intact, changing only exact activation evaluation to its matching Hermite-LUT approximation. Counterfactual GELU-to-SwiGLU or SwiGLU-to-GELU surgery is excluded because the pretrained weights were not trained for the replacement structure.
_Avoid_: four-arm full-model experiment, architecture replacement, retraining experiment

**Matched Activation Proof-Cost Benchmark**:
A GELU-versus-SiLU standalone proof benchmark that holds the input tensor and count, `[-128, 128]` domain, fixed-point scales, budgets, packed4 layout, circuit size, and runtime measurement protocol constant while changing only activation-specific LUT contents and witnesses. It isolates whether activation identity affects proving cost rather than comparing historical runs with different input shapes.
_Avoid_: historical runtime ratio, full-model proof comparison, proof-size-only conclusion

**ZKTorch Historical Context Only**:
Existing GPT-2/exact-erf GELU ZKTorch-style SF8 results may appear in background tables to contextualize YCRepo, but the Matched Cross-Model Evaluation does not implement or claim a ZKTorch-style SiLU arm. Method-ranking claims across GELU and SiLU therefore remain out of scope.
_Avoid_: ZKTorch-style SiLU, matched method comparison, Hermite-versus-ZKTorch superiority claim

**Budget Transferability Analysis**:
Evaluation of whether the quality-versus-cost behavior of 512, 8,192, and 32,768 Hermite intervals has the same shape in GPT-2/GELU and LLaMA-2/SiLU/SwiGLU. It reports diminishing returns and use-case-specific Pareto choices rather than presuming that 8,192 or any other budget is universally optimal.
_Avoid_: universal sweet spot, precision-only ranking, proof-cost-only ranking

**Canonical Proof Layout**:
The row-packing configuration used for the Production Proof Run. The current SiLU Engineering Port uses packed4 to align with YCThesis's principal high-precision comparison.
_Avoid_: universally fastest layout, maximum packing

**Hermite-LUT SiLU Approximation**:
A piecewise cubic Hermite approximation of SiLU whose interval endpoint values and derivatives are supplied by a lookup table for verifiable evaluation.
_Avoid_: exact SiLU, SiLU replacement

**Circuit-Faithful Hermite Evaluation**:
Evaluation that applies the same input quantization, LUT parameters, integer cubic identity, quotient, and output scaling as the witness generator and Halo2 circuit before returning an FP32 model value.
_Avoid_: floating-point cubic approximation, LUT-shaped surrogate

**Native SwiGLU Baseline**:
The unmodified Native SiLU Model path in which exact SiLU gates the matching up-projection branch before the model continues. It is the reference for every paired model-level comparison.
_Avoid_: no-activation baseline, floating-point LUT baseline

**Hermite-LUT Patched Model**:
The same checkpoint and inputs as the Native SwiGLU Baseline, with only exact SiLU replaced by the Hermite-LUT SiLU Approximation in the evaluated layers.
_Avoid_: retrained model, quantized LLaMA, Hermite SwiGLU model

**All-Layer Hermite Intervention**:
The formal model comparison in which every one of the Native SiLU Model's 32 transformer layers uses the same Hermite-LUT configuration.
_Avoid_: single-layer ablation, mixed-budget model

**SiLU Local Error**:
The difference between exact SiLU and the Hermite-LUT SiLU Approximation on the same gate-projection values before SwiGLU multiplication.
_Avoid_: model drift, SwiGLU error

**Accumulated Layer Drift**:
The difference at one layer between the Hermite-LUT Patched Model and Native SwiGLU Baseline after upstream Hermite interventions have already affected the patched hidden state.
_Avoid_: SiLU Local Error, single-layer effect

**SwiGLU Product Error**:
The difference between native and patched gated products when both paths share the same up-projection values and differ only in the SiLU calculation.
_Avoid_: SiLU Local Error, full MLP error

**MLP Output Drift**:
The paired difference at a transformer layer's down-projection output after a Hermite-induced SwiGLU Product Error passes through that layer's remaining MLP computation.
_Avoid_: SwiGLU Product Error, final logits drift

**Model-Level Drift**:
The paired difference in downstream model outputs and language-model quality between the Native SwiGLU Baseline and Hermite-LUT Patched Model.
_Avoid_: approximation error, proof soundness

**Primary Model-Quality Outcomes**:
The paired changes in token-weighted NLL, perplexity, next-token ranking, and LAMBADA last-word exact-match accuracy used to state the practical effect of the Hermite-LUT Patched Model.
_Avoid_: activation error, proof result, engineering guard

**Model-Quality Non-Degradation Gate**:
The project criterion requiring signed relative perplexity change no greater than +0.1% and last-token Top-1 agreement of at least 0.99 against the native baseline on each evaluation corpus. A perplexity decrease passes the PPL component but is not interpreted as evidence that approximation improved the pretrained model.
_Avoid_: statistical equivalence, proof acceptance, engineering error guard

**Statistical Evaluation Supplement**:
Paired bootstrap confidence intervals and standard LAMBADA last-word accuracy reported alongside, but not substituted for, the Model-Quality Non-Degradation Gate.
_Avoid_: replacement acceptance gate, significance proof

**Model Evaluation Result Bundle**:
The Traditional Chinese report, machine-readable summary, comparison table, charts, per-sample records, provenance, and proof references that together support an auditable Hermite Effect Comparison.
_Avoid_: console output, single aggregate JSON, proof bundle

**Experimental Completion**:
The state in which every planned evaluation, validation, proof, and result artifact is complete and auditable, regardless of whether any Hermite configuration passes the inference-stability gate.
_Avoid_: favourable result, all budgets pass

**Research Outcome**:
The observed pass or failure of each dataset-and-budget pair against the Model-Quality Non-Degradation Gate, reported without changing the experiment to obtain a preferred result.
_Avoid_: implementation status, engineering success

**Diagnostic Drift Metrics**:
Layerwise SiLU Local Error, SwiGLU Product Error, MLP Output Drift, logits error, KL divergence, and Top-k overlap used to explain the Primary Model-Quality Outcomes.
_Avoid_: model-quality conclusion, acceptance threshold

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

**SwiGLU Model-Level Evaluation**:
Measurement of how a Hermite-induced SiLU difference changes the gated product, MLP output, and downstream language-model behavior without claiming those larger computations are proved.
_Avoid_: SwiGLU proof, full-model proof

**Standalone SiLU Proof Boundary**:
The proof scope covering the fixed-point Hermite-LUT SiLU computation but excluding the up-projection, SwiGLU multiplication, down-projection, and remaining LLaMA inference.
_Avoid_: SwiGLU proof, LLaMA proof

**Mock Constraint Check**:
A non-cryptographic Halo2 development check used to diagnose whether lookup, decomposition, interpolation, and remainder constraints are satisfied. It supports debugging but is not a proof artifact or an independent research result.
_Avoid_: proof, production verification

**SiLU Activation**:
The standalone nonlinear function applied to a native model's gate-projection values. It is the computation approximated and verified by this project.
_Avoid_: SwiGLU, gated MLP

**Gated MLP**:
The larger model block that combines a SiLU-activated gate branch with another projected branch, typically by multiplication. Its multiplication and linear projections are outside the proof boundary.
_Avoid_: SiLU Activation
