# Matched GPT-2/GELU and LLaMA-2/SiLU/SwiGLU Hermite Study

## Problem Statement

The user has a completed YCRepo-aligned LLaMA-2/SiLU/SwiGLU Hermite-LUT
evaluation and historical GPT-2/GELU results, but the two result families
cannot yet support a fair cross-model analysis.

The historical GPT-2 formal model run covers only the 512-interval Hermite
budget, uses exact-erf GELU rather than GPT-2's native tanh-approximate GELU,
does not expose the same per-layer MLP Output Drift boundary, and calculates
some distribution metrics with an older numerical definition. Historical
GELU and SiLU proof runs also use different input shapes and domains. Raw
perplexity and logits RMSE from the two checkpoints therefore cannot be
treated as matched comparisons.

The user needs one reproducible, protocol-driven study that fills these gaps,
keeps each pretrained model's native architecture intact, isolates activation
identity where a controlled comparison is possible, and explains rather than
overclaims the unusual observations already present in the data. In
particular, the study must investigate the LLaMA-2 SwiGLU product-to-local
error ratio, corpus-dependent signed perplexity changes, and diminishing
returns across Hermite budgets.

The completed study must make favorable and unfavorable outcomes equally
auditable. It must distinguish model-quality outcomes, model-behavior
stability, cross-model propagation diagnostics, within-model diagnostics,
proof cost, and statistical uncertainty. It must not turn an observed
correlation into a universal claim about GELU, SiLU, ordinary MLPs, or
SwiGLU.

## Solution

Provide one versioned Matched Cross-Model Evaluation protocol and one
protocol-driven study runner. The runner exposes resumable stages for
preparation, controlled activation evaluation, full-model evaluation,
layerwise tracing, factorial MLP analysis, up-branch sensitivity, matched
proof-cost benchmarking, aggregation, and report generation. Every stage
emits versioned machine-readable artifacts with provenance and hashes, and
the final stage produces a Traditional Chinese report and reproducible
charts.

The full-model comparison will preserve GPT-2's pretrained GELU MLP and
LLaMA-2's pretrained SiLU/SwiGLU architecture. GPT-2's exact-erf GELU path
will remain the historical Hermite baseline, while a separate native
tanh-GELU sensitivity arm will measure baseline-replacement drift. Both
models will evaluate Hermite budgets 512, 8,192, and 32,768 over aligned
WikiText-2, LAMBADA-1000, and PTB-1000 source-text manifests.

The study will align per-layer local activation error, accumulated activation
drift, MLP Output Drift, and logits drift. LLaMA-2 will additionally retain
the SwiGLU Product Error boundary and record the up-branch statistics needed
to explain when gated multiplication attenuates or amplifies local Hermite
error.

A standalone Controlled Activation-Function Comparison will use one shared
domain, deterministic input grid, budgets, fixed-point scales, and
circuit-faithful arithmetic for exact-erf GELU and SiLU. A separate
Factorial MLP Propagation Experiment will compare GELU MLP, SiLU MLP, GEGLU,
and SwiGLU under both parameter-matched and width-matched designs. A Matched
Activation Proof-Cost Benchmark will hold proof shape and runtime protocol
constant while changing only activation-specific LUT and witness values.

The result bundle will apply the Model-Quality Non-Degradation Gate only to
model-level stability. Mechanism outcomes will be reported as continuous
effect sizes with confidence intervals and robustness checks, without an
arbitrary percentage pass/fail threshold.

## User Stories

1. As a thesis researcher, I want one versioned study protocol, so that every stage evaluates the same approved experiment.
2. As a study operator, I want one public runner with selectable resumable stages, so that long model and proof work can continue without duplicating completed stages.
3. As a reproducibility reviewer, I want every stage to record protocol identity, source revisions, hashes, precision, environment, and runtime metadata, so that results can be reconstructed.
4. As a result consumer, I want one final result bundle, so that model, mechanism, and proof evidence are not scattered across unrelated console logs.
5. As a thesis reader, I want the final report in Traditional Chinese, so that the experiment and its limitations are understandable.
6. As a chart reviewer, I want every chart generated from machine-readable artifacts, so that visual claims can be independently rebuilt.
7. As a GPT-2 reviewer, I want exact-erf GELU explicitly identified as the historical Hermite baseline, so that it is not misrepresented as GPT-2's native activation.
8. As a GPT-2 reviewer, I want a native tanh-GELU sensitivity arm, so that activation-replacement drift is separated from Hermite approximation drift.
9. As a GPT-2 reviewer, I want 512-, 8,192-, and 32,768-interval all-layer Hermite arms, so that the historical budget gap is filled.
10. As a LLaMA-2 reviewer, I want the native SiLU/SwiGLU path retained as the baseline, so that the study measures approximation rather than activation replacement.
11. As a LLaMA-2 reviewer, I want the existing three Hermite budgets retained, so that new and existing results stay comparable.
12. As a model reviewer, I want FP32 model execution, so that model quantization does not become a new confounder.
13. As a model reviewer, I want each Hermite intervention applied to every transformer layer, so that the comparison reflects accumulated all-layer drift.
14. As a model reviewer, I want GPT-2 and LLaMA-2 to retain their pretrained native MLP structures, so that untrained architecture surgery does not dominate the result.
15. As a dataset reviewer, I want GPT-2 and LLaMA-2 to receive the same source texts, so that corpus content is aligned even though tokenization remains model-specific.
16. As a dataset reviewer, I want the complete established WikiText-2 evaluation manifest preserved, so that the study remains YCRepo-aligned.
17. As a dataset reviewer, I want the fixed LAMBADA-1000 manifest preserved, so that language-model stability and last-word task accuracy are both visible.
18. As a dataset reviewer, I want a deterministic PTB-1000 manifest, so that corpus-conditioned signed bias is checked on a third text domain.
19. As a reproducibility reviewer, I want dataset revision, original index, text hash, selection seed, order, and manifest hash recorded, so that PTB-1000 can be regenerated.
20. As a model evaluator, I want token-weighted NLL, so that every valid next-token label contributes correctly.
21. As a model evaluator, I want relative perplexity change, so that every model is compared against its own baseline.
22. As a model evaluator, I want paired bootstrap confidence intervals, so that uncertainty around small model-quality changes is visible.
23. As a behavior reviewer, I want last-token Top-1 agreement, so that changes to the model's preferred continuation are visible.
24. As a behavior reviewer, I want all-position Top-10 overlap, so that broader ranking drift remains visible when Top-1 is unchanged.
25. As a behavior reviewer, I want KL divergence computed through an explicit FP64 path, so that old and new evaluations use one stable numerical definition.
26. As a task reviewer, I want standard LAMBADA last-word exact-match accuracy, so that agreement with baseline is not mistaken for correctness.
27. As a metric reviewer, I want relative L2 and cosine similarity at tensor boundaries, so that scale-aware cross-model drift can be compared.
28. As a metric reviewer, I want raw RMSE and absolute-error percentiles retained for within-model diagnosis, so that the location and magnitude of error remain inspectable.
29. As a metric reviewer, I want raw logits RMSE excluded from cross-model ranking, so that different output scales are not treated as architecture robustness.
30. As a metric reviewer, I want normalized RMSE omitted as a duplicate of relative L2 over the same elements, so that repeated formulas are not mistaken for independent evidence.
31. As a GPT-2 mechanism reviewer, I want each layer's local GELU error, accumulated activation drift, post-projection MLP Output Drift, and downstream logits drift, so that GPT-2 matches the LLaMA-2 diagnostic depth.
32. As a LLaMA-2 mechanism reviewer, I want each layer's SiLU Local Error, Accumulated Layer Drift, SwiGLU Product Error, MLP Output Drift, and logits drift retained, so that the complete gated propagation path remains visible.
33. As a propagation reviewer, I want reference RMS and normalized propagation gain at each comparable boundary, so that attenuation and amplification are dimensionless.
34. As a propagation reviewer, I want per-layer counts and aggregation rules recorded, so that large layers or samples cannot be weighted accidentally.
35. As a controlled-experiment reviewer, I want exact-erf GELU and SiLU evaluated on one shared domain and input grid, so that function identity is isolated from native operating conditions.
36. As a numerical reviewer, I want identical budgets, fixed-point scales, and circuit-faithful arithmetic in the controlled activation comparison, so that interval width and rounding are not hidden confounders.
37. As a numerical reviewer, I want total error decomposed into floating interpolation error and fixed-point/rounding error, so that differences between activations can be explained.
38. As a numerical reviewer, I want signed error and error-by-input-location outputs, so that aggregate RMSE does not hide directional bias or localized curvature effects.
39. As a mechanism reviewer, I want GELU MLP, SiLU MLP, GEGLU, and SwiGLU compared in one factorial design, so that activation, gating, and their interaction are separated.
40. As a fairness reviewer, I want a parameter-matched factorial design, so that gated arms do not receive an unacknowledged parameter advantage.
41. As a fairness reviewer, I want a width-matched sensitivity design, so that conclusions are checked without changing the number of intermediate activations.
42. As a statistical reviewer, I want paired deterministic seeds and complete seed-level records, so that factorial contrasts are reproducible.
43. As a statistical reviewer, I want exact effect sizes and paired confidence intervals rather than a ten-percent mechanism gate, so that small but stable effects remain visible.
44. As a robustness reviewer, I want the factorial result checked across budgets and input scales, so that one numerical regime does not define the conclusion.
45. As an up-branch reviewer, I want the identity `product error = local activation error × shared up value` verified, so that instrumentation semantics are checked directly.
46. As an up-branch reviewer, I want per-layer up RMS, percentiles, sign distribution, and error-weighted magnitude, so that the observed product/local ratio can be explained.
47. As an up-branch reviewer, I want controlled up-scale sweeps, so that the conditions for attenuation and amplification are explicit.
48. As an up-branch reviewer, I want shuffled and deliberately aligned error/up positions, so that scale effects are separated from distributional alignment.
49. As a corpus-bias reviewer, I want each sample's signed ΔNLL retained, so that aggregate sign is not attributed to a few unobserved samples.
50. As a corpus-bias reviewer, I want positive, negative, median, trimmed-mean, sequence-length, and baseline-difficulty analyses, so that corpus effects can be characterized.
51. As a corpus-bias reviewer, I want signed and absolute activation-error relationships reported separately, so that magnitude and direction are not conflated.
52. As a research-integrity reviewer, I want exploratory token and layer analyses labelled and corrected for multiple comparisons, so that only favorable correlations are not selected.
53. As a proof reviewer, I want GELU and SiLU proving compared with the same input tensor, input count, domain, scales, budgets, layout, circuit size, and build, so that activation identity is isolated.
54. As a proof reviewer, I want cold and repeated warm runtime records, so that startup cost and stable runtime are both visible.
55. As a proof reviewer, I want GELU and SiLU runs interleaved, so that temperature and background-load order effects are reduced.
56. As a proof reviewer, I want LUT generation, witness generation, key generation, proving, verification, memory, and artifact sizes reported separately, so that cost differences can be located.
57. As an independent verifier, I want every matched proof bundle verified through the existing production boundary, so that benchmark timing does not replace correctness.
58. As a budget reviewer, I want model quality, propagation, approximation, proving, memory, and artifact costs joined by budget, so that a Pareto frontier can be calculated.
59. As a deployment reviewer, I want the smallest budget that passes model stability identified, so that cost-sensitive use has a clear option.
60. As a numerical reviewer, I want the highest-fidelity budget identified separately, so that numerical precision is not conflated with model stability.
61. As a thesis reviewer, I want marginal improvement from 512 to 8,192 and from 8,192 to 32,768 reported, so that diminishing returns are explicit.
62. As a thesis reviewer, I want budget recommendations tied to use cases rather than one universal winner, so that the study does not overgeneralize.
63. As a scope reviewer, I want existing GPT-2 ZKTorch-style results shown only as historical context, so that the absence of a matched SiLU arm is clear.
64. As a scope reviewer, I want no new ZKTorch-style SiLU implementation, so that this study remains focused on Hermite transferability.
65. As an operator, I want domain coverage checked before every model run, so that clamping, fallback, and discarded values cannot contaminate the result.
66. As an operator, I want resume identity to reject mismatched model, tokenizer, manifest, protocol, config, LUT, precision, or metric schema, so that partial runs cannot be mixed.
67. As an artifact reviewer, I want every aggregate rebuilt from per-sample, per-seed, or per-run records, so that there is one statistical source of truth.
68. As an artifact reviewer, I want finite-number and schema validation before report generation, so that corrupt records cannot silently enter charts.
69. As a research owner, I want gate failure preserved as a result, so that implementation cannot tune the experiment until it passes.
70. As a research owner, I want experiment completion independent from favorable results, so that a negative finding still completes the study.
71. As a test maintainer, I want the protocol-driven runner exercised with tiny local fixtures and no network, so that the highest public seam is covered quickly.
72. As a test maintainer, I want scalar/batched Hermite parity and hand-calculated metric cases retained, so that performance changes cannot silently alter semantics.
73. As a test maintainer, I want exact arms produce zero drift and perfect agreement, so that every metric path has a physical sanity check.
74. As a test maintainer, I want the existing production proof-matrix seam reused, so that the new runner does not create a second proof implementation.
75. As a maintainer, I want the complete Python suite and Rust release tests green, so that the matched study does not regress the completed SiLU port.
76. As a code reviewer, I want a final repository-level review after all tickets, so that standards, correctness, and scope are checked before commit.

## Implementation Decisions

- The principal public Seam is a protocol-driven Matched Cross-Model Evaluation runner. It accepts a versioned protocol, supports selectable resumable stages, and emits a versioned result root. Stage internals remain behind that interface.
- The runner stages are preparation, controlled activation comparison, full-model evaluation, layerwise tracing, factorial MLP propagation, up-branch sensitivity, matched proof-cost benchmarking, aggregation, and final report generation.
- Existing evaluator, artifact, metric, and proof modules are extended and composed rather than copied into a parallel pipeline.
- The protocol identity covers checkpoint and tokenizer revisions, manifests, precision, sequence limits, domains, budgets, LUTs, metrics, layer boundaries, factorial settings, proof settings, and artifact schema versions.
- Resume data is accepted only when every identity field matches. A mismatch fails before any records are merged.
- Full-model execution follows the Native-Architecture Full-Model Rule. GPT-2 retains its pretrained GELU MLP and LLaMA-2 retains its pretrained SiLU/SwiGLU MLP.
- GPT-2 exact-erf GELU is the primary historical Hermite baseline. Native tanh-GELU is a separate baseline-sensitivity arm and is never folded into Hermite approximation drift.
- Full-model budgets are 512, 8,192, and 32,768 for both checkpoints.
- Full-model corpora are the established WikiText-2 and LAMBADA-1000 manifests plus a deterministic PTB-1000 test manifest. Source texts align across models; tokenizer-specific labels remain model-specific.
- Full-model model precision is FP32 and the maximum sequence length remains 64.
- KL divergence uses explicit FP64 log-softmax for every newly generated result.
- The Cross-Model Metric Hierarchy is authoritative: model-quality and behavior metrics lead, relative L2 and cosine support cross-model propagation analysis, and raw RMSE remains within-model diagnosis.
- The only model-level pass/fail criterion is the Model-Quality Non-Degradation Gate: signed relative perplexity change no greater than +0.1% and last-token Top-1 agreement at least 0.99.
- A perplexity decrease passes the PPL component but does not support a claim that approximation improved the pretrained model.
- NLL and perplexity are treated as one quality signal in two representations. Normalized RMSE is not duplicated because it equals relative L2 over the same elements.
- GPT-2 adds a post-MLP-projection boundary before residual addition. LLaMA-2 retains local SiLU, accumulated SiLU, SwiGLU product, and MLP output boundaries.
- Every comparable tensor boundary records count, absolute-error summaries, reference RMS, raw RMSE, relative L2, and cosine similarity. Normalized propagation gain is derived from relative L2.
- The Controlled Activation-Function Comparison uses exact-erf GELU and SiLU over a shared `[-128, 128]` domain, deterministic shared grid, budgets, fixed-point scales, and circuit-faithful arithmetic.
- Controlled activation results decompose floating interpolation error, fixed-point/rounding error, and total circuit-faithful error.
- The Factorial MLP Propagation Experiment has four arms: ungated GELU, ungated SiLU, gated GELU, and gated SiLU.
- The primary factorial design matches approximate parameter count by using hidden width 768, ungated intermediate width 3,072, and gated intermediate width 2,048.
- The sensitivity factorial design holds intermediate width at 3,072 for all arms while retaining the gated arms' additional projection.
- Factorial execution uses 30 fixed paired seeds, at least 512 synthetic inputs per seed, variance-preserving weights, a standard Gaussian primary input, and 0.5× and 2× input-scale sensitivity.
- Factorial outcomes report activation, gating, interaction, and matching-design effects with paired seed-level confidence intervals. They do not use an arbitrary mechanism gate.
- The Gated Error-Scaling Identity is checked directly before any up-branch interpretation.
- Up-Branch Sensitivity Analysis records real LLaMA-2 per-layer up statistics and runs controlled 0.25×, 0.5×, 1×, 2×, and 4× up-scale conditions plus shuffled and error-aligned positions.
- Corpus-Conditioned Signed Bias uses per-sample ΔNLL, paired bootstrap ΔPPL, predeclared corpus interactions, and explicitly exploratory layer/token analyses with multiple-comparison control.
- The Matched Activation Proof-Cost Benchmark holds input tensor and count, domain, fixed-point scales, budget, packed4 layout, circuit size, build, and measurement protocol constant while changing activation LUT and witness values.
- Proof timing records one cold run and five warm repetitions per activation and budget, with interleaved GELU/SiLU ordering and all raw values retained.
- The existing production proof-matrix and independent-verification behavior remain authoritative. The study runner orchestrates and validates those artifacts rather than reimplementing proof semantics.
- Budget Transferability Analysis joins quality, approximation, propagation, proof, memory, and artifact costs. It reports Pareto choices and marginal gains by use case without declaring a universal budget.
- Existing GPT-2 ZKTorch-style SF8 results may appear only as historical context. No ZKTorch-style SiLU arm or cross-activation method ranking is added.
- The final result bundle contains protocol and provenance, manifests, controlled activation results, per-model/per-corpus records, aligned layerwise data, factorial seed records, up-branch results, proof repetitions, budget frontier, charts, machine-readable summary, and Traditional Chinese report.
- Experimental completion means every planned arm produced a valid artifact or an auditable failure record. Passing the stability gate is not required for completion.

## Testing Decisions

- Good tests assert external behavior at the highest available Seam. They do not depend on private helper names, hook call order, temporary filenames, or implementation-specific tensor chunking.
- The primary acceptance Seam is the protocol-driven runner. A tiny local protocol runs without network access and produces a complete fixture result bundle through the same public stage contract used by production.
- Existing tiny local GPT-2/LLaMA fixtures and subprocess CLI tests are prior art for model evaluation. They are extended to cover the shared metric schema, resume identity, aligned layer boundaries, and baseline-sensitivity behavior.
- Metric unit tests use hand-calculated tensors to cover RMSE, reference RMS, relative L2, cosine bounds, FP64 KL, Top-1, Top-10, token weighting, and paired aggregation.
- A property test establishes that RMSE divided by reference RMS equals relative L2 over the same elements.
- Exact-versus-exact fixture arms produce zero error, KL zero, Top-1 agreement one, Top-10 overlap one, relative L2 zero, and cosine similarity one.
- Controlled activation tests enter through protocol and artifact outputs. They cover shared-grid identity, domain coverage, interval budgets, error decomposition, signed error, finite values, and deterministic hashes.
- GPT-2 layerwise tests enter through the evaluator artifact contract and verify the new post-MLP-projection boundary for every configured layer.
- LLaMA-2 up-branch tests verify the Gated Error-Scaling Identity and the expected scaling under controlled up multipliers.
- Factorial tests enter through a small fixed protocol and verify the four arms, both matching designs, deterministic paired seeds, contrasts, and seed-level records.
- Corpus tests verify deterministic PTB-1000 selection, stable order and hash, source-text alignment, and model-specific token-count reporting.
- Signed-bias tests use synthetic per-sample records with known positive and negative effects to verify proportions, summaries, correlations, bootstrap inputs, and exploratory labels.
- Proof benchmark tests reuse the existing proof-matrix boundary. Fast tests validate orchestration, identity, interleaving, repetition aggregation, and independent-verifier metadata; production acceptance uses real proof artifacts.
- Result-bundle tests reject missing arms, duplicate identities, non-finite metrics, inconsistent counts, stale hashes, mixed protocols, or charts without source data.
- Resume tests prove that an exact identity resumes without duplicate work and that any model, tokenizer, manifest, domain, budget, LUT, precision, metric, layer-boundary, or protocol mismatch fails.
- Existing Python regression tests and Rust formatting/release tests remain acceptance requirements.
- The full Python suite and relevant Rust release tests run after all tickets. A code-review pass checks repository standards and implementation correctness before commit.

## Out of Scope

- Training or retraining GPT-2, LLaMA-2, or the four factorial MLP variants.
- Replacing GPT-2's pretrained MLP with SwiGLU.
- Replacing LLaMA-2's pretrained SwiGLU with a GELU MLP.
- A causal claim that one full pretrained architecture is universally more robust than another.
- A direct ranking of GPT-2 and LLaMA-2 baseline perplexity.
- Cross-model ranking by raw activation, MLP, or logits RMSE.
- A claim that negative ΔPPL means Hermite improved the pretrained model.
- A universal claim that SwiGLU always attenuates approximation error.
- A universal 512-, 8,192-, or 32,768-budget recommendation.
- A ZKTorch-style SiLU implementation.
- A matched Hermite-versus-ZKTorch method comparison on SiLU.
- Proof of SwiGLU multiplication, an MLP block, attention, a complete transformer layer, or full-model inference.
- A new activation-specific Halo2 circuit.
- Changing the gate thresholds in response to observed outcomes; correcting
  the degradation direction under ADR 0036 is required.
- Hiding failed arms, excluding inconvenient samples, clamping out-of-domain values, or falling back to exact activation.

## Further Notes

- The detailed Traditional Chinese research plan remains the source for result interpretation, expected artifacts, chart inventory, and allowed thesis claims.
- Existing GPT-2 and LLaMA-2 artifacts may be reused only when their identity and metric schema satisfy the new protocol. Missing normalized, layerwise, up-branch, or FP64 metrics require a new run rather than inference from incompatible aggregates.
- The observed LLaMA-2 product/local ratio of approximately 0.45–0.48 is a hypothesis source, not a mechanism acceptance threshold and not evidence that SwiGLU is 55% better than a GELU MLP.
- The study distinguishes Controlled Activation-Function Comparison, Native Operating-Condition Comparison, Matched Cross-Model Evaluation, and Matched Activation Proof-Cost Benchmark. Their conclusions must not be merged.
- ZKTorch historical rows must be visibly labelled unmatched background context.
- If proof cost differs under matched shape, first investigate witness distribution, serialization, table loading, constraint occupancy, and measurement noise before attributing the difference to activation complexity.
- If factorial attenuation does not reproduce outside real LLaMA-2, the correct result is that the observed ratio is checkpoint/distribution-conditioned.
- If PTB-1000 does not reproduce a sign flip, the correct result is a narrower corpus-conditioned conclusion, not a changed corpus selection.
- The runner's tiny-fixture acceptance test proves orchestration and artifact behavior; production model and proof runs remain required to populate the final research result.
