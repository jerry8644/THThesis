# YCRepo-aligned SiLU and SwiGLU Hermite-LUT model evaluation

## Problem Statement

The existing SiLU engineering port establishes that a high-precision
Hermite-LUT approximation can represent one native LLaMA-2 activation tensor,
satisfy the packed Halo2 constraints, and produce a verifiable proof. It does
not show what happens to the native model when exact SiLU is replaced in every
layer, how the local error changes the full SwiGLU product, or whether the
result affects language-model quality.

The user needs a reproducible comparison, aligned with YCRepo's GPT-2
evaluation method, that directly measures a Native SwiGLU Baseline against
three circuit-faithful Hermite-LUT Patched Models and reports both successful
and unsuccessful outcomes without conflating model evaluation with proof
scope.

## Solution

Build a resumable LLaMA-2-7B evaluation workflow that first proves complete
LUT-domain coverage, then evaluates one exact native baseline and Hermite-LUT
interventions at 512, 8,192, and 32,768 intervals on the complete WikiText-2
evaluation set and a fixed 1,000-sample LAMBADA set.

The workflow will reproduce the fixed-point computation verified by the
existing circuit, patch all 32 transformer layers, measure drift at the SiLU,
SwiGLU product, MLP output, and model-output boundaries, and apply YCRepo's
perplexity and Top-1 stability criteria. It will add paired confidence
intervals and standard LAMBADA accuracy as supplements.

Each Hermite configuration will have regenerated, validated, and independently
verified standalone-SiLU proof artifacts. A Traditional Chinese report,
machine-readable summaries, thesis-ready comparison data, charts, per-sample
records, provenance, timings, memory measurements, and artifact hashes will
form one auditable Model Evaluation Result Bundle.

## User Stories

1. As a thesis researcher, I want to compare exact native SiLU with
   Hermite-LUT SiLU in the same LLaMA checkpoint, so that weight or model
   changes cannot explain the observed difference.
2. As a thesis researcher, I want the intervention applied to all 32
   transformer layers, so that the result describes the complete model path
   used in inference.
3. As a thesis researcher, I want exact and patched arms to receive identical
   ordered token IDs, so that every reported delta is paired.
4. As a thesis researcher, I want to measure SiLU Local Error, so that I can
   isolate approximation error before gating.
5. As a thesis researcher, I want to measure SwiGLU Product Error, so that I
   can see how the up-projection branch amplifies or attenuates SiLU error.
6. As a thesis researcher, I want to measure MLP Output Drift, so that I can
   see the error after the down-projection.
7. As a thesis researcher, I want to measure final logits and language-model
   quality, so that I can determine the practical effect of the intervention.
8. As a thesis researcher, I want local error separated from Accumulated Layer
   Drift, so that upstream propagation is not mistaken for one layer's local
   approximation quality.
9. As a thesis researcher, I want the complete filtered WikiText-2 test
   evaluation, so that the result aligns with YCRepo's primary corpus.
10. As a thesis researcher, I want a fixed 1,000-sample LAMBADA evaluation,
    so that the result aligns with YCRepo's second corpus.
11. As a thesis researcher, I want both datasets capped at 64 tokens using
    stable selection rules, so that the run is reproducible and directly
    comparable in shape to YCRepo.
12. As a thesis researcher, I want model, tokenizer, dataset, and sample
    provenance recorded, so that another researcher can reconstruct the exact
    inputs.
13. As a thesis researcher, I want the full evaluation suite scanned before
    patching, so that the LUT domain is based on every value the formal model
    comparison will use.
14. As a thesis researcher, I want out-of-domain inputs to fail instead of
    being clamped, dropped, or evaluated with exact SiLU, so that the measured
    computation remains circuit-verifiable.
15. As a thesis researcher, I want an insufficient domain expanded to the
    smallest symmetric power-of-two interval, so that coverage is complete
    without unnecessary range growth.
16. As a thesis researcher, I want 512-, 8,192-, and 32,768-interval Hermite
    configurations, so that I can observe the quality/proof-cost trade-off.
17. As a thesis researcher, I want all budgets to share one final domain and
    evaluation protocol, so that budget is the only experimental variable.
18. As a thesis researcher, I want the patched evaluator to reproduce circuit
    input rounding and integer Hermite output exactly, so that model results
    describe the computation actually proved by Halo2.
19. As a thesis researcher, I want batched Hermite outputs cross-checked
    against scalar witness generation and Rust cases, so that optimization
    cannot silently change semantics.
20. As a thesis researcher, I want the native model path to remain FP32, so
    that model quantization does not become a confounder.
21. As a thesis researcher, I want token-weighted NLL and perplexity for every
    arm, so that language-model quality uses all valid next-token labels.
22. As a thesis researcher, I want relative perplexity change and last-token
    Top-1 agreement, so that every result can be judged by the model-quality
    non-degradation gate.
23. As a thesis researcher, I want KL divergence and Top-10 overlap, so that
    distribution and ranking drift remain visible even when the primary gate
    passes.
24. As a thesis researcher, I want standard LAMBADA last-word accuracy, so
    that the second corpus includes a task-level metric as well as baseline
    agreement.
25. As a thesis researcher, I want paired bootstrap confidence intervals, so
    that the uncertainty around model-quality deltas is visible.
26. As a thesis researcher, I want runtime, peak memory, proof time,
    verification time, and artifact sizes, so that quality can be considered
    alongside engineering and proving cost.
27. As a thesis researcher, I want every budget checked by MockProver and a
    separately launched production verifier, so that proof completion is not
    inferred from model quality.
28. As a thesis researcher, I want proof claims explicitly limited to
    standalone SiLU, so that model-level SwiGLU measurements are not presented
    as a SwiGLU proof.
29. As a thesis researcher, I want per-sample records written incrementally,
    so that a long run can resume after interruption without repeating
    completed work.
30. As a thesis researcher, I want duplicate or mismatched resume records
    rejected, so that resumed output remains trustworthy.
31. As a thesis researcher, I want a Traditional Chinese report, so that I can
    understand and reuse the findings in the thesis.
32. As a thesis researcher, I want a comparison table and charts, so that the
    results can be transferred into the thesis without manually reconstructing
    the analysis.
33. As a thesis researcher, I want a machine-readable summary and hashes, so
    that the human report can be checked against source artifacts.
34. As a thesis researcher, I want each dataset-and-budget pair marked as
    passing or failing the model-quality gate, so that no result is hidden behind
    an overall average.
35. As a thesis researcher, I want an unfavorable budget result preserved, so
    that Experimental Completion does not depend on obtaining a preferred
    Research Outcome.
36. As a thesis researcher, I want the non-dominated quality/proof-cost
    frontier identified without declaring a universal winner, so that the
    conclusion remains scoped to the fixed evaluation suite.

## Implementation Decisions

- Use the pretrained base LLaMA-2-7B checkpoint already designated as the
  Canonical Activation-Input Model.
- Use one Native SwiGLU Baseline and three all-layer Hermite interventions at
  512, 8,192, and 32,768 intervals.
- Preserve one paired input manifest per corpus and require all arms to match
  its ordered sample identities and token IDs.
- Use the existing WikiText-2 filtering rule for model evaluation and a fixed,
  revisioned 1,000-sample LAMBADA selection.
- Scan the union of formal evaluation inputs before creating configs and
  require complete Evaluation Domain Coverage.
- Reuse the existing canonical domain only when it covers the full evaluation
  suite; otherwise derive the smallest containing symmetric power-of-two
  domain and regenerate every budget.
- Treat clamping, exact-SiLU fallback, and sample deletion as errors.
- Keep baseline model execution FP32.
- Put fixed-point rounding, LUT lookup, integer Hermite quotient, remainder,
  and output scaling behind one circuit-faithful batched evaluator interface.
- Require batched evaluator outputs to match the scalar witness path and Rust
  reference cases exactly for every budget.
- Patch exact SiLU only; keep weights, projections, normalization, attention,
  tokenizer, and all other model operations unchanged.
- Record local exact-versus-Hermite values on the patched path and accumulated
  patched-versus-baseline drift as distinct measurements.
- Stream per-sample output to resumable records with a schema version,
  experiment identity, arm identity, input identity, and integrity checks.
- Reject resume data produced by a different model, tokenizer, dataset,
  configuration, domain, budget, precision, or metric schema.
- Compute aggregate metrics from per-sample records rather than maintaining a
  second independent calculation path.
- Apply the model-quality non-degradation gate independently to every dataset
  and budget: signed relative perplexity change no greater than +0.1%, and
  last-token Top-1 agreement at least 0.99.
- Treat a perplexity decrease as passing the PPL component without claiming
  that approximation improved the pretrained model.
- Treat paired confidence intervals and standard LAMBADA accuracy as
  supplements rather than replacement acceptance criteria.
- Generate one standalone-SiLU MockProver result, production proof, and
  independent verification result for every budget.
- Do not claim that SwiGLU multiplication, projections, or full-model
  inference are proved.
- Keep regenerable caches and large proof internals project-local and ignored,
  while retaining reports, summaries, comparison tables, charts, and required
  provenance.
- Do not add other approximation families or a full single-layer ablation
  matrix.
- Treat gate failure as a Research Outcome, not an implementation failure.

## Testing Decisions

- Test external behavior rather than private hook or storage implementation.
- Use two public seams.
- The first seam is the circuit-faithful batched Hermite evaluator. For all
  three budgets, public tests compare outputs with the existing scalar witness
  computation and Rust-aligned reference cases, including negative inputs,
  interval boundaries, the upper-exclusive domain edge, rounding ties,
  quotient behavior, and remainder behavior.
- The second seam is the complete evaluation command. Black-box subprocess
  tests use a tiny local LLaMA model, a deterministic small corpus, and small
  configs to verify baseline and all-layer patched runs, the four measurement
  boundaries, strict domain rejection, resumability, aggregate generation,
  stability-gate classification, report generation, provenance, and hashes.
- Reuse the existing local tiny-LLaMA construction pattern and activation
  artifact tests as prior art.
- Reuse the existing packed-circuit MockProver and independent-verifier
  commands for proof acceptance rather than adding a third public seam.
- Include failure tests for corrupted LUT rows, incompatible resume records,
  duplicate samples, incomplete arms, missing proof artifacts, hash mismatch,
  non-finite metrics, and out-of-domain values.
- Run focused evaluator and CLI tests during development, Python compile and
  formatting checks regularly, Rust tests after proof/config changes, and the
  complete Python and Rust suites before completion.
- Validate the final result bundle from disk after all processes exit.

## Out of Scope

- ZKTorch-style or other competing SiLU approximation methods.
- Full-corpus single-layer ablations.
- Proof of up-projection, SwiGLU multiplication, down-projection, attention,
  or full LLaMA inference.
- Model retraining, fine-tuning, calibration training, or weight changes.
- Reduced-precision or quantized baseline model execution.
- Silent out-of-domain clamping, fallback, or sample deletion.
- Alternative models, chat checkpoints, or additional corpora.
- Universal superiority, model equivalence, or statistical-significance
  claims.
- Changing a measured result in order to pass the stability gate.

## Further Notes

- YCRepo's original model-stability comparison used exact-erf GELU as the
  shared GPT-2 baseline, Hermite budget 512 for the principal model run,
  complete filtered WikiText-2 and fixed LAMBADA 1,000 inputs, a 64-token cap,
  token-weighted perplexity, and last-token Top-1 agreement.
- The new comparison changes the model and native activation but retains the
  paired intervention and reporting logic.
- Existing activation-level SiLU results remain valid and become one input to
  this broader experiment; they are not rewritten as model-level evidence.
- An implementation may optimize batching, native execution, storage, and
  resume behavior only when circuit-faithful output and paired evaluation
  semantics remain unchanged.
