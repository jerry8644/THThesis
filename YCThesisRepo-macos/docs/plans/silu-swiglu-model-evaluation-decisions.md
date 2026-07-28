# SiLU and SwiGLU Hermite-LUT model-evaluation decisions

Status: approved through `grill-with-docs`  
Model: `meta-llama/Llama-2-7b-hf` base checkpoint  
Purpose: extend the completed activation-level SiLU engineering port into a
YCRepo-aligned, model-level Hermite effect comparison

## 1. Research question

Measure the difference between an unmodified native LLaMA-2-7B computation
and the same model with exact SiLU replaced by a circuit-faithful
Hermite-LUT approximation in all 32 transformer layers.

The paired paths are:

```text
Native SwiGLU Baseline:
down_proj(exact_SiLU(gate_proj(x)) × up_proj(x))

Hermite-LUT Patched Model:
down_proj(Hermite_LUT_SiLU(gate_proj(x)) × up_proj(x))
```

Every checkpoint weight, tokenizer decision, input token, projection, and
non-activation operation remains shared. The only intervention is exact SiLU
versus the selected Hermite-LUT SiLU configuration.

## 2. Evaluation boundaries

One paired run records effects at four boundaries:

1. SiLU Local Error on the patched path's current gate-projection values;
2. SwiGLU Product Error after multiplication by the same up-projection branch;
3. MLP Output Drift after the down-projection;
4. Model-Level Drift in logits and language-model quality.

Per-layer output also distinguishes local approximation error from
Accumulated Layer Drift relative to the native baseline after upstream
patched layers have changed the hidden state.

The formal intervention patches all 32 transformer layers. Full-corpus
single-layer ablations are excluded; selective-layer behavior is covered by
tiny-model tests.

## 3. Model Evaluation Suite

The evaluation matches YCRepo's two-corpus structure:

| Corpus | Selection | Maximum length |
|---|---:|---:|
| WikiText-2 raw-v1 test | all 2,185 non-empty, non-heading samples | 64 tokens |
| LAMBADA | fixed 1,000-sample subset | 64 tokens |

Baseline and patched arms must consume identical ordered samples and token
IDs. The result bundle records source identity, selection rules, revisions,
hashes, sample counts, and next-token counts.

LAMBADA source data is stored under the project-local `data/` directory. No
model or dataset artifact may be silently substituted.

## 4. LUT-domain policy

Before model comparison, the complete Model Evaluation Suite is scanned for
gate-projection extrema across all 32 layers.

The evaluation:

- never clamps an out-of-domain value;
- never silently falls back to exact SiLU;
- never drops an out-of-domain value;
- requires Evaluation Domain Coverage of exactly 100%.

The existing `[-128, 128)` domain is reused only if it covers every observed
value. Otherwise the domain expands to the smallest symmetric power-of-two
interval containing the complete observed range. All affected LUT, witness,
MockProver, production-proof, and verification artifacts are then regenerated
before model-level results are reported.

## 5. Evaluation Budget Matrix

One native baseline is compared with three Hermite configurations:

| Arm | Hermite intervals | Role |
|---|---:|---|
| Native baseline | none | exact-SiLU reference |
| Hermite-512 | 512 | direct alignment with YCRepo's main model evaluation |
| Hermite-8192 | 8,192 | intermediate quality/cost point |
| Hermite-32768 | 32,768 | existing high-precision canonical point |

All arms share the final Evaluation LUT Domain, model, tokenizer, corpora,
precision, filtering, layer coverage, and output metrics. Other approximation
families, including ZKTorch-style direct lookup, are outside this comparison.

## 6. Numerical semantics

The Native SwiGLU Baseline uses FP32 model weights and computation with the
model's exact native SiLU.

Every patched activation uses Circuit-Faithful Hermite Evaluation:

1. fixed-point input rounding from the experiment config;
2. the configured LUT row and offset;
3. the same integer cubic Hermite identity;
4. the same quotient and remainder semantics;
5. the same output scale as witness generation and the Halo2 circuit;
6. conversion of the resulting circuit output back to FP32 before SwiGLU
   multiplication.

A faster ordinary floating-point cubic surrogate is not an acceptable
replacement. The batched evaluator must cross-check bit-exact outputs against
the scalar Python witness path and Rust circuit cases for every budget.

## 7. Metrics

### Domain coverage

- observed global and per-layer extrema;
- in-domain and out-of-domain counts;
- affected samples and layers;
- final domain and coverage ratio.

### SiLU and SwiGLU

For SiLU Local Error and SwiGLU Product Error, report per-layer and aggregate:

- count;
- mean, median, and maximum absolute error;
- RMSE;
- P95, P99, and P99.9;
- relative L2 error;
- cosine similarity.

The SwiGLU report also records how multiplication by the up-projection branch
changes error magnitude.

### MLP and model output

- per-layer MLP output mean, maximum, and RMSE drift;
- logits mean, maximum, and RMSE drift;
- mean, maximum, and last-token KL divergence;
- Top-10 overlap;
- last-token Top-1 agreement;
- token-weighted baseline and patched NLL;
- token-weighted baseline and patched perplexity;
- absolute and relative NLL/perplexity changes;
- standard LAMBADA last-word exact-match accuracy.

### Reproducibility and cost

- model, tokenizer, dataset revision and SHA-256 metadata;
- seed, device, precision, sample count, and next-token count;
- baseline and patched execution time and peak memory;
- LUT, config, witness, proof, and verification hashes;
- proof time, verification time, proof size, and circuit sizing.

## 8. Model-quality non-degradation interpretation

Each dataset-and-budget result uses two model-quality stability criteria:

1. signed relative perplexity change is no greater than `+0.1%`;
2. last-token Top-1 agreement is at least `0.99`.

Passing both permits the description that the approximation caused no
obvious inference degradation under the fixed evaluation setting. A
perplexity decrease passes the first criterion but is not evidence that the
approximation improved the pretrained model. Passing is not a proof of model
equivalence.

Mean and last-token KL divergence and Top-k overlap remain diagnostic metrics.
Paired bootstrap 95% confidence intervals and standard LAMBADA last-word
accuracy are statistical supplements; they do not replace the gate.

The report exposes measured values, uncertainty, and the non-dominated
quality/proof-cost frontier. It does not declare one budget universally best.

## 9. Proof boundary

Each Hermite budget receives a Mock Constraint Check, Production Proof Run,
and independent verification for standalone Hermite-LUT SiLU.

SwiGLU multiplication, up- and down-projections, and full LLaMA inference are
evaluated but not proved. Results must use the term “SwiGLU Model-Level
Evaluation,” never “SwiGLU proof.”

## 10. Result bundle

The formal result bundle contains:

```text
results/llama_silu_swiglu_eval/
├── report.zh-TW.md
├── summary.json
├── comparison.csv
├── charts/
├── wikitext2/
│   ├── baseline.jsonl
│   ├── budget512.jsonl
│   ├── budget8192.jsonl
│   └── budget32768.jsonl
└── lambada1000/
    ├── baseline.jsonl
    ├── budget512.jsonl
    ├── budget8192.jsonl
    └── budget32768.jsonl
```

The Traditional Chinese Markdown report directly answers the effect on SiLU,
SwiGLU, and model quality. JSON preserves complete aggregate results and
provenance, CSV supports thesis tables, charts visualize layerwise and
quality/cost relationships, and JSONL preserves resumable per-sample records.

Regenerable large caches stay inside the project directory but remain
Git-ignored. Reports, summaries, comparison tables, charts, and necessary
provenance are committed.

## 11. Completion and outcome

Experimental Completion requires:

- evaluator tests and cross-language fixed-point checks pass;
- both corpora and all evaluation inputs have stable provenance;
- Evaluation Domain Coverage is 100%;
- all three Hermite configurations and artifacts are complete;
- all three MockProver, production-proof, and independent-verification runs
  succeed;
- baseline and three patched arms finish on both corpora;
- reports and machine-readable artifacts validate against their recorded
  hashes.

Research Outcome is separate. A budget that misses either YCRepo stability
criterion is still a valid completed result and must be reported as measured.
The experiment must not be hidden, modified, or rerun merely to obtain a
preferred pass.

## 12. Explicit exclusions

- ZKTorch-style or other competing SiLU approximations;
- full-corpus single-layer ablation matrix;
- proof of SwiGLU multiplication, projections, or full LLaMA;
- model retraining or fine-tuning;
- non-FP32 baseline model execution;
- clamp, fallback, or sample deletion for domain violations;
- equivalence or universal-superiority claims.
