# LLaMA-2-7B / WikiText-2 native SiLU canonical experiment

This experiment evaluates the existing cubic-Hermite Halo2 activation circuit
with native pre-SiLU values from `meta-llama/Llama-2-7b-hf`.

## Canonical choices

```text
model: meta-llama/Llama-2-7b-hf
dataset: WikiText-2 raw-v1 test
samples: every non-whitespace line (2,891)
tokens: at most 16 per sample
layers scanned: all 32
hook: mlp.gate_proj output (pre-SiLU)
saved tensor: widest max-min record
activation: exact SiLU
approximation: cubic Hermite
domain: [-128, 128]
budget: 32,768
layout: packed4
```

## Important files

```text
scan.json                       all sample/layer statistics and selection
input.npy                       selected flattened FP32 tensor
input.metadata.json             tensor provenance and replay check
config.macos.json               canonical fixed-point/circuit configuration
lut.json                        generated 32,768-row SiLU LUT (Git-ignored)
witness.json                    generated 176,128-row witness (Git-ignored)
approximation_metadata.json     six error metrics and engineering guard
mock_prover_metadata.json       packed4 development-gate result
proof/                          production proof bundle (Git-ignored)
run_summary.json                final hashes, sizes, timings, and verification
```

## Measured results

```text
scan duration: 568.17 seconds
global extrema: [-64.1219253540039, 41.71479034423828]
selected sample/layer: 1490 / 30
selected tensor shape: [1, 16, 11008]
selected scalar count: 176,128
LUT rows: 32,768
packed witness rows: 44,032
MockProver k: 16
MockProver verification: succeeded
max absolute SiLU approximation error: 4.660365121589294e-7
production params/setup: 1.807 seconds
production key generation: 2.334 seconds
production proof: 10.617 seconds
prover sanity verification: 0.143 seconds
production command total: 16.621 seconds
independent verification: 0.141 seconds
production proof size: 11,680 bytes
```

The `0.01` check in `approximation_metadata.json` is only a non-research
engineering guard.

The production proof and the independent verifier both succeeded. The
verifier reported these saved-artifact hashes:

```text
params:
  d65757cb1b1f29742cebd1735cb81bd271ba9d2e9b580e89ac10aaf652014dc0
verification key:
  f3ac6aa09e8471edb9952f649f5f83e5a5e3a43586dc00e9ed2a7ee87f6aef6b
proof:
  1c73564928d65bf16b73429a3113ff740930b2cfecd55dfd3a68c0fb555ba963
public instances:
  3ba541f1c5ad1c4d305d2cbd482bda54e3901eba68b2c35f38681688b14cc661
```

`run_summary.json` is the machine-readable final record. The regenerable LUT,
witness, and `proof/` directory remain local and Git-ignored; their sizes and
hashes are retained in the summary.

## Rebuild commands

Run from the `YCThesisRepo-macos` project root.

```bash
source scripts/activate_project_cache.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

Scan:

```bash
.venv/bin/python python_pipeline/formal/collect_llama_silu_inputs.py \
  scan \
  --model meta-llama/Llama-2-7b-hf \
  --dataset-file \
    data/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw \
  --dataset-id wikitext \
  --dataset-config wikitext-2-raw-v1 \
  --split test \
  --max-length 16 \
  --device mps \
  --seed 0 \
  --output \
    canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/scan.json
```

Extract:

```bash
.venv/bin/python python_pipeline/formal/collect_llama_silu_inputs.py \
  extract \
  --scan \
    canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/scan.json \
  --output \
    canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/input.npy \
  --metadata-output \
    canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/input.metadata.json \
  --device mps
```

Derive config and generate artifacts:

```bash
.venv/bin/python python_pipeline/formal/derive_silu_experiment.py \
  --scan \
    canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/scan.json \
  --input-path \
    canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/input.npy \
  --experiment-id llama2_7b_wikitext2_silu_budget32768_packed4 \
  --output \
    canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/config.macos.json

.venv/bin/python python_pipeline/formal/gen_activation_params.py \
  --config \
    canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/config.macos.json

.venv/bin/python python_pipeline/formal/gen_witness_remainder.py \
  --config \
    canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/config.macos.json
```

Synchronize compiled constants and run the development gate:

```bash
.venv/bin/python rust_halo2/scripts/update_constants_from_config.py \
  canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/config.macos.json \
  --lib rust_halo2/src/lib.rs

cargo run --release --manifest-path rust_halo2/Cargo.toml \
  --bin mock_prover_packed4 -- \
  canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/config.macos.json \
  canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/mock_prover_metadata.json
```

Production proof and independent verification:

```bash
cargo run --release --manifest-path rust_halo2/Cargo.toml \
  --bin production_prover_packed4 -- \
  canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/config.macos.json \
  canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/proof

cargo run --release --manifest-path rust_halo2/Cargo.toml \
  --bin production_verify_packed4 -- \
  canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/config.macos.json \
  canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/proof
```
