# SiLU activation-level engineering port implementation plan

Status: approved for implementation planning  
Scope owner: `CONTEXT.md` and ADR 0001–0014  
Completion boundary: standalone activation-level pipeline only

## 1. Outcome

Adapt the existing GELU-oriented Hermite-LUT/Halo2 pipeline to SiLU while
preserving the existing GELU experiments. The completed path must:

1. capture native SiLU inputs from `meta-llama/Llama-2-7b-hf`;
2. scan the WikiText-2 raw-v1 test split at 16 tokens across all 32
   transformer layers;
3. derive one symmetric power-of-two LUT domain from the global observed
   minimum and maximum;
4. select the sample/layer tensor with the widest observed `max - min`;
5. generate a 32,768-interval cubic Hermite LUT from exact SiLU and its exact
   derivative;
6. generate a witness and report activation approximation error;
7. create and independently verify a packed4 Halo2 production proof; and
8. retain the complete reproducibility and cost artifacts.

This plan does not include LLaMA model-level evaluation, SwiGLU multiplication,
full-model proof, C4, alternative approximation families, or superiority
claims.

## 2. Existing architecture and the intended seam

### Existing data flow

```text
GPT-2/WikiText input scan
        |
        v
selected activation tensor (.npy)
        |
        +--------------------------+
        |                          |
        v                          v
gen_gelu_params.py          exact GELU output
        |                          |
        v                          v
      lut.json ------> gen_witness_remainder.py
                              |
                              v
                         witness.json
                              |
                              v
             packed4 production prover
                              |
                              v
             independent packed4 verifier
```

The Halo2 packed circuit checks LUT membership, fixed-point input
decomposition, the cubic Hermite identity, remainder bounds, and public
input/output consistency. It does not evaluate the GELU formula. Therefore
SiLU belongs behind the Python activation interface; it does not require a
second SiLU-specific circuit.

### Module boundaries

| Module | Interface | Implementation hidden behind it |
|---|---|---|
| Activation specification | canonical activation ID, scalar/array value, scalar/array derivative | exact SiLU, exact-erf GELU, tanh-approx GELU |
| Native input capture | `scan` and deterministic `extract` commands producing a stable JSON/NumPy schema | Hugging Face LLaMA hooks, WikiText-2 filtering, tokenization, device handling |
| Hermite artifact generation | config in; LUT, witness, and error metadata out | fixed-point quantization, interval construction, cubic interpolation, remainder calculation |
| Proof runner | config, LUT, witness, layout in; proof bundle out | Halo2 packed4 setup/keygen/prove |
| Independent verifier | proof bundle in; verification metadata out | Halo2 proof verification without access to the private witness |

The activation specification is the principal **Seam**. It is a deep
**Module**: callers only select an activation ID and evaluate its value or
derivative; aliases, formulas, NumPy/scalar handling, and validation remain
local to its **Implementation**. Both LUT and witness generation must use this
same **Interface**, eliminating the current duplicated GELU formulas.

LLaMA capture is an **Adapter** at the model boundary. Its output schema, not
the Hugging Face layer layout, is the interface consumed by the rest of the
pipeline. This provides **Locality**: a future model hook change does not
propagate into LUT, witness, or proof code.

No generic “all transformer models” framework is required. The concrete
GPT-2 and LLaMA capture paths are enough to justify a shared artifact schema,
but not a larger hypothetical model abstraction.

## 3. File-level change map

### Phase A — Make activation identity a single source of truth

Add:

- `python_pipeline/formal/activation_spec.py`
  - `resolve_activation(name, config) -> ActivationSpec`
  - `ActivationSpec.id`
  - `ActivationSpec.value_scalar(x)`
  - `ActivationSpec.derivative_scalar(x)`
  - `ActivationSpec.value_array(values)`
  - supported IDs: `silu`, `gelu_erf`, `gelu_tanh`
  - SiLU definition: `x * sigmoid(x)`
  - SiLU derivative: `sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x))`
  - use a numerically stable sigmoid implementation for large positive and
    negative values.

Add:

- `python_pipeline/formal/gen_activation_params.py`
  - generic replacement for LUT generation;
  - imports `activation_spec`;
  - preserves the current LUT JSON schema expected by Rust.

Modify:

- `python_pipeline/formal/gen_gelu_params.py`
  - reduce to a backward-compatible wrapper around
    `gen_activation_params.py`;
  - retain existing GELU CLI aliases so old experiment instructions still
    run.
- `python_pipeline/formal/gen_witness_remainder.py`
  - remove its duplicated activation resolver and GELU formulas;
  - import `activation_spec`;
  - compute exact expected output from the chosen activation when a separate
    expected-output file is absent;
  - report `max`, `mean`, `median`, `p95`, `p99`, and `rmse` absolute error;
  - retain `max_abs_error < 0.01` as an engineering warning/guard only.

Add tests:

- `python_pipeline/tests/test_activation_spec.py`
  - known SiLU values at zero and symmetric positive/negative test points;
  - analytic derivative against central finite differences;
  - scalar and NumPy array paths agree;
  - invalid activation IDs fail clearly;
  - legacy GELU aliases resolve to the same existing definitions.
- `python_pipeline/tests/test_hermite_artifacts.py`
  - a small SiLU config generates the expected row count and endpoints;
  - LUT and witness generators use the same target activation;
  - error metadata contains all required metrics;
  - one deliberately corrupted row is detectable by validation.

Acceptance gate:

```bash
python -m unittest discover -s python_pipeline/tests -p 'test_*.py'
```

Old GELU generation must still produce schema-compatible artifacts. No
canonical LLaMA execution is needed for this gate.

### Phase B — Add native LLaMA SiLU input capture

Add:

- `python_pipeline/formal/collect_llama_silu_inputs.py`
  - `scan` subcommand:
    - loads only the locally cached
      `meta-llama/Llama-2-7b-hf` checkpoint;
    - uses FP32 weights and execution;
    - reads the same WikiText-2 source used by the existing YCRepo experiment:
      `wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw`;
    - preserves file order and treats each non-whitespace line as one sample,
      matching the existing GPT-2 scan;
    - tokenizes each usable sample with `max_length=16`;
    - hooks each block's `mlp.gate_proj` output, which is the input to SiLU;
    - scans all 32 layers for every usable sample;
    - records per sample/layer minimum, maximum, and range;
    - records the global minimum and maximum across the entire scan;
    - records the widest-range sample/layer with deterministic tie-breaking;
    - emits `scan.json`.
  - `extract` subcommand:
    - reads `scan.json`;
    - replays the recorded sample deterministically;
    - captures the recorded layer's gate-projection tensor;
    - saves flattened float32 values to `input.npy`;
    - saves provenance and tensor shape to `input.metadata.json`;
    - confirms that the replayed min/max match the scan record within an
      explicit float tolerance.
  - supported devices: `cpu` and `mps`; selected device is metadata, not a
    semantic difference in the artifact contract.
  - refuses a remote download during a canonical run (`local_files_only`).

The scan schema must include:

- exact model ID and resolved checkpoint revision/commit when available;
- model config hash or serialized-config SHA-256;
- tokenizer ID/revision;
- dataset ID/configuration (`wikitext`, `wikitext-2-raw-v1`), test split,
  local file SHA-256, and filtered sample index;
- filtering and tokenization rules, token IDs, attention mask, and effective
  token count;
- layer index and hook location;
- original tensor shape, flattened count, and saved dtype;
- global minimum/maximum and widest-range selection record;
- Python, PyTorch, Transformers, Datasets, NumPy, OS, device, and seed
  information.

Do not commit model weights, Hugging Face tokens, or cache paths. A missing
checkpoint/access grant is a prerequisite failure, not permission to switch
models silently.

Add tests:

- `python_pipeline/tests/test_llama_silu_capture.py`
  - instantiate a tiny random `LlamaForCausalLM` from a local
    `LlamaConfig`—no network and no official weights;
  - verify the hook captures `gate_proj` outputs before SiLU;
  - verify all configured layers are visited;
  - verify widest-range and global-extrema aggregation;
  - verify deterministic tie-breaking and output schema;
  - verify extraction preserves float32 and tensor shape metadata.

Acceptance gate:

```bash
python -m unittest discover -s python_pipeline/tests -p 'test_*.py'
python python_pipeline/formal/collect_llama_silu_inputs.py --help
```

The tiny random model is only an adapter test. It must not be described or
stored as the canonical experiment.

### Phase C — Generalize config and derive fixed-point parameters

Add:

- `python_pipeline/formal/zk_activation_config.py`
  - generic config loader and validator;
  - validates activation identity, approximation kind, budget, symmetric
    power-of-two domain, scale consistency, and artifact paths.
- `python_pipeline/formal/derive_silu_experiment.py`
  - reads `scan.json`;
  - chooses the smallest `R = 2^n` satisfying
    `[-R, R]` contains both global extrema;
  - emits the canonical config for budget `B = 32768` and packed layout `4`;
  - writes the derivation, not just the resulting constants, to metadata.

Modify:

- `python_pipeline/formal/zk_gelu_config.py`
  - preserve as a compatibility re-export where current callers depend on it.
- `scripts/new_canonical_experiment.py`
  - accept the generic activation ID;
  - accept or consume scan-derived range;
  - stop hardcoding `activation: gelu`;
  - generate macOS commands as well as preserving useful existing
    Windows/WSL compatibility;
  - point new experiments to `gen_activation_params.py`.

For the canonical symmetric interval `[-R, R]`, width `W = 2R`, and budget
`B = 32768`, preserve the current exact-integer construction:

```text
scale_in    = B^2 / W
scale_step  = B
scale_coeff = B^2
bias        = R * scale_in = B^2 / 2
step_size   = W / B
```

The generator must reject a domain for which these values are not integral or
do not fit the Rust witness types. With `B = 2^15`, `scale_step^4 = 2^60`,
which fits the current unsigned 64-bit remainder field, but this must be tested
rather than assumed.

Add tests:

- `python_pipeline/tests/test_experiment_config.py`
  - domain rounding for asymmetric observed extrema;
  - exact containment at a power-of-two boundary;
  - the scale equations above;
  - 64-bit bounds;
  - malformed/inconsistent configs are rejected;
  - legacy GELU configs still load.

Acceptance gate:

```bash
python -m unittest discover -s python_pipeline/tests -p 'test_*.py'
```

### Phase D — Keep one generic Halo2 circuit and preserve compatibility

Modify, only where necessary:

- `rust_halo2/src/lib.rs`
  - introduce the generic name `ZkActivationConfig`;
  - keep `ZkGeluConfig` as a type alias during this port;
  - deserialize and validate the activation and approximation metadata;
  - keep the existing constants/config consistency check.
- `rust_halo2/src/circuits/full_circuit_packed2.rs`
  - rename GELU-only internal selector terminology to activation/Hermite
    terminology if the change remains mechanical;
  - do not alter the arithmetic constraints.
- `rust_halo2/scripts/update_constants_from_config.py`
  - accept the generic SiLU config and verify all required constants before
    editing Rust constants.
- `rust_halo2/src/bin/production_prover_packed4.rs`
- `rust_halo2/src/bin/production_verify_packed4.rs`
  - use activation-neutral log text;
  - retain the current proof bundle and independent verification behavior.

Do not rename the Cargo package or every historical binary in this phase.
`zk_gelu` is a compatibility surface used by existing commands; a repository
wide rename would increase risk without changing the SiLU proof. New code and
new documentation must not claim that the generic Hermite circuit itself is
GELU-specific.

Add Rust tests:

- load a small generated SiLU LUT/witness fixture into packed4 and pass
  `MockProver`;
- reject a changed public output;
- reject a changed Hermite remainder or LUT parameter;
- validate that config constants match the compiled constants;
- retain existing GELU tests.

Acceptance gates:

```bash
cargo fmt --check --manifest-path rust_halo2/Cargo.toml
cargo test --release --manifest-path rust_halo2/Cargo.toml
```

MockProver is a development gate here, not the final proof result.

### Phase E — Run and archive the canonical SiLU experiment

Create after the scan determines the range and selected tensor:

```text
canonical_experiments/
  llama2_7b_wikitext2_silu_budget32768_packed4/
    README.md
    scan.json
    input.npy
    input.metadata.json
    config.macos.json
    lut.json
    witness.json
    approximation_metadata.json
    run_summary.json
    proofs/
      params.bin
      vk.bin
      proof.bin
      public_instances.json
      proof_metadata.json
      verify_metadata.json
```

Recommended execution order:

1. preflight local checkpoint access and record dependency versions;
2. run the full WikiText-2/all-layer scan;
3. extract and validate the widest-range tensor;
4. derive the symmetric power-of-two domain and fixed-point config;
5. generate the exact-SiLU Hermite LUT;
6. generate the witness and error report;
7. run Python validation tests and the engineering error guard;
8. synchronize Rust constants from the config and review the diff;
9. run the packed4 MockProver development check;
10. run the packed4 production prover;
11. run the independent packed4 verifier as a separate process;
12. write `run_summary.json` and verify the bundle is self-consistent.

For a full selected tensor of shape approximately `[1, 16, 11008]`, the
expected scalar count is 176,128. Packed4 needs approximately 44,032 witness
rows. Against a 32,768-row LUT/range table, the preflight estimate is `k = 16`
after safety rows. These are estimates; the prover's recorded
`actual_rows`, `required_rows`, and chosen `k` are authoritative.

The proof run must record:

- settings and all derived scale/domain values;
- input source, selection record, tensor count, shape, and hashes;
- LUT/witness/config hashes;
- all six approximation error metrics;
- engineering guard result, clearly labelled non-research;
- layout, `k`, LUT rows, witness rows, actual/required circuit rows;
- setup/params, key generation, proof, sanity verification, independent
  verification, and total timings;
- proof, parameter, verification-key, and public-instance sizes;
- independent verifier success and its input artifact hashes.

Large generated artifacts may be excluded from Git if repository policy
requires it, but the README, config, metadata, hashes, and exact regeneration
commands must remain. Decide the storage policy before the production run so a
successful proof is not accidentally discarded.

Production acceptance gates:

```bash
cargo run --release --manifest-path rust_halo2/Cargo.toml \
  --bin production_prover_packed4 -- \
  <config-path> <proof-output-dir>

cargo run --release --manifest-path rust_halo2/Cargo.toml \
  --bin production_verify_packed4 -- \
  <config-path> <proof-output-dir>
```

The current binaries take the config path and proof-output directory as the
first and second positional arguments, respectively. Update the experiment
README if that interface changes during implementation.

## 4. Completion checklist

The SiLU engineering port is complete only when all items below are true:

- [ ] exact SiLU and its derivative are the sole target used by both LUT and
  witness generation;
- [ ] legacy GELU artifact generation still works through compatibility
  entry points;
- [ ] the official base LLaMA-2-7B checkpoint is the recorded native input
  source;
- [ ] the canonical input is FP32 and comes from the native pre-SiLU
  gate-projection location;
- [ ] every non-whitespace line of WikiText-2 raw-v1 `wiki.test.raw` and all
  32 layers were included in the recorded scan;
- [ ] the LUT domain contains the scan's global minimum and maximum and is the
  smallest valid symmetric power-of-two interval;
- [ ] the canonical tensor is the deterministic widest-range sample/layer;
- [ ] budget is exactly 32,768 and layout is exactly packed4;
- [ ] max, mean, median, P95, P99, and RMSE error are reported against exact
  SiLU;
- [ ] the 0.01 maximum-error check is labelled only as an engineering guard;
- [ ] Python and Rust tests pass;
- [ ] packed4 production proving succeeds;
- [ ] a separate packed4 verifier process succeeds from the saved proof
  bundle;
- [ ] config, source, inputs, hashes, circuit rows, timings, and proof sizes
  are retained in the canonical experiment;
- [ ] generic Hermite code and new documentation are not mislabelled as GELU;
- [ ] no model-level LLaMA evaluation is required to close this work.

## 5. Stop and review conditions

Pause implementation and review the relevant ADR instead of silently changing
the design if any of these occur:

- the official checkpoint is unavailable locally;
- WikiText-2 version/fingerprint cannot be made reproducible;
- `gate_proj` is not the actual pre-SiLU tensor for the loaded model class;
- the observed domain makes the fixed-point scale equations non-integral or
  exceeds current integer bounds;
- the full tensor cannot fit packed4 at a feasible `k`;
- production proof artifacts cannot be verified by the independent verifier;
- satisfying the request would require model-level LLaMA inference or gated
  multiplication.

These are decision points, not permission to substitute another model,
dataset, precision, budget, layout, or completion boundary.
