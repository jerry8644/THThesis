# SiLU engineering port development notes

These notes explain Issues #2–#8 for a reader who is new to Python, LLaMA,
Hermite interpolation, and Halo2. Each issue starts with file locations and a
reading order before explaining code or mathematics.

Project root:

```text
/Users/jerry/Desktop/THThesis/YCThesisRepo-macos
```

## Issue #2 — Use one Activation Specification to generate SiLU artifacts

### 1. Where is the code?

```text
YCThesisRepo-macos/
├── python_pipeline/
│   ├── formal/
│   │   ├── activation_spec.py          new shared activation formulas
│   │   ├── gen_activation_params.py    new generic LUT generator
│   │   ├── gen_gelu_params.py          legacy GELU-compatible wrapper
│   │   └── gen_witness_remainder.py    generic witness/error generator
│   └── tests/
│       ├── test_activation_spec.py
│       └── test_hermite_artifacts.py
```

Start reading here:

1. `python_pipeline/formal/activation_spec.py`
2. `python_pipeline/formal/gen_activation_params.py`
3. `python_pipeline/formal/gen_witness_remainder.py`
4. `python_pipeline/tests/test_activation_spec.py`
5. `python_pipeline/tests/test_hermite_artifacts.py`

### 2. What problem did this issue solve?

Before this issue, the LUT generator and witness generator each carried their
own GELU formulas:

```text
gen_gelu_params.py          gen_witness_remainder.py
└── private GELU formula    └── another private GELU formula
```

That duplication is dangerous for the SiLU port. One file could generate a
SiLU LUT while another still compares its result with GELU.

After this issue, both commands resolve the same object:

```text
activation name/config
         │
         ▼
resolve_activation()
         │
         ▼
ActivationSpec
├── value_scalar()
├── derivative_scalar()
├── value_array()
└── derivative_array()
         │
         ├── gen_activation_params.py
         └── gen_witness_remainder.py
```

### 3. Important code to locate

In `activation_spec.py`, find:

- `class ActivationSpec`: the common interface.
- `class SiluActivationSpec`: exact `x * sigmoid(x)` and its derivative.
- `class ExactErfGeluActivationSpec`: the legacy exact-erf GELU behavior.
- `class TanhGeluActivationSpec`: the legacy tanh-approximation behavior.
- `resolve_activation`: converts CLI/config names into one specification.

In `gen_activation_params.py`, find:

- `generate_lut`: generates all Hermite endpoint values and slopes.
- `validate_lut`: independently regenerates expected rows and rejects a
  corrupt artifact.

In `gen_witness_remainder.py`, find:

- `get_witness_for_input`: converts one float input into one circuit witness.
- `build_error_metadata`: records max, mean, median, P95, P99, and RMSE.
- `main`: loads artifacts, validates them, writes witness and metadata.

### 4. Data entering and leaving each command

```text
gen_activation_params.py
input:  config.json + activation identity
output: lut.json

gen_witness_remainder.py
input:  config.json + lut.json + input.npy
output: witness.json + approximation_metadata.json
```

The `0.01` result is stored under `engineering_error_guard` and explicitly
labelled `non-research engineering guard`. It is not a proof constraint or a
research accuracy claim.

### 5. Backward compatibility

`gen_gelu_params.py` still accepts the historical `--activation erf` and
`--activation tanh` commands. It is now a thin wrapper around the generic
generator, so old experiments keep the same LUT row schema without owning a
second copy of the formulas.

### 6. Tests and what they mean

Run:

```bash
.venv/bin/python -m unittest \
  python_pipeline.tests.test_activation_spec \
  python_pipeline.tests.test_hermite_artifacts -v
```

Observed result during development:

```text
Ran 19 tests
OK
```

The tests establish:

- exact SiLU values at negative, zero, and positive inputs;
- stable behavior for a very negative input;
- scalar and multidimensional NumPy paths;
- analytic derivative agreement with central finite differences;
- legacy GELU alias compatibility;
- generic LUT endpoint and row-count behavior;
- shared SiLU target in LUT and witness generation;
- all six error metrics and the engineering-only guard label;
- detection of a deliberately corrupted LUT row.

### 7. Development problems encountered

The partial implementation already had the core SiLU formulas and most unit
tests. The missing work was at the artifact boundary:

- multidimensional arrays did not preserve their shape;
- the legacy GELU command still owned duplicate formulas;
- witness generation still owned duplicate GELU formulas;
- no shared LUT validation caught corrupted rows;
- the engineering guard was not structurally labelled as non-research.

Those gaps were completed without changing the Rust LUT JSON field names.

### 8. Three things to remember

1. `ActivationSpec` is the only source of activation formulas.
2. LUT generation and witness/error generation resolve the same target.
3. The error guard warns about a broken port; the six metrics describe the
   observed approximation quality.

## Issue #3 — Deterministically capture local LLaMA pre-SiLU tensors

### 1. Where is the code?

```text
YCThesisRepo-macos/
├── python_pipeline/
│   ├── formal/
│   │   └── collect_llama_silu_inputs.py
│   └── tests/
│       └── test_llama_silu_capture.py
```

Start reading here:

1. `python_pipeline/formal/collect_llama_silu_inputs.py`
2. Find `run_scan`.
3. Find `select_widest_record`.
4. Find `run_extract`.
5. Open `python_pipeline/tests/test_llama_silu_capture.py`.

### 2. What problem did this issue solve?

SiLU is used inside LLaMA's gated MLP. The value entering SiLU is the output
of each layer's `gate_proj`. The port needs real values from that exact
location, not values copied from the older GPT-2/GELU experiment.

```text
WikiText line
    │
    ▼
LLaMA tokenizer
    │ token IDs + attention mask
    ▼
LLaMA transformer layer
    │
    ▼
mlp.gate_proj output  ◀── hook captures here
    │
    ▼
SiLU                  ◀── proof does not capture after this point
```

A hook is a function that PyTorch calls automatically when a selected module
finishes. Here it records the `gate_proj` output before LLaMA applies SiLU.

### 3. The two commands

`scan` examines every usable text line and every configured layer:

```bash
.venv/bin/python python_pipeline/formal/collect_llama_silu_inputs.py \
  scan \
  --model meta-llama/Llama-2-7b-hf \
  --dataset-file <wiki.test.raw> \
  --max-length 16 \
  --device mps \
  --output scan.json
```

`extract` replays only the selected sample and saves its selected-layer tensor:

```bash
.venv/bin/python python_pipeline/formal/collect_llama_silu_inputs.py \
  extract \
  --scan scan.json \
  --output input.npy \
  --metadata-output input.metadata.json \
  --device mps
```

### 4. What scan records

For every `(sample, layer)` pair:

```text
minimum
maximum
range = maximum - minimum
tensor shape
flattened scalar count
dtype
hook location
```

The global minimum and maximum are calculated across all records. The selected
record has the largest range. If two records have the same range, the lower
filtered sample index wins; if those also match, the lower layer index wins.
This makes repeated runs choose the same tensor.

### 5. Why scan and extract are separate

Keeping all tensors from all samples and all layers would waste storage. Scan
stores only statistics. Extract then replays one sample and saves one complete
tensor.

```text
scan.json
├── all small min/max/range records
├── global extrema
└── selected sample/layer
          │
          ▼
extract replays selection
          │
          ├── input.npy
          └── input.metadata.json
```

Before saving, extract checks that dataset SHA-256, token IDs, attention mask,
source line, minimum, and maximum still agree with the scan.

### 6. Reproducibility metadata

`scan.json` records:

- requested model and tokenizer identity;
- resolved revision when Hugging Face provides it;
- serialized model-config SHA-256;
- dataset identity, configuration, split, file SHA-256, and filtering rule;
- original source line and filtered sample indices;
- token IDs, attention mask, and effective token count;
- Python, PyTorch, Transformers, Datasets, NumPy, OS, device, and seed;
- the exact pre-SiLU hook description.

Model weights and authentication tokens are never copied into the scan JSON.
Model loading always uses `local_files_only=True`.

### 7. Tests and what they mean

Run:

```bash
.venv/bin/python -m unittest \
  python_pipeline.tests.test_llama_silu_capture -v
```

Observed result during development:

```text
Ran 4 tests
OK
```

The tests build a tiny random LLaMA entirely on the local machine. They prove:

- the hook observes `gate_proj` output before SiLU;
- every configured layer is visited for every usable sample;
- per-record and global extrema are correct;
- widest-range ties are deterministic;
- the schema contains token, tensor, model, dataset, and environment data;
- extract saves flattened float32 while retaining the original shape;
- replayed extrema match the scan.

The tiny model is only an adapter test. It is not the canonical experiment.

### 8. Development problems encountered

The starting implementation could scan one sample and record layer min/max,
but it did not have:

- a stable artifact schema;
- global extrema or range values;
- deterministic selection;
- source-line/token/environment provenance;
- dataset integrity checking;
- the `extract` command.

The completed adapter adds those behaviors without allowing a network model
download.

### 9. Three things to remember

1. The hook captures `gate_proj` output immediately before SiLU.
2. Scan keeps statistics; extract saves only the chosen complete tensor.
3. Dataset hashes, tokenization, tie-breaking, and replay checks make the
   selection reproducible.

## Issue #4 — Derive one safe fixed-point configuration from the scan

### 1. Where is the code?

```text
YCThesisRepo-macos/
├── python_pipeline/
│   ├── formal/
│   │   ├── derive_silu_experiment.py   scan → canonical SiLU config
│   │   ├── zk_activation_config.py     generic loader and validator
│   │   └── zk_gelu_config.py           old import-name compatibility
│   └── tests/
│       └── test_experiment_config.py
└── scripts/
    └── new_canonical_experiment.py     creates an experiment directory
```

Start reading here:

1. `python_pipeline/formal/derive_silu_experiment.py`
2. Find `smallest_symmetric_power_of_two`.
3. Find `build_silu_config`.
4. Open `python_pipeline/formal/zk_activation_config.py`.
5. Find `validate_activation_config`.
6. Open `python_pipeline/tests/test_experiment_config.py`.

### 2. What problem did this issue solve?

The scan contains observed floating-point values, but the circuit needs one
unambiguous integer encoding. Choosing the range and scales by hand could
produce a configuration that excludes an observed value or overflows Rust's
64-bit intermediate arithmetic.

```text
scan.json global minimum/maximum
              │
              ▼
smallest symmetric power-of-two domain [-R, R]
              │
              ▼
fixed budget B = 32768 and layout = packed4
              │
              ▼
derive all integer scales from equations
              │
              ▼
validate config and write config.json
```

For example, observed extrema `[-33.25, 65.0]` produce `R = 128`, so the
domain is `[-128, 128]`. An exact boundary such as `-64` keeps `R = 64`; it
does not expand unnecessarily to 128.

### 3. The equations in the code

Let `B = 32768`, `R` be the symmetric radius, and `W = 2R`:

```text
scale_in    = B² / W
scale_step  = B
scale_coeff = B²
bias        = R × scale_in
step_size   = scale_step / scale_in
```

These are not independent knobs. `build_silu_config` derives all of them, and
`validate_activation_config` recalculates them. A changed or hand-edited field
is rejected instead of silently becoming a different experiment.

The validator also checks:

- activation names agree;
- approximation is `cubic_hermite`;
- the domain is symmetric and its radius is a power of two;
- budget and input range produce an exact integer number of rows;
- layout is `packed4`;
- required artifact paths exist as non-empty config values;
- integer fields fit unsigned 64-bit values;
- `scale_step^4` does not exceed the unsigned 64-bit arithmetic bound.

### 4. Commands and generated files

Derive only the config:

```bash
.venv/bin/python python_pipeline/formal/derive_silu_experiment.py \
  --scan canonical_experiments/llama2_silu/scan.json \
  --input-path canonical_experiments/llama2_silu/input.npy \
  --experiment-id llama2_silu \
  --output canonical_experiments/llama2_silu/config.json
```

Or create the experiment config files and README:

```bash
.venv/bin/python scripts/new_canonical_experiment.py \
  --experiment-id llama2_silu \
  --activation silu \
  --scan canonical_experiments/llama2_silu/scan.json \
  --input-path canonical_experiments/llama2_silu/input.npy
```

The second command writes the same normalized settings to `config.json`,
`config.windows.json`, and `config.wsl.json`. Its README shows macOS/Linux and
Windows artifact-generation commands.

### 5. Backward compatibility

Old Python files still import `load_zk_gelu_config`. That name now re-exports
the generic `load_zk_activation_config`, so there is one loader. It accepts the
UTF-8 BOM found in historical config files, normalizes legacy `erf` to
`gelu_erf`, and infers their missing `budget` and `layout`.

### 6. Tests and what they mean

Run:

```bash
.venv/bin/python -m unittest \
  python_pipeline.tests.test_experiment_config -v
```

Observed result during development:

```text
Ran 7 tests
OK
```

The tests cover asymmetric rounding, exact power-of-two boundaries, every
scale equation, overflow rejection, malformed fields, missing artifact paths,
BOM handling, and loading a real historical GELU config.

After Issue #4, the complete Python suite reported:

```text
Ran 30 tests
OK
```

### 7. Development problems encountered

The old experiment creator let the caller choose range and scale powers
independently. It was GELU-specific, only documented Windows commands, and
did not validate whether the values described one internally consistent
experiment.

The first rewritten script also exposed a Python import-path problem: running
`python scripts/new_canonical_experiment.py` puts `scripts/`, not the project
root, at the front of Python's module search path. The script now locates its
own project root before importing the shared derivation code.

### 8. Three things to remember

1. The scan chooses `R`; the fixed equations choose every scale.
2. A config is validated on load, so malformed settings fail early.
3. `zk_gelu_config.py` is now only a compatibility name, not a second loader.

## Issue #5 — Make the packed4 Rust circuit activation-neutral

### 1. Where is the code?

```text
YCThesisRepo-macos/rust_halo2/
├── src/
│   ├── lib.rs
│   ├── circuits/
│   │   └── full_circuit_packed2.rs
│   └── bin/
│       ├── production_prover_packed4.rs
│       └── production_verify_packed4.rs
├── scripts/
│   └── update_constants_from_config.py
└── tests/
    └── activation_packed4.rs
```

The filename `full_circuit_packed2.rs` is historical. It contains the generic
const-parameterized packed circuit and the packed2, packed4, packed8, and
packed16 type aliases.

Start reading here:

1. `rust_halo2/src/lib.rs`
2. Find `ZkActivationConfig` and its `validate` method.
3. Open `rust_halo2/src/circuits/full_circuit_packed2.rs`.
4. Find `FullCircuitPacked` and then its `Circuit` implementation.
5. Open `rust_halo2/tests/activation_packed4.rs`.

### 2. What problem did this issue solve?

The circuit arithmetic has always implemented cubic Hermite interpolation,
but names and logs described it as GELU-only. Rust also accepted a JSON config
only when four fields matched compiled constants, without checking which
activation or approximation the artifacts claimed to represent.

The new boundary is:

```text
config.json
    │
    ▼
ZkActivationConfig::validate()
├── activation identity is coherent
├── approximation is cubic_hermite
├── layout/slot metadata is packed4
├── scale_step^4 fits u64
└── JSON constants match compiled circuit constants
    │
    ▼
same Hermite constraints
    │
    ▼
packed4 MockProver / production prover / independent verifier
```

`ZkGeluConfig` remains a type alias. The Cargo package also remains `zk_gelu`.
They are compatibility surfaces; they no longer define what activation the
generic circuit proves.

### 3. Why Rust still has compiled constants

Halo2's `configure` function builds the constraint system before it has a
runtime circuit instance. Values such as `SCALE_STEP` and `BIAS` therefore
remain compiled constants inside the gates.

The safe workflow is explicit:

```text
canonical config
       │
       ▼
update_constants_from_config.py
       │ validates SiLU, budget, domain, layout, equations, u64 bounds
       ▼
Rust SCALE_IN / SCALE_STEP / SCALE_COEFF / BIAS
       │
       ▼
load_config checks JSON == compiled values before proving
```

This prevents using a witness generated under one scale with a circuit
compiled under another scale.

### 4. The packed4 circuit call path

`FullCircuitPacked4` is an alias for `FullCircuitPacked<Fr, 4>`.

During synthesis it:

1. loads LUT rows into five lookup-table columns;
2. loads integers `0..SCALE_STEP-1` into the range table;
3. distributes consecutive witnesses across four slots;
4. checks LUT membership;
5. checks input decomposition with `BIAS` and `SCALE_STEP`;
6. checks the cubic Hermite equation;
7. decomposes the remainder into four base-`SCALE_STEP` limbs;
8. connects each private computed input/output to public instance columns.

The selector previously named `q_gelu` is now `q_activation`. This was only a
mechanical name change; the constraint equations were not changed.

### 5. Tests and what they mean

Run:

```bash
cargo test --release --manifest-path rust_halo2/Cargo.toml \
  --test activation_packed4
```

The six new tests establish:

- a small SiLU LUT/witness at `x = 0` passes packed4 MockProver;
- changing only the public output is rejected;
- changing the Hermite remainder is rejected;
- changing a LUT parameter while keeping the witness is rejected;
- config values must equal the compiled constants;
- the old `ZkGeluConfig` name and GELU metadata remain usable.

Full acceptance gates observed during development:

```text
cargo fmt --check: passed
cargo test --release: 3 existing + 6 new tests passed
```

### 6. Development problems encountered

The first tiny MockProver fixture contained only the LUT row used by its
witness. Disabled Halo2 lookups evaluate to an all-zero tuple, so the table
also needs an all-zero row. The canonical full LUT naturally contains that
row near the negative domain boundary. The test fixture now includes it
explicitly and uses actual quantized SiLU endpoint/slopes for the selected
row.

The repository also had pre-existing Rust formatting differences. Running the
required formatter mechanically reformatted several historical prover files;
their behavior was not changed.

### 7. Three things to remember

1. The Rust constraints prove Hermite arithmetic, not the name “GELU”.
2. The config and compiled constants must agree before any proof starts.
3. MockProver catches broken constraints and public bindings; it is not the
   production cryptographic proof.

## Issue #6 — Run the complete canonical LLaMA/WikiText-2 scan

### 1. Where are the code and result?

```text
YCThesisRepo-macos/
├── python_pipeline/formal/
│   └── collect_llama_silu_inputs.py
├── .cache/huggingface/
│   └── hub/models--meta-llama--Llama-2-7b-hf/
├── data/wikitext-2-raw-v1/wikitext-2-raw/
│   └── wiki.test.raw
└── canonical_experiments/
    └── llama2_7b_wikitext2_silu_budget32768_packed4/
        └── scan.json
```

The large model cache is project-local and ignored by Git. The small canonical
raw test file uses the stable `data/` path required by the plan, so the
committed `scan.json` does not expose or depend on a cache path.

Start reading the result here:

1. Open `scan.json`.
2. Read `model`, `dataset`, `execution`, and `environment`.
3. Read `global_extrema`.
4. Read `selection`.
5. Only inspect `sample_layer_records` when auditing an individual record.

### 2. Exact command that was run

```bash
source scripts/activate_project_cache.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTORCH_ENABLE_MPS_FALLBACK=1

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

No `--max-samples` limit was used.

### 3. What was actually scanned?

```text
WikiText-2 raw-v1 test rows:       4,358
non-whitespace samples:            2,891
LLaMA layers per sample:               32
sample/layer records:             92,512
maximum tokens per sample:             16
captured dtype:                    FP32
captured location: mlp.gate_proj output (pre-SiLU)
```

The identity recorded in the artifact is:

```text
model: meta-llama/Llama-2-7b-hf
revision: 01c7f73d771dfac7d292323805ebc428287df4f9
tokenizer: meta-llama/Llama-2-7b-hf
tokenizer revision:
  01c7f73d771dfac7d292323805ebc428287df4f9
tokenizer revision source:
  model revision fallback (same repository)
model config SHA-256:
  0aac4bfbe04581fba6805904fec66ffee74815db674592d23ed34734f5879402
dataset SHA-256:
  7952b062817620ac99b47296dc945942b55068d0e85baf1f95f300c7ad1480ef
scan SHA-256:
  61697332d54b40ca452aad5ecc6aca95c3dc849046d7a65847267898e19f5582
```

### 4. Measured result

Global extrema over all 92,512 records:

```text
minimum = -64.1219253540039
maximum =  41.71479034423828
```

The deterministic widest-range selection:

```text
filtered sample index = 1490
source line index     = 2245
layer index           = 30
tensor shape          = [1, 16, 11008]
flattened count       = 176128
minimum               = -64.1219253540039
maximum               =  31.049057006835938
range                 =  95.17098236083984
```

The global maximum and widest-range tensor do not have to come from the same
record. Domain derivation uses the global extrema; tensor extraction uses the
widest individual range.

Because `-64.1219` lies just outside `[-64, 64]`, the smallest permitted
symmetric power-of-two domain is `[-128, 128]`. This is why the scan must
precede configuration derivation.

### 5. Actual timing and resource data

```text
scan's internal duration: 568.17 seconds
external wall clock:       571.14 seconds
peak process footprint:     28.91 GB
swap operations:                 0
scan.json size:             40,163,403 bytes
```

The prototype predicted about ten minutes. The measured run took about
9 minutes 31 seconds including model loading and JSON writing.

### 6. Independent consistency checks

After the run, a separate check asserted:

- usable, scanned, and sample-metadata counts are all 2,891;
- record count equals `2891 × 32 = 92,512`;
- recorded global minimum equals the minimum of every record;
- recorded global maximum equals the maximum of every record;
- `selection` equals a fresh application of the documented widest-range and
  tie-breaking rule;
- device is MPS, saved dtype is FP32, and maximum length is 16.

Every assertion passed.

### 7. Development problems encountered

The cached Hugging Face dataset was stored as Parquet/Arrow rather than an
original `wiki.test.raw` file. Each non-empty Parquet text value already ends
with a newline, while empty rows are empty strings. A first export joined rows
with an additional newline and produced 7,249 physical lines. The corrected
export writes exactly one line ending per source row and produces the expected
4,358 rows and 2,891 non-whitespace samples.

Progress logging was added every 100 samples. It records useful real timing
and makes a ten-minute hardware run observable without changing selection or
arithmetic.

### 8. Three things to remember

1. This is the canonical all-sample, all-layer measurement, not a prototype.
2. Global extrema choose the LUT domain; widest range chooses the saved tensor.
3. The slight excursion below -64 forces the canonical domain to ±128.

## Issue #7 — Build and check the canonical SiLU artifacts

### 1. Where are the code and artifacts?

```text
YCThesisRepo-macos/
├── python_pipeline/formal/
│   ├── collect_llama_silu_inputs.py
│   ├── derive_silu_experiment.py
│   ├── gen_activation_params.py
│   └── gen_witness_remainder.py
├── rust_halo2/
│   ├── scripts/update_constants_from_config.py
│   └── src/bin/mock_prover_packed4.rs
└── canonical_experiments/
    └── llama2_7b_wikitext2_silu_budget32768_packed4/
        ├── README.md
        ├── input.npy
        ├── input.metadata.json
        ├── config.macos.json
        ├── lut.json
        ├── witness.json
        ├── approximation_metadata.json
        └── mock_prover_metadata.json
```

Start reading:

1. experiment `README.md`;
2. `input.metadata.json`;
3. `config.macos.json`;
4. `approximation_metadata.json`;
5. `mock_prover_metadata.json`;
6. then the generators or Rust binary if implementation details are needed.

### 2. Extraction result

`extract` reloaded the local model and replayed only sample 1490. The layer-30
hook produced:

```text
original shape: [1, 16, 11008]
flattened shape: [176128]
dtype: float32
minimum: -64.1219253540039
maximum: 31.049057006835938
input SHA-256:
  a315f91ef1fdab255c825fafc4feab21ba71c109dac034360309bdd42ebe606f
replay extrema check: passed
wall time: 9.82 seconds
```

The saved `.npy` file is flattened because the activation circuit treats each
scalar independently. `input.metadata.json` preserves the original tensor
shape and token/layer provenance.

### 3. Derived canonical configuration

The global scan range forces `R = 128`. With `B = 32768`:

```text
input_range = [-128, 128]
budget = 32768
layout = packed4
scale_in = 4194304
scale_step = 32768
scale_coeff = 1073741824
bias = 536870912
step_size = 0.0078125
sample_count = 176128
```

`update_constants_from_config.py` validated the config, changed the four Rust
constants, and then passed again in `--check` mode.

### 4. LUT and witness results

```text
LUT rows: 32,768
LUT generation wall time: 0.21 seconds
LUT size: 5,329,299 bytes
LUT SHA-256:
  13e985c72c102cf06aafe728a6a4a04dbaff5a82ab4cd9492b6965c842b4b0a6

witness rows: 176,128
witness generation wall time: 1.38 seconds
witness size: 58,277,353 bytes
witness SHA-256:
  20c6d682c2ee5a920aa275f16f7052d42440a2c326d98c473e9426442a0c5bd4
```

Each witness row connects one quantized input to one LUT interval, the four
Hermite endpoint parameters, an integer output, and a non-negative integer
remainder.

### 5. Actual SiLU approximation quality

Against exact SiLU for all 176,128 values:

```text
maximum absolute error = 4.660365121589294e-7
mean absolute error    = 1.2251108049696607e-7
median absolute error  = 1.1250823489170059e-7
P95 absolute error     = 2.7067473251235486e-7
P99 absolute error     = 3.2291488927083193e-7
RMSE                   = 1.4712151100845295e-7
```

The engineering guard `max error < 0.01` passed. It is recorded as a
`non-research engineering guard`, not a thesis accuracy threshold.

These values answer one precise question: the cubic-Hermite activation port
approximates exact SiLU extremely closely on the selected native LLaMA tensor.
They do not measure end-to-end LLaMA task accuracy.

### 6. Canonical packed4 MockProver

`mock_prover_packed4.rs` loads the same config, LUT, and witness that the
production prover will use. It calculates the circuit size rather than using
a hand-entered `k`.

Observed result:

```text
activation: silu
LUT rows: 32768
witness count: 176128
packed witness rows: 44032
required rows: 44042
k: 16
actual rows: 65536
public inputs: 176128
public outputs: 176128
verification: succeeded
MockProver elapsed time: 2.226 seconds
process peak footprint: about 643 MB
```

### 7. Development problems encountered

After synchronizing from the canonical config, `SCALE_STEP` changed from 512
to 32,768. The small Rust tests had used `k = 10` and hard-coded endpoint
numbers from the older scale. They now calculate `k` from the compiled
constants and calculate their SiLU endpoint values from the same scales.
A mutex keeps the heavier MockProver tests from competing for memory when
Rust's test runner executes tests in parallel.

### 8. Three things to remember

1. `input.npy`, config, LUT, and witness now describe one consistent run.
2. The six errors measure activation approximation, not full-model quality.
3. Canonical packed4 MockProver passed at `k = 16`; Issue #8 then produced
   and independently verified the production proof.

## Issue #8 — Produce, independently verify, and archive the proof

### 1. Where is the code?

```text
YCThesisRepo-macos/
├── rust_halo2/src/bin/
│   ├── production_prover_packed4.rs
│   └── production_verify_packed4.rs
├── python_pipeline/formal/
│   └── archive_silu_experiment.py
└── canonical_experiments/
    └── llama2_7b_wikitext2_silu_budget32768_packed4/
        ├── run_summary.json
        └── proof/
            ├── params.bin
            ├── vk.bin
            ├── proof.bin
            ├── public_instances.json
            ├── proof_metadata.json
            └── verify_metadata.json
```

Start reading:

1. `run_summary.json`;
2. `proof/proof_metadata.json`;
3. `proof/verify_metadata.json`;
4. `production_prover_packed4.rs`;
5. `production_verify_packed4.rs`;
6. `archive_silu_experiment.py`.

### 2. What does the production prover do?

```text
config + LUT + witness
          │
          ▼
build packed4 circuit and public input/output columns
          │
          ▼
generate KZG params for k=16
          │
          ▼
generate verification key and proving key
          │
          ▼
create proof.bin
          │
          ▼
sanity-verify inside prover
          │
          ▼
save bundle, timing, sizes, and SHA-256 hashes
```

The proving key is used only in memory. The verifier needs the parameters,
verification key, proof, and public instances; it does not load the LUT or
witness.

### 3. Production proof measurements

```text
params setup/generation: 1.807 seconds
key generation:          2.334 seconds
proof generation:       10.617 seconds
prover sanity verify:    0.143 seconds
prover internal total:  16.621 seconds
external command total: 22.91 seconds
peak process footprint: about 1.84 GB
```

The external total includes a one-time rebuild after adding SHA-256 support.

Artifact sizes:

```text
params.bin:              4,194,436 bytes
vk.bin:                    132,295 bytes
proof.bin:                  11,680 bytes
public_instances.json:   4,598,715 bytes
```

The proof was randomized, so regenerating it is expected to produce a
different proof hash while still verifying.

### 4. Why the verifier is independent

The verifier was launched as a separate process after the prover had exited:

```bash
cargo run --release --manifest-path rust_halo2/Cargo.toml \
  --bin production_verify_packed4 -- \
  canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/config.macos.json \
  canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/proof
```

It deserialized the saved `params.bin`, `vk.bin`, `proof.bin`, and
`public_instances.json`. It verified successfully in 141 ms. The whole
process, including Cargo launch and file loading, took 2.17 seconds.

The verifier independently hashed every input:

```text
config:
  f781a050059d39809a34b3e303570449a817fd3998d88ad2234314a2c275aef0
params:
  d65757cb1b1f29742cebd1735cb81bd271ba9d2e9b580e89ac10aaf652014dc0
verification key:
  f3ac6aa09e8471edb9952f649f5f83e5a5e3a43586dc00e9ed2a7ee87f6aef6b
proof:
  1c73564928d65bf16b73429a3113ff740930b2cfecd55dfd3a68c0fb555ba963
public instances:
  3ba541f1c5ad1c4d305d2cbd482bda54e3901eba68b2c35f38681688b14cc661
```

The verifier and prover hash records agree.

### 5. What the archive validator checks

`archive_silu_experiment.py` does not merely combine JSON files. It rejects
the bundle unless:

- the scan has 2,891 samples, 32 layers, and 92,512 records;
- extracted tensor metadata refers to the current scan hash, and its recorded
  input hash matches the actual `input.npy`;
- replayed extrema passed;
- config is SiLU, budget 32,768, packed4, and derived from current extrema;
- all six approximation metrics exist and the labelled guard passed;
- MockProver, prover sanity verification, and independent verification passed;
- witness and public-instance counts all equal 176,128;
- MockProver, prover, and verifier agree on `k`, and `k` is the smallest value
  whose `2^k` rows fit the measured requirement;
- every prover-recorded hash matches the file now on disk;
- the verifier and prover agree on every shared input hash.

Only after all checks pass does it write `run_summary.json` with
`status: complete`.

### 6. Storage policy

The existing `.gitignore` excludes the regenerable large artifacts:

```text
lut.json
witness.json
proof/
```

They remain in the project folder locally. Git retains the README, scan,
selected input, provenance, config, approximation result, MockProver result,
final summary, source code, and exact regeneration commands. The final summary
contains the size and SHA-256 of every ignored artifact.

### 7. What result can and cannot be claimed

The completed experiment establishes:

- native LLaMA-2-7B pre-SiLU data was used;
- the selected activation tensor is representable in the chosen domain;
- Hermite SiLU error on that tensor is extremely small;
- the integer witness satisfies the packed4 Halo2 constraints;
- a real cryptographic proof was generated and separately verified.

It does not establish end-to-end WikiText perplexity, downstream task
accuracy, or a formal comparison of the entire LLaMA model before and after
replacement. The proof is intentionally activation-level.

### 8. Three things to remember

1. MockProver passed, then a real proof passed, then a separate verifier passed.
2. `run_summary.json` is complete only after cross-file and hash validation.
3. The result supports an activation-level SiLU claim, not full-model quality.

## Final review fixes

The final code review found four edge cases that are easy to miss:

1. `macos/configs/budget512-smoke.json` uses the old bare name `"gelu"` and
   predates `input_path` and `approximation_metadata_path`. The generic loader
   now preserves its historical tanh-GELU meaning while the new canonical
   schema still requires the additional provenance paths.
2. The archive validator now hashes `input.npy` itself and compares it with
   `input.metadata.json`; checking only the metadata-to-scan link was not
   sufficient.
3. Hugging Face did not expose a separate tokenizer commit in this local
   load. Because model and tokenizer use the same repository, the artifact now
   records the resolved model commit as the tokenizer revision and labels that
   fallback explicitly.
4. The archive no longer assumes `k = 16` in code. It proves that all three
   circuit stages agree on `k` and that the chosen power-of-two row capacity is
   minimal. This experiment still measures `k = 16`.

These changes do not alter the selected tensor, approximation errors, circuit,
or proof. They strengthen backward compatibility and artifact validation.
