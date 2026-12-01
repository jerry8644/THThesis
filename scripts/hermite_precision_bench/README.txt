User-approved GELU integer tail boundaries (2026-11-18)

Canonical configuration: scripts/hermite_precision_bench/tail_boundaries.json
  Shared input/output/value/raw-slope A: 2^11 / 2^14 / 2^18 / 2^22 / 2^26
  Symmetric integer tail boundary B:       4 /    5 /    5 /    6 /    6
Round input to q with nearest ties-to-even. Left tail q<=-B*A outputs0;
right tail q>=B*A outputs q unchanged. Equality belongs to the tails.
The hot region is -B*A<q<B*A; retain its existing cubic/interval policy.
Tail total error includes input quantization and boundary routing, and is
bounded by1/A relative to exact erf GELU at the original real input.
This is a saved, user-approved configuration for subsequent tail experiments;
historical scripts/results are not retroactively changed, and existing drivers
do not automatically consume it yet. Future tail drivers must read this file.
Hot-region accuracy, model quality and circuit/proof cost need separate checks.
Evidence: output/gelu-tail-rounded-input-boundaries-2026-11-18/INTEGER_BOUNDARIES.md

Current shared-scale coefficient setup (2026-11-18)

Run: .venv/bin/python scripts/hermite_precision_bench/setup_scales.py output/NEW_DIRECTORY
Verified output: output/hermite-precision-setup-2026-11-18/
Read precision_config.json for scales and tables/*.json for endpoint integers.
Input, output, endpoint values, and raw derivatives ALL use the same A per h.
  h=8/4/2/1/0.5/0.25/0.125: A=2^4/2^6/2^11/2^14/2^18/2^22/2^26.
Selection: sampled mean quantization discrepancy Q <= U/10 in both batches.
Table domain [-64,64]; uniform error evaluation [-5,5]. This is not a
pointwise bound or model-quality/proof-cost measurement. See output README.md.
setup_scales.cpp supports both integer and fractional power-of-two widths.
The historical benchmark documented BELOW uses a DIFFERENT derivative scale;
its proof costs must not be assigned to the current shared-scale setup.

Historical Hermite precision vs local ZKP cost (2026-11-18)

Compare 12 settings from the conversation, without changing historical files:
  h=1:    A=2^14, 2^15, 2^16, 2^17
  h=0.5:  A=2^18, 2^19, 2^20, 2^21
  h=0.25: A=2^22, 2^23, 2^24, 2^25

Endpoint/slope encoding, NOT the later normalized four-coefficient table:
  A: input/output and endpoint-value scale
  S=A*h: integer cell width
  C=S^2: endpoint derivative scale
  d=x_int-left_int
  N=vl*S*(2*d^3-3*d^2*S+S^3) + vr*S*(-2*d^3+3*d^2*S)
    + ml*(d^3-2*d^2*S+d*S^2) + mr*(d^3-d^2*S)
  y_int=floor(N/S^4).

Full table [-64,64]. Coefficient construction uses exactly the historical
float64 generator expressions, preserving that experiment's coefficient values.
The integer equation is exact; no final float32 output rounding is proved.
Accuracy compares the same historical 8192 stratified samples per cell, seed317,
over [-5,5], with BOTH additional float32 input/output casts removed. The original
float32 ratios are retained separately. These are sampled mean absolute errors,
not pointwise worst-case bounds. No GPT-2 model-quality or full-model proof claim.

512 shared real model inputs, selected by deterministic evenly spaced source
indices among values in [-5,5], are rounded separately at each A. This differs
from proving identical integer values: the same underlying real inputs are shared.
Source NPZ, flattened indices, and frozen real array are recorded and hashed.

Circuit: complete endpoint/slope tuple lookup, public x/y binding, exact Hermite
equation, direct 4-bit range checks for offset/complement, biased output, remainder.
All settings use the same 16-row range table, no larger than any Hermite table.
Column counts grow with precision using four-bit padding. The table itself stores
each value as i64/field element at all precisions; storage bytes do not shrink just
because the values fit fewer bits. k10/1024 rows for every measured circuit.
This is a controlled implementation, not a claim of globally optimized circuits.

Range soundness:
  0<=d<=S via nonnegative d and S-d decompositions and exact sum;
  y+2^(4*ceil((p+8)/4)-1) has 4*ceil((p+8)/4) bounded bits;
  0<=r<S^4 via exactly 4*(p-shift) bounded bits;
  |vl|,|vr|<=64*A, |ml|,|mr|<2*S^2 are fixed-table preconditions.
  Bound on |N-y*S^4-r| <= 11*maxval*S^4+6*maxslope*S^3
                             + output_bias*S^4+S^4
  is checked <2^150 < BN254 scalar modulus for every case. The offset sum and
  output decomposition bounds also lie far below the modulus, so modular wrap
  cannot masquerade as an ordinary integer solution. Every input is bound to a
  fixed table row and hence to the domain; adjoining cells agree at endpoints.

Before measurement: exact Fraction endpoint-formula replay for every benchmark
input and every boundary +/- one tick; Rust equality checks of each expected
integer output; MockProver for all boundaries; 16 witness mutation rejection
checks per setting. Test failures halt the driver before timings.

Eight balanced orders per width, each precision appearing twice in each position.
Every session uses a fresh process and one warmup plus one formal proof. Width
order alternates. RAYON_NUM_THREADS=4. Timing includes create_proof through
transcript.finalize only. No setup, key generation, witness preparation,
verification or file writes in timing. Whole-process RSS sampled at 1ms target,
including retained params, keys, witness and allocator pages; not guaranteed
instantaneous peak. Both proofs independently verified in another process; wrong
public outputs and corrupted proofs rejected. 192 total proofs, 96 formal.
Development-only local parameter generation, not a production trusted setup.

Run from repository root with a new output directory:
  cargo build --release --locked --manifest-path scripts/gelu_proof_bench/Cargo.toml --bin hermite_precision_bench
  .venv/bin/python scripts/hermite_precision_bench/run.py prepare output/NEW_PRECISION_COST
  .venv/bin/python scripts/hermite_precision_bench/run.py measure output/NEW_PRECISION_COST
  .venv/bin/python scripts/hermite_precision_bench/run.py report output/NEW_PRECISION_COST

Do not run other CPU-intensive jobs during the measurement step. Keep all formal
rounds, including slow results. Existing directories are not overwritten.
