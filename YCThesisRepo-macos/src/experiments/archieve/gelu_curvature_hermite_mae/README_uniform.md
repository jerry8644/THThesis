# Revised uniform-interval experiment (2026-09-09 spec)

## Step size 1 chart (2026-09-22)

Recompute input-independent U for all 128 intervals in [-64,64], then plot
the 10 intervals in [-5,5] in the supplied bar-chart style:

```sh
../.venv/bin/python src/experiments/gelu_curvature_hermite_mae/step_sweep.py --h 1 --stage uniform
../.venv/bin/python src/experiments/gelu_curvature_hermite_mae/step_sweep_figures.py results/gelu_uniform_hermite_mae/2026-09-22-h1
```

Results are saved separately under `results/gelu_uniform_hermite_mae/2026-09-22-h1/`.
The bar chart is `figures/uniform_interval_mae_h1.png` (also SVG).
This run computes the uniform error shown in the reference image; it does not
rerun the separate real-model-input empirical comparison (stage 2).
Each integral is checked at 80 and 160 decimal digits and with subdivided
integration; the figure command also audits every interval against an
independent closed-form antiderivative.

The previous files implement empirical MAE vs curvature. This revision adds
input-independent U and compares it against the verified fixed empirical data.
Old outputs are never overwritten.

From `/Users/jerry/Desktop/THThesis/YCThesisRepo-macos`:

```sh
../.venv/bin/python src/experiments/gelu_curvature_hermite_mae/uniform_stage.py --workers 4
../.venv/bin/python src/experiments/gelu_curvature_hermite_mae/uniform_compare.py
../.venv/bin/python -m unittest discover -s src/experiments/gelu_curvature_hermite_mae -p test_uniform_experiment.py -v
```

New outputs: `results/gelu_uniform_hermite_mae/2026-09-09-v2/`.

Stage 1 imports only mpmath and, for figures, NumPy/Matplotlib. It never imports
the model, old collector, old evaluator, or any input data. Completed per-cell
checkpoints support resuming with identical program/spec fingerprints. Change
the output directory when changing the numerical program or specification.

Each of 512 cells is independently integrated at 80 and 160 decimal digits.
A third 160-digit pass subdivides every integration subinterval and uses x/h
normalization instead of t. Positive-side evaluation removes the linear term
analytically but evaluates each cell in its own orientation. Mirror averaging
is performed only after independent consistency checks pass. Curvature is not
reflected. All tiny positive tails are retained as decimal strings.

The residual has two double endpoint zeros. By Rolle's theorem, counting
multiplicity, two interior zeros would require at least two fourth-derivative
zeros. There is at most one fourth-derivative zero per grid cell. The signs of
the residual's endpoint second derivatives therefore certify either no interior
zero or exactly one crossing. A crossing, if present, is bracketed by 210
bisections and used as an integration split. This grid's four cells containing
fourth-derivative zeros were all certified to have no residual crossing.
The independent test uses a closed-form antiderivative only after checking
that certification; the primary calculation always integrates absolute error.

Stage 2 verifies the existing model, tokenizer, data, sampling, packages,
original evaluator source and binary, all 256 series coefficient arrays and
tail certificates, all 100 raw-array hashes, array shapes, finite inputs,
independent interval-edge bin counts, batch/direct sum consistency, saved
statistics, and fixed real-input precision checks. It reproduces the first
selected paragraph on unchanged GPT-2 and requires bitwise equality across all
12 captured layers. This is validated reuse, not a new data collection run.

`raw/` contains relative symlinks to the old verified arrays. Keep the source
result directory together with the new result directory, or dereference these
links when packaging. `reuse_audit.json` records source paths and fingerprints.
`samples.json` and the manifest preserve token/paragraph/article coordinates.

All correlations compare high-precision numbers with average ranks for ties;
both primary and nonempty sensitivity selections are reported for full,
negative, nonnegative, and center [-4,4] scopes. Counterexamples enumerate all
pairs across adjacent distinct predictor-rank groups; within-group empirical
differences, including mirror U pairs, are separately labeled.

The final report distinguishes uniform baseline, empirical comparison, and
exploratory curvature associations. Neither U nor these correlations imply an
arbitrary-input MAE bound or a prediction-accuracy result.

## Additional step sizes (2026-09-10)

`step_sweep.py` creates isolated source snapshots and separate result directories
for h=0.5 (256 cells) and h=0.125 (1024 cells). It preserves the original h=0.25
results. Each run has its own `spec.md`; the original research specification is
unchanged. Both new steps reuse only the verified original model input arrays;
their h-dependent coefficients, error batches and statistics are recomputed.

```sh
../.venv/bin/python src/experiments/gelu_curvature_hermite_mae/step_sweep.py --h 0.5 --stage uniform
../.venv/bin/python src/experiments/gelu_curvature_hermite_mae/step_sweep.py --h 0.5 --stage empirical
../.venv/bin/python src/experiments/gelu_curvature_hermite_mae/step_sweep_figures.py results/gelu_uniform_hermite_mae/2026-09-10-h0.5
# Repeat with 0.125 in place of 0.5, then validate and compare all three h values:
../.venv/bin/python src/experiments/gelu_curvature_hermite_mae/step_sweep_report.py
```

The two user-supplied figure styles are reproduced under each run's `figures/`.
The fourth derivative is independent of h and retains a 0.01 plotting interval.
The h=0.125 bar chart displays all 80 intervals with three decimal places on
endpoints. The h=0.5 residual crosses zero in two cells; the independent
antiderivative audit therefore splits at the certified roots before summing
absolute integrals, rather than assuming constant sign as in the old grid.
