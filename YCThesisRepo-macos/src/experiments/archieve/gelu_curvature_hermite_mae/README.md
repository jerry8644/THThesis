# GELU interval curvature and observed Hermite MAE

Implementation of `docs/research/2026-09-09-gelu-curvature-hermite-mae-spec.md`.
Outputs are in `results/gelu_curvature_hermite_mae/2026-09-09/` relative to the repository.
The original specification is preserved; numerical implementation choices are recorded in the manifest, report, and precision checks.

## Reproduce on this Mac

Run from `/Users/jerry/Desktop/THThesis/YCThesisRepo-macos`:

```sh
../.venv/bin/python src/experiments/gelu_curvature_hermite_mae/collect.py --limit 1
../.venv/bin/python src/experiments/gelu_curvature_hermite_mae/numerics.py results/gelu_curvature_hermite_mae/2026-09-09
c++ -O3 -std=c++17 -shared -fPIC -I/opt/homebrew/opt/gmp/include -L/opt/homebrew/opt/gmp/lib -lgmp src/experiments/gelu_curvature_hermite_mae/evaluate.cpp -o src/experiments/gelu_curvature_hermite_mae/evaluate.dylib
../.venv/bin/python src/experiments/gelu_curvature_hermite_mae/run.py --pilot
../.venv/bin/python src/experiments/gelu_curvature_hermite_mae/collect.py
../.venv/bin/python src/experiments/gelu_curvature_hermite_mae/run.py --workers 4
../.venv/bin/python src/experiments/gelu_curvature_hermite_mae/summarize.py
../.venv/bin/python -m unittest discover -s src/experiments/gelu_curvature_hermite_mae -p test_experiment.py -v
```

Dependencies: the existing parent `.venv`, locally cached GPT-2 weights/tokenizer, local WikiText-2 raw test data, and Homebrew GMP 6.3.0. No network request or model download is required. Package versions, model revision, all model file SHA-256 hashes, the dataset hash, selected paragraphs, token IDs, device, and activation class are saved in `manifest.json`.

The collector resumes verified completed paragraphs and refuses to mix incompatible data/model/package settings. Evaluation resumes at paragraph boundaries and refuses to reuse completed batches from another evaluator binary. Use a separate output directory when changing numerical algorithms, configuration or sample selection. The output directory constant is in `collect.py`. Do not treat an interrupted paragraph's CSV files as a completed checkpoint without its `done.json`.

## Numerical evaluation

Curvature uses mpmath 80 and 160 decimal digits with scaled Gauss-Legendre integration, split at ±sqrt(2). All 512 positive values are saved, including tails smaller than float64 can represent.

The full 421,982,208 inputs use GMP 384-bit floats (at least 115 decimal digits) to evaluate the same Hermite residual efficiently. `numerics.py` constructs a convergent Taylor expansion of erf GELU at each negative interval midpoint. Polynomial division analytically removes the cubic interpolant and extracts the double endpoint zeros. Cauchy's estimate bounds the omitted quotient uniformly, including near endpoints. The coefficient array and tail bound are saved per interval. Reflecting the positive-side residual removes its exactly reproduced linear component. Curvature is never reflected.

This differs from the specification's default of calling mpmath for every input, but preserves all input values and exceeds its arithmetic precision. There is no integer LUT, fixed-point quantization, or activation subsampling. Exact float32 inputs are converted before coordinate subtraction. A bounded memoization cache reuses equal absolute float32 input values; every occurrence contributes to the sums. Clearing that cache affects runtime only.

The 80/160-digit direct formula checks, native evaluator checks, series certificates, independent count checks, and direct-versus-grouped accumulation checks are saved. Rankings compare high precision numbers and numerical uncertainty guards, never plotting floats. Unresolved comparisons would be marked unresolved, with no coefficient or counterexample asserted.

`raw/sample_NNN.npz` contains `layer_00` through `layer_11`, each shaped `[effective_length, 3072]`. Paragraph metadata comes from the matching manifest `sample_id`; each array coordinate identifies the token position and channel. `batches/` stores decimal sums, maxima, position sums, coverage, and fixed validation source locations for every paragraph/layer. Native sums retain 100 digits after the decimal in scientific notation; final statistics retain 100 significant digits.

## Outputs

- Required manifest, raw arrays, curvature, layer statistics, pooled statistics, correlations, precision checks, coverage, and report.
- `counterexamples.csv`: all strictly decreasing MAE adjacent pairs and exact MAE ties, by layer/side/threshold.
- `figure1_layer_*_{full,center}.png`: all 12 layers and pooled results, each with three aligned panels.
- `figure2_scatter_{full,center}.png`: all 12 layers, interval sample size encoded by marker size.
- `plot_conversions.json`: plotting underflow and zero handling; no epsilon is added.
- `pilot.json`: first-paragraph runtime/RSS and complete cost estimate.
- `diagnostics/`: preserved superseded pilot outputs from implementation checks; excluded from the final analysis.

Results are descriptive associations of fixed interval curvature with real-input MAE. GPT-2 prediction accuracy is not evaluated, and the correlation is not a causal estimate.
