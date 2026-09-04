# WikiText2 GELU sf7/sf8 Re-run Results

This note summarizes the re-run results for the WikiText2 sample120 layer2 GELU worst-case input.

## Input And Model

```text
input: wikitext2_sample120_layer2_gelu_input.json
model: gelu_layer0_1x256x768.onnx
shape: [1, 256, 768]
count: 196608
input range: [-36.88050079345703, 62.884376525878906]
```

## Configurations

| Setting | `scale_factor_log` | CQ range | CQ table size | Tau |
|---|---:|---|---:|---:|
| sf7 | 7 | `[-8192, 8192)` | `2^14 = 16384` | pow18 |
| sf8 | 8 | `[-16384, 16384)` | `2^15 = 32768` | pow18 |

## ZKTorch Timing

| Run | Cache | Total / root | Witness | Setup + encode models | Encode inputs | Encode outputs | Prove | Verify | Result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| sf7 | cold | 72.7796s | 0.0496s | 34.8987s | 0.7529s | 0.7428s | 30.4543s | 0.2196s | success |
| sf7 | warm | 41.9377s | 0.0486s | 4.3810s | 0.7463s | 0.7366s | 30.7886s | 0.2128s | success |
| sf8 | cold | 122.3749s | 0.0521s | 75.5915s | 0.7501s | 0.7457s | 34.4735s | 0.2137s | success |
| sf8 | warm | 54.9179s | 0.0492s | 8.7565s | 0.7638s | 0.7693s | 34.5772s | 0.2131s | success |

## External `/usr/bin/time -v`

| Run | Cache | Wall clock | User time | System time | CPU | Max RSS | Swaps | Exit |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| sf7 | cold | 1:14.01 | 533.40s | 29.51s | 760% | 243724 KB | 0 | 0 |
| sf7 | warm | 0:42.05 | 130.36s | 28.96s | 378% | 243508 KB | 0 | 0 |
| sf8 | cold | 2:02.49 | 1021.05s | 30.41s | 858% | 265780 KB | 0 | 0 |
| sf8 | warm | 0:55.06 | 144.13s | 30.09s | 316% | 266012 KB | 0 | 0 |

## Proof Sizes

| Run | Proof size | Final proof size |
|---|---:|---:|
| sf7 | 328.05 KB | 2.13 KB |
| sf8 | 328.05 KB | 2.13 KB |

## Quantization Error Estimate

From `gelu_wikitext2_quant_error_sf7_sf20.txt`:

| Setting | Max error vs erf | Mean error vs erf | P99 error vs erf |
|---|---:|---:|---:|
| sf7 | 0.0077878694 | 0.0020615676 | 0.0052719839 |
| sf8 | 0.003900104 | 0.001031496 | 0.0026247451 |

## Notes

- All four runs passed verification.
- Warm-cache mainly reduces `setup and encode models`.
- sf8 has about half the mean quantization error of sf7, but its CQ table is twice as large.
- Proof size and final proof size are unchanged between sf7 and sf8.
- No swap was used in any run.
