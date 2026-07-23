# Row Packing 實驗整理：Extreme WikiText-2 Sample 120 Layer 2, Hermite-Erf Budget 512

實驗 ID：

```text
extreme_wikitext2_sample120_layer2_hermite_erf_budget512
```

測資來源：

```text
dataset = WikiText-2 raw test
sample_index = 120
GPT-2 GELU layer = 2
token_count = 64
GELU input tensor shape = [1, 64, 3072]
witness count = 196608
observed input min = -36.88050079345703
observed input max = 62.884376525878906
observed input range = 99.76487731933594
```

Hermite-LUT 參數：

```text
target_activation = erf
step_size = 0.25
scale_in = 2^11 = 2048
scale_step = 2^9 = 512
scale_coeff = 2^18 = 262144
Hermite LUT rows = 512
range table rows = 512
input_range = [-64, 64]
```

Approximation error：

| metric | value |
|---|---:|
| max abs error | 7.689e-4 |
| mean abs error | 2.134e-4 |
| median abs error | 1.898e-4 |
| p95 abs error | 4.896e-4 |
| p99 abs error | 5.976e-4 |
| RMSE | 2.609e-4 |

## Rows 與 Proof Size

本實驗比較五種 Halo2 row layout：

```text
unpacked: 1 個 GELU witness 放在 1 row
packed2:  2 個 GELU witnesses 放在 1 row
packed4:  4 個 GELU witnesses 放在 1 row
packed8:  8 個 GELU witnesses 放在 1 row
packed16: 16 個 GELU witnesses 放在 1 row
```

| layout | GELU per row | k | actual rows | required rows | witness rows | LUT rows | range rows | proof size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| unpacked | 1 | 18 | 262144 | 196618 | 196608 | 512 | 512 | 3296 bytes |
| packed2 | 2 | 17 | 131072 | 98314 | 98304 | 512 | 512 | 6048 bytes |
| packed4 | 4 | 16 | 65536 | 49162 | 49152 | 512 | 512 | 11680 bytes |
| packed8 | 8 | 15 | 32768 | 24586 | 24576 | 512 | 512 | 22816 bytes |
| packed16 | 16 | 14 | 16384 | 12298 | 12288 | 512 | 512 | 45216 bytes |

這組 extreme input 的 witness count 是 `196608`，比先前 layer0 full witness 的 `122880` 更大，因此 unpacked layout 需要：

```text
required rows = 196608 + 10 = 196618
actual rows = 262144 = 2^18
k = 18
```

Row packing 之後符合預期一路下降：

```text
k = 18 -> 17 -> 16 -> 15 -> 14
```

因為這組 table budget 只有 `512`，即使 packed16 的 witness rows 降到 `12288`，仍然由 packed witness rows 主導，而不是由 LUT/range table 主導。

## Cached-Params Timing

以下是第二次執行 prover 的結果，也就是 `params.bin` 已存在、KZG parameters 直接讀取的情況。

| layout | keygen time | proof time | sanity verify | standalone verify | total time |
|---|---:|---:|---:|---:|---:|
| unpacked | 13.412 s | 27.475 s | 0.878 s | 0.799 s | 43.997 s |
| packed2 | 5.108 s | 20.931 s | 0.620 s | 0.434 s | 28.380 s |
| packed4 | 4.792 s | 20.349 s | 0.258 s | 0.234 s | 26.646 s |
| packed8 | 4.320 s | 20.185 s | 0.137 s | 0.143 s | 25.684 s |
| packed16 | 5.173 s | 24.214 s | 0.094 s | 0.210 s | 30.444 s |

相較於 unpacked cached-params run：

| layout | row reduction | proof size ratio | proof time ratio | keygen ratio | total time ratio |
|---|---:|---:|---:|---:|---:|
| packed2 | 2.00x fewer rows | 1.84x | 0.76x | 0.38x | 0.65x |
| packed4 | 4.00x fewer rows | 3.54x | 0.74x | 0.36x | 0.61x |
| packed8 | 8.00x fewer rows | 6.92x | 0.73x | 0.32x | 0.58x |
| packed16 | 16.00x fewer rows | 13.72x | 0.88x | 0.39x | 0.69x |

## First-Run Timing

以下是第一次執行 prover 的結果，`params.bin` 尚不存在，因此包含 parameter setup / generation overhead。

| layout | keygen time | proof time | sanity verify | total time |
|---|---:|---:|---:|---:|
| unpacked | 15.451 s | 24.752 s | 1.041 s | 59.525 s |
| packed2 | 5.727 s | 21.901 s | 0.685 s | 36.804 s |
| packed4 | 4.369 s | 19.625 s | 0.236 s | 29.393 s |
| packed8 | 4.569 s | 21.649 s | 0.220 s | 29.041 s |
| packed16 | 4.964 s | 24.031 s | 0.091 s | 30.974 s |

第一輪 timing 適合描述 end-to-end first run，但 layout comparison 建議主要看 cached-params timing。

## Artifact Sizes

| layout | params.bin | vk.bin | public instances |
|---|---:|---:|---:|
| unpacked | 16777348 bytes | 131527 bytes | 3927740 bytes |
| packed2 | 8388740 bytes | 131783 bytes | 3927740 bytes |
| packed4 | 4194436 bytes | 132295 bytes | 3927740 bytes |
| packed8 | 2097284 bytes | 133319 bytes | 3927740 bytes |
| packed16 | 1048708 bytes | 135367 bytes | 3927740 bytes |

`params.bin` 隨 `k` 下降而縮小；`vk.bin` 隨 packing factor 增加而緩慢變大，因為 circuit 變寬。

## 結果解讀

這組 extreme sample/layer 實驗展示了 row packing 在更大 witness count 下的效果：

```text
unpacked k = 18
packed2  k = 17
packed4  k = 16
packed8  k = 15
packed16 k = 14
```

和 budget8192 full-layer 實驗不同，這組 `budget512` 的 LUT/range tables 只有 `512` rows，不會卡住 packed16，因此 packed16 可以繼續降到 `k = 14`。

Cached-params total time 最佳的是 `packed8`：

```text
unpacked = 43.997 s
packed2  = 28.380 s
packed4  = 26.646 s
packed8  = 25.684 s
packed16 = 30.444 s
```

不過 proof generation 本身在 `packed4`、`packed8` 之間差距很小：

```text
packed4 proof time = 20.349 s
packed8 proof time = 20.185 s
```

`packed16` 雖然 row count 最少、`params.bin` 最小，但 proof size 增加到 `45216 bytes`，且 proof time 回升到 `24.214 s`。這說明 aggressive packing 仍然有 column/constraint overhead。

可放進論文/報告的結論：

```text
For the extreme WikiText-2 prompt/layer with 196608 GELU inputs, row packing reduces the Halo2 domain from k = 18 to k = 14. The cached-params runtime improves up to packed8, but packed16 starts to lose proving-time efficiency due to increased circuit width and proof size.
```
