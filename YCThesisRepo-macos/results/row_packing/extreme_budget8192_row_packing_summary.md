# Row Packing 實驗整理：Extreme WikiText-2 Sample 120 Layer 2, Hermite-Erf Budget 8192

實驗 ID：

```text
extreme_wikitext2_sample120_layer2_hermite_erf_budget8192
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
step_size = 0.015625 = 1/64
scale_in = 2^19 = 524288
scale_step = 2^13 = 8192
scale_coeff = 2^26 = 67108864
Hermite LUT rows = 8192
range table rows = 8192
input_range = [-64, 64]
```

Approximation error：

| metric | value |
|---|---:|
| max abs error | 3.517e-6 |
| mean abs error | 9.957e-7 |
| median abs error | 9.283e-7 |
| p95 abs error | 2.157e-6 |
| p99 abs error | 2.545e-6 |
| RMSE | 1.186e-6 |

相較於同一組 extreme input 的 budget512：

```text
max error:  7.689e-4 -> 3.517e-6
mean error: 2.134e-4 -> 9.957e-7
RMSE:       2.609e-4 -> 1.186e-6
```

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
| unpacked | 1 | 18 | 262144 | 196618 | 196608 | 8192 | 8192 | 3296 bytes |
| packed2 | 2 | 17 | 131072 | 98314 | 98304 | 8192 | 8192 | 6048 bytes |
| packed4 | 4 | 16 | 65536 | 49162 | 49152 | 8192 | 8192 | 11680 bytes |
| packed8 | 8 | 15 | 32768 | 24586 | 24576 | 8192 | 8192 | 22816 bytes |
| packed16 | 16 | 14 | 16384 | 12298 | 12288 | 8192 | 8192 | 45216 bytes |

這組 extreme input 的 witness count 是 `196608`。即使 LUT/range table 提高到 `8192` rows，packed16 的 packed witness rows 仍為 `12288`，所以 layout 仍由 witness rows 主導：

```text
packed16 required rows = max(12288, 8192, 8192) + 10 = 12298
actual rows = 16384
k = 14
```

因此 row packing 仍符合預期：

```text
k = 18 -> 17 -> 16 -> 15 -> 14
```

## Cached-Params Timing

以下是第二次執行 prover 的結果，也就是 `params.bin` 已存在、KZG parameters 直接讀取的情況。
`params time` 在這裡代表讀取既有 SRS/params 的時間；`circuit keygen time` 則是每次 prover 仍會重新產生 proving/verifying key 的時間。
`total time` 是程式端到端量到的時間，因此除了下表列出的階段外，還包含 witness/config 載入、artifact 序列化與檔案輸出等 overhead。

| layout | params read time | circuit keygen time | proof time | sanity verify | standalone verify | total time |
|---|---:|---:|---:|---:|---:|---:|
| unpacked | 1.550 s | 13.483 s | 23.877 s | 0.875 s | 1.030 s | 40.785 s |
| packed2 | 0.730 s | 5.816 s | 21.337 s | 0.485 s | 0.507 s | 29.532 s |
| packed4 | 0.343 s | 4.645 s | 20.662 s | 0.237 s | 0.345 s | 26.922 s |
| packed8 | 0.218 s | 5.256 s | 22.777 s | 0.151 s | 0.186 s | 29.355 s |
| packed16 | 0.093 s | 5.684 s | 26.427 s | 0.095 s | 0.096 s | 33.365 s |

相較於 unpacked cached-params run：

| layout | row reduction | proof size ratio | proof time ratio | circuit keygen ratio | standalone verify ratio | total time ratio |
|---|---:|---:|---:|---:|---:|---:|
| packed2 | 2.00x fewer rows | 1.84x | 0.89x | 0.43x | 0.49x | 0.72x |
| packed4 | 4.00x fewer rows | 3.54x | 0.87x | 0.34x | 0.33x | 0.66x |
| packed8 | 8.00x fewer rows | 6.92x | 0.95x | 0.39x | 0.18x | 0.72x |
| packed16 | 16.00x fewer rows | 13.72x | 1.11x | 0.42x | 0.09x | 0.82x |

## First-Run Timing

以下是第一次執行 prover 的結果，`params.bin` 尚不存在，因此包含 SRS/params generation。
這也是為什麼第一次和第二次執行的主要差異會出現在 `params setup time`。

| layout | params setup time | circuit keygen time | proof time | sanity verify | total time |
|---|---:|---:|---:|---:|---:|
| unpacked | 13.132 s | 13.007 s | 23.117 s | 0.943 s | 51.067 s |
| packed2 | 7.032 s | 4.692 s | 20.321 s | 0.485 s | 33.454 s |
| packed4 | 3.640 s | 4.607 s | 20.982 s | 0.253 s | 30.378 s |
| packed8 | 1.772 s | 4.869 s | 22.540 s | 0.138 s | 30.210 s |
| packed16 | 0.884 s | 4.924 s | 25.802 s | 0.093 s | 32.576 s |

第一輪 timing 適合描述 end-to-end first run，但 layout comparison 建議主要看 cached-params timing。

## Artifact Sizes

| layout | params.bin | vk.bin | public instances |
|---|---:|---:|---:|
| unpacked | 16777348 bytes | 131527 bytes | 4836026 bytes |
| packed2 | 8388740 bytes | 131783 bytes | 4836026 bytes |
| packed4 | 4194436 bytes | 132295 bytes | 4836026 bytes |
| packed8 | 2097284 bytes | 133319 bytes | 4836026 bytes |
| packed16 | 1048708 bytes | 135367 bytes | 4836026 bytes |

`params.bin` 隨 `k` 下降而縮小；`vk.bin` 隨 packing factor 增加而緩慢變大，因為 circuit 變寬。`public_instances.json` 比 budget512 版本更大，主要是因為 `scale_in=2^19` 後 public input/output 整數位數變長。

## 結果解讀

這組實驗在同一個 extreme prompt/layer 上，把 table budget 從 `512` 提高到 `8192`。Local approximation error 明顯下降到 `1e-6` 量級，但 row-domain behavior 和 budget512 相同：

```text
unpacked k = 18
packed2  k = 17
packed4  k = 16
packed8  k = 15
packed16 k = 14
```

Cached-params total time 最佳的是 `packed4`：

```text
unpacked = 40.785 s
packed2  = 29.532 s
packed4  = 26.922 s
packed8  = 29.355 s
packed16 = 33.365 s
```

`packed16` 雖然 verifier time 最低、params size 最小，但 proof time 回升到 `26.427 s`，proof size 也增加到 `45216 bytes`。這再次顯示 aggressive packing 會帶來 circuit width / proof size 的代價。

可放進論文/報告的結論：

```text
For the extreme WikiText-2 prompt/layer with 196608 GELU inputs, increasing the Hermite-LUT budget from 512 to 8192 reduces local approximation error by about two orders of magnitude while preserving the same row-packing k sequence from 18 to 14. The best cached-params total time is achieved by packed4 in this run, whereas packed16 minimizes verification time but pays a clear proof-size and proving-time cost.
```
