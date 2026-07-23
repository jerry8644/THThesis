# Extreme WikiText-2 Sample120 Layer2 Hermite-Erf Budget32768 Run Commands

實驗 ID：

```text
extreme_wikitext2_sample120_layer2_hermite_erf_budget32768
```

本實驗沿用 WikiText-2 `sample_index=120`、GPT-2 GELU `layer=2` 的 extreme input：

```text
witness count = 196608
observed input min = -36.88050079345703
observed input max = 62.884376525878906
```

Hermite-LUT 參數：

```text
target_activation = erf
input_range = [-64, 64]
Hermite LUT rows = 32768
range check table rows = 32768
step_size = 0.00390625 = 1/256
scale_in = 8388608 = 2^23
scale_step = 32768 = 2^15
scale_coeff = 1073741824 = 2^30
bias = 536870912 = 64 * 2^23
```

## Windows / Python

在 `C:\ntnu\nonlinear` 執行。

產生 LUT：

```powershell
E:\Anaconda3\envs\torch\python.exe formal\gen_gelu_params.py --config experiments\extreme_wikitext2_sample120_layer2_hermite_erf_budget32768\config.windows.json --output experiments\extreme_wikitext2_sample120_layer2_hermite_erf_budget32768\lut.json
```

產生 witness 與 approximation metadata：

```powershell
E:\Anaconda3\envs\torch\python.exe formal\gen_witness_remainder.py --config experiments\extreme_wikitext2_sample120_layer2_hermite_erf_budget32768\config.windows.json --output experiments\extreme_wikitext2_sample120_layer2_hermite_erf_budget32768\witness.json --metadata-output experiments\extreme_wikitext2_sample120_layer2_hermite_erf_budget32768\approximation_metadata.json
```

目前已產生：

```text
experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/lut.json
experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/witness.json
experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/approximation_metadata.json
```

Local approximation error：

```text
max abs error = 2.274e-7
mean abs error = 6.335e-8
median abs error = 5.932e-8
p95 abs error = 1.363e-7
p99 abs error = 1.599e-7
RMSE = 7.531e-8
```

## Sync To WSL

在 Windows PowerShell、`C:\ntnu\nonlinear` 執行：

```powershell
.\scripts\Sync-GeluExperimentToWsl.ps1 -ExperimentId extreme_wikitext2_sample120_layer2_hermite_erf_budget32768 -Overwrite
```

預設會同步到：

```text
\\wsl.localhost\Ubuntu-Backup\home\bryan\zk_nonlinear\zk_gelu\experiments\extreme_wikitext2_sample120_layer2_hermite_erf_budget32768
```

## WSL / Rust Halo2

在 WSL 內執行：

```bash
cd ~/zk_nonlinear/zk_gelu
```

先更新 Rust compile-time constants：

```bash
python3 scripts/update_constants_from_config.py experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json
```

確認 constants 應該是：

```text
SCALE_VALUE = 8388608
SCALE_STEP = 32768
SCALE_SLOP / SCALE_COEFF = 1073741824
BIAS = 536870912
```

建議先 build：

```bash
cargo build --release --bins
```

## Run Prover Twice

下面每個 layout 都建議跑兩次 prover：

```text
第一次：params.bin 不存在，會產生 SRS/params
第二次：params.bin 已存在，會讀取 SRS/params
```

### Unpacked

```bash
cargo run --release --bin production_prover -- experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof
cp experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof/proof_metadata.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof/proof_metadata_generated.json
cargo run --release --bin production_prover -- experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof
cp experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof/proof_metadata.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof/proof_metadata_reused.json
cargo run --release --bin production_verify -- experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof
```

### Packed2

```bash
cargo run --release --bin production_prover_packed2 -- experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed2
cp experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed2/proof_metadata.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed2/proof_metadata_generated.json
cargo run --release --bin production_prover_packed2 -- experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed2
cp experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed2/proof_metadata.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed2/proof_metadata_reused.json
cargo run --release --bin production_verify_packed2 -- experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed2
```

### Packed4

```bash
cargo run --release --bin production_prover_packed4 -- experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed4
cp experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed4/proof_metadata.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed4/proof_metadata_generated.json
cargo run --release --bin production_prover_packed4 -- experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed4
cp experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed4/proof_metadata.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed4/proof_metadata_reused.json
cargo run --release --bin production_verify_packed4 -- experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed4
```

### Packed8

```bash
cargo run --release --bin production_prover_packed8 -- experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed8
cp experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed8/proof_metadata.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed8/proof_metadata_generated.json
cargo run --release --bin production_prover_packed8 -- experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed8
cp experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed8/proof_metadata.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed8/proof_metadata_reused.json
cargo run --release --bin production_verify_packed8 -- experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed8
```

### Packed16

```bash
cargo run --release --bin production_prover_packed16 -- experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed16
cp experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed16/proof_metadata.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed16/proof_metadata_generated.json
cargo run --release --bin production_prover_packed16 -- experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed16
cp experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed16/proof_metadata.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed16/proof_metadata_reused.json
cargo run --release --bin production_verify_packed16 -- experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed16
```

## Expected Circuit Rows

因為這次 LUT/range table 是 `32768` rows，packing 到 `packed8` 之後會開始被 table size 主導。

| layout | GELU per row | witness rows | LUT rows | range rows | required rows | expected k |
|---|---:|---:|---:|---:|---:|---:|
| unpacked | 1 | 196608 | 32768 | 32768 | 196618 | 18 |
| packed2 | 2 | 98304 | 32768 | 32768 | 98314 | 17 |
| packed4 | 4 | 49152 | 32768 | 32768 | 49162 | 16 |
| packed8 | 8 | 24576 | 32768 | 32768 | 32778 | 16 |
| packed16 | 16 | 12288 | 32768 | 32768 | 32778 | 16 |

因此預期：

```text
k = 18 -> 17 -> 16 -> 16 -> 16
```

這會和 budget512 / budget8192 的 `18 -> 17 -> 16 -> 15 -> 14` 不同，差異來自 32768-row table 本身已經大到限制 row packing 的最低 k。
