# Hermite-Erf Budget 8192 Run Commands

本實驗設定：

```text
target_activation = erf
input_range = [-64, 64]
Hermite LUT rows = 8192
range check table rows = 8192
step_size = 0.015625 = 1/64
scale_in = 524288 = 2^19
scale_step = 8192 = 2^13
scale_coeff = 67108864 = 2^26
bias = 33554432 = 64 * 2^19
```

## Windows / Python

在 `C:\ntnu\nonlinear` 執行。

建議直接呼叫 `torch` env 的 Python，避免 `conda run` 遇到 Windows cp950 編碼問題：

```powershell
E:\Anaconda3\envs\torch\python.exe formal\gen_gelu_params.py --config experiments\hermite_erf_budget_8192_step_0_015625_scale_2_19_coeff_2_26_n_all\config.windows.json
```

產生 witness 與 approximation metadata：

```powershell
E:\Anaconda3\envs\torch\python.exe formal\gen_witness_remainder.py --config experiments\hermite_erf_budget_8192_step_0_015625_scale_2_19_coeff_2_26_n_all\config.windows.json
```

預期輸出：

```text
experiments/hermite_erf_budget_8192_step_0_015625_scale_2_19_coeff_2_26_n_all/lut.json
experiments/hermite_erf_budget_8192_step_0_015625_scale_2_19_coeff_2_26_n_all/witness.json
experiments/hermite_erf_budget_8192_step_0_015625_scale_2_19_coeff_2_26_n_all/approximation_metadata.json
```

## WSL / Rust Halo2

在 WSL 內：

```bash
cd /mnt/c/ntnu/nonlinear/zk_wsl_project
```

注意：Rust/Halo2 端目前會用 compile-time constants 檢查 config。  
這組 budget8192 需要 Rust constants 對齊：

```text
SCALE_VALUE = 524288
SCALE_STEP = 8192
SCALE_SLOP / SCALE_COEFF = 67108864
BIAS = 33554432
```

若 constants 尚未更新，`production_prover` 會因 config mismatch 失敗。

確認 Rust constants 對齊後，跑 unpacked prover/verifier：

```bash
cargo run --release --bin production_prover -- \
  ../experiments/hermite_erf_budget_8192_step_0_015625_scale_2_19_coeff_2_26_n_all/config.wsl.json \
  ../experiments/hermite_erf_budget_8192_step_0_015625_scale_2_19_coeff_2_26_n_all/proof
```

```bash
cargo run --release --bin production_verify -- \
  ../experiments/hermite_erf_budget_8192_step_0_015625_scale_2_19_coeff_2_26_n_all/config.wsl.json \
  ../experiments/hermite_erf_budget_8192_step_0_015625_scale_2_19_coeff_2_26_n_all/proof
```

若要跑 packed variants：

```bash
cargo run --release --bin production_prover_packed2 -- \
  ../experiments/hermite_erf_budget_8192_step_0_015625_scale_2_19_coeff_2_26_n_all/config.wsl.json \
  ../experiments/hermite_erf_budget_8192_step_0_015625_scale_2_19_coeff_2_26_n_all/proof_packed2
```

```bash
cargo run --release --bin production_verify_packed2 -- \
  ../experiments/hermite_erf_budget_8192_step_0_015625_scale_2_19_coeff_2_26_n_all/config.wsl.json \
  ../experiments/hermite_erf_budget_8192_step_0_015625_scale_2_19_coeff_2_26_n_all/proof_packed2
```

把 `packed2` 換成 `packed4`、`packed8`、`packed16` 可跑其他 packing 版本，前提是對應 bin 已存在且 constants 已對齊。

## Expected Circuit Rows

對 full layer witness：

```text
witness rows = 122880
LUT rows = 8192
range table rows = 8192
required rows = max(122880, 8192, 8192) + 10 = 122890
actual rows = 131072
k = 17
```

所以和 budget512 一樣，unpacked full-layer circuit 仍由 witness rows 主導，預期 `k = 17`。
