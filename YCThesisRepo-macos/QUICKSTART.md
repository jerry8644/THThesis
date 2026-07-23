# Quickstart

這份文件給接手者快速復刻一組實驗。建議用 VSCode 直接開啟：

```text
C:\ntnu\nonlinear\research_handover
```

也就是讓 `research_handover/` 成為 workspace root。  

## 0. 流程總覽

完整流程是：

```text
1. 準備 input.npy
2. 產生 config.windows.json / config.wsl.json
3. 產生 lut.json
4. 產生 witness.json / approximation_metadata.json
5. 在 WSL/Rust 更新 constants
6. cargo build
7. 跑 prover / verifier
8. 檢查 proof_metadata.json / verify_metadata.json
```

如果只是要先復刻既有主線實驗，可以從 `canonical_experiments/` 裡已經準備好的 config 開始。  
如果要做新實驗，請從第 1 節開始自己產 config。

## 1. 準備 input.npy

每個實驗都需要一份 GELU input，例如：

```text
canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/input.npy
```

目前交接包已內建 extreme WikiText-2 input：

```text
dataset = WikiText-2 raw test
sample_index = 120
GPT-2 GELU layer = 2
token_count = 64
witness count = 196608
```

如果要建立新實驗，可以先複製這份 input：

```powershell
New-Item -ItemType Directory -Force canonical_experiments\my_erf_budget512
Copy-Item canonical_experiments\extreme_wikitext2_sample120_layer2_hermite_erf_budget512\input.npy canonical_experiments\my_erf_budget512\input.npy
Copy-Item canonical_experiments\extreme_wikitext2_sample120_layer2_hermite_erf_budget512\input.metadata.json canonical_experiments\my_erf_budget512\input.metadata.json
```

若要從 GPT-2 / dataset 重新抽 input，請看：

```text
python_pipeline/formal/extract_gpt2_gelu_layer_input.py
python_pipeline/formal/analyze_gpt2_gelu_input_range.py
python_pipeline/formal/find_gpt2_widest_gelu_sample_layer.py
```

## 2. 產生 config.json

交接包提供 Python 版 config 產生腳本：

```text
scripts/new_canonical_experiment.py
```

以 budget512 erf GELU 為例：

```powershell
E:\Anaconda3\envs\torch\python.exe scripts\new_canonical_experiment.py `
  --experiment-id my_erf_budget512 `
  --step-size 0.25 `
  --scale-in-power 11 `
  --scale-coeff-power 18 `
  --target-activation erf `
  --input-path canonical_experiments\my_erf_budget512\input.npy
```

成功後會產生：

```text
canonical_experiments/my_erf_budget512/config.windows.json
canonical_experiments/my_erf_budget512/config.wsl.json
canonical_experiments/my_erf_budget512/README.md
```

目前主線 budget 對應參數：

| budget | step size | scale_in | scale_coeff | target |
|---:|---:|---:|---:|---|
| 512 | 0.25 | 2^11 | 2^18 | erf |
| 8192 | 0.015625 | 2^19 | 2^26 | erf |
| 32768 | 0.00390625 | 2^23 | 2^30 | erf |

budget8192 範例：

```powershell
E:\Anaconda3\envs\torch\python.exe scripts\new_canonical_experiment.py `
  --experiment-id my_erf_budget8192 `
  --step-size 0.015625 `
  --scale-in-power 19 `
  --scale-coeff-power 26 `
  --target-activation erf `
  --input-path canonical_experiments\my_erf_budget8192\input.npy
```

budget32768 範例：

```powershell
E:\Anaconda3\envs\torch\python.exe scripts\new_canonical_experiment.py `
  --experiment-id my_erf_budget32768 `
  --step-size 0.00390625 `
  --scale-in-power 23 `
  --scale-coeff-power 30 `
  --target-activation erf `
  --input-path canonical_experiments\my_erf_budget32768\input.npy
```

備註：`scripts/New-CanonicalExperiment.ps1` 是早期 PowerShell 版本，保留作為備用；正式交接流程以 Python 版為主。

更詳細的 config 產生說明請看：

```text
CONFIG_GENERATION.md
```

## 3. 產生 LUT

以 `my_erf_budget512` 為例：

```powershell
E:\Anaconda3\envs\torch\python.exe python_pipeline\formal\gen_gelu_params.py --config canonical_experiments\my_erf_budget512\config.windows.json --output canonical_experiments\my_erf_budget512\lut.json
```

成功後應看到：

```text
canonical_experiments/my_erf_budget512/lut.json
```

## 4. 產生 Witness 與 Metadata

完整 input：

```powershell
E:\Anaconda3\envs\torch\python.exe python_pipeline\formal\gen_witness_remainder.py --config canonical_experiments\my_erf_budget512\config.windows.json --output canonical_experiments\my_erf_budget512\witness.json --metadata-output canonical_experiments\my_erf_budget512\approximation_metadata.json
```

若只是 smoke test，可以先加 `--limit 1000`：

```powershell
E:\Anaconda3\envs\torch\python.exe python_pipeline\formal\gen_witness_remainder.py --config canonical_experiments\my_erf_budget512\config.windows.json --limit 1000 --output canonical_experiments\my_erf_budget512\witness.json --metadata-output canonical_experiments\my_erf_budget512\approximation_metadata.json
```

注意：如果後面要跑正式 Rust proof，請使用完整 witness，不要用 `--limit 1000`。

## 5. 檢查 Python 端輸出

```powershell
Get-ChildItem canonical_experiments\my_erf_budget512
```

至少應該看到：

```text
config.windows.json
config.wsl.json
input.npy
lut.json
witness.json
approximation_metadata.json
```

## 6. WSL / Rust：決定是否要複製實驗資料

這裡有兩種跑法。

### 模式 A：直接從 research_handover 跑，不用複製

這是交接包建議優先測的方式。因為 `config.wsl.json` 內部的路徑是：

```text
canonical_experiments/<experiment_id>/lut.json
canonical_experiments/<experiment_id>/witness.json
```

所以只要從 `research_handover/` root 執行 Rust，就不需要把 config、LUT、witness 另外丟到 Rust 資料夾。

在 WSL 內進入：

```bash
cd /mnt/c/ntnu/nonlinear/research_handover
```

如果學弟妹把 `research_handover/` 複製到其他位置，請改成對應的 `/mnt/c/...` 路徑。

### 模式 B：沿用既有 WSL Rust 專案，需要複製

如果要沿用原本的 WSL 專案，例如：

```bash
cd ~/zk_nonlinear/zk_gelu
```

那就需要把整個實驗資料夾複製到 WSL 專案 root 底下，並保留 `canonical_experiments/<experiment_id>` 這個相對路徑：

```bash
mkdir -p ~/zk_nonlinear/zk_gelu/canonical_experiments
cp -r /mnt/c/ntnu/nonlinear/research_handover/canonical_experiments/my_erf_budget512 ~/zk_nonlinear/zk_gelu/canonical_experiments/
```

之後在 `~/zk_nonlinear/zk_gelu` 內執行的 config path 就是：

```text
canonical_experiments/my_erf_budget512/config.wsl.json
```

下面第 7、8 節先以模式 A 為主。

## 7. 更新 Rust Constants

每次換不同 budget，都要先更新 constants。

模式 A，也就是從 `research_handover/` root 執行：

```bash
python3 rust_halo2/scripts/update_constants_from_config.py canonical_experiments/my_erf_budget512/config.wsl.json --lib rust_halo2/src/lib.rs
```

然後重新 build：

```bash
cargo build --release --manifest-path rust_halo2/Cargo.toml --bins
```

## 8. 跑 Prover / Verifier

Unpacked：

```bash
cargo run --release --manifest-path rust_halo2/Cargo.toml --bin production_prover -- canonical_experiments/my_erf_budget512/config.wsl.json canonical_experiments/my_erf_budget512/proof
```

```bash
cargo run --release --manifest-path rust_halo2/Cargo.toml --bin production_verify -- canonical_experiments/my_erf_budget512/config.wsl.json canonical_experiments/my_erf_budget512/proof
```

packed2：

```bash
cargo run --release --manifest-path rust_halo2/Cargo.toml --bin production_prover_packed2 -- canonical_experiments/my_erf_budget512/config.wsl.json canonical_experiments/my_erf_budget512/proof_packed2
cargo run --release --manifest-path rust_halo2/Cargo.toml --bin production_verify_packed2 -- canonical_experiments/my_erf_budget512/config.wsl.json canonical_experiments/my_erf_budget512/proof_packed2
```

packed4 / packed8 / packed16 只要把 bin 和 proof folder 換掉：

```text
production_prover_packed4 / production_verify_packed4 / proof_packed4
production_prover_packed8 / production_verify_packed8 / proof_packed8
production_prover_packed16 / production_verify_packed16 / proof_packed16
```

## 9. First Run vs Cached Params Run

第一次 prover 會產生 SRS/params；第二次 prover 會讀取既有 `params.bin`。  
如果要保留兩次 timing，請在每次 prover 後複製 metadata：

```bash
cargo run --release --manifest-path rust_halo2/Cargo.toml --bin production_prover -- canonical_experiments/my_erf_budget512/config.wsl.json canonical_experiments/my_erf_budget512/proof
cp canonical_experiments/my_erf_budget512/proof/proof_metadata.json canonical_experiments/my_erf_budget512/proof/proof_metadata_generated.json
cargo run --release --manifest-path rust_halo2/Cargo.toml --bin production_prover -- canonical_experiments/my_erf_budget512/config.wsl.json canonical_experiments/my_erf_budget512/proof
cp canonical_experiments/my_erf_budget512/proof/proof_metadata.json canonical_experiments/my_erf_budget512/proof/proof_metadata_reused.json
cargo run --release --manifest-path rust_halo2/Cargo.toml --bin production_verify -- canonical_experiments/my_erf_budget512/config.wsl.json canonical_experiments/my_erf_budget512/proof
```

`cp` 不是 proof 必要步驟，只是為了避免第二次結果覆蓋第一次的 `proof_metadata.json`。

## 10. 用既有主線實驗快速測

如果不想先建立新實驗，可以直接用內建主線：

```text
canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512
canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget8192
canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768
```

例如 budget512 的 LUT 指令：

```powershell
E:\Anaconda3\envs\torch\python.exe python_pipeline\formal\gen_gelu_params.py --config canonical_experiments\extreme_wikitext2_sample120_layer2_hermite_erf_budget512\config.windows.json --output canonical_experiments\extreme_wikitext2_sample120_layer2_hermite_erf_budget512\lut.json
```

## 11. 成功標準

最小成功標準：

```text
1. 可以自行產生 config.windows.json / config.wsl.json
2. 可以產生 lut.json
3. 可以產生 witness.json / approximation_metadata.json
4. cargo build --release --bins 成功
5. prover 產生 proof_metadata.json
6. verifier 產生 verify_metadata.json 且 verification passed
```

如果這些都能完成，代表接手者已經能從 config 生成到 ZK proof 跑完整條主線。
