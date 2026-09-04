# Quickstart

這份文件給接手者快速復刻一組實驗。請先用 VSCode 開啟這份交接 repo，並從 repo root 開啟 terminal。

```text
README.md
QUICKSTART.md
canonical_experiments/
python_pipeline/
rust_halo2/
```

後續所有指令都使用 repo 內的相對路徑，因此不依賴接手者把資料夾放在哪裡。若系統只有 `python3` 指令，請把文件中的 `python` 換成 `python3`。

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

每個 Hermite-LUT / Halo2 實驗都需要一份 `input.npy`。它保存送入 GPT-2 GELU 的 pre-activation 數值，格式為一維 `float32` NumPy array。

### 1.1 直接使用交接包內的 input

若目標只是重跑論文中的 Hermite-LUT 與 proof 實驗，不需要重新執行 GPT-2。三組主線實驗已包含同一份 extreme WikiText-2 input：

```text
canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/input.npy
canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget8192/input.npy
canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/input.npy
```

這份 input 的來源為：

```text
dataset = WikiText-2 raw test
sample_index = 120
GPT-2 GELU layer = 2
token_count = 64
tensor shape = [1, 64, 3072]
witness count = 196608
```

若要用這份既有 input 建立新的 budget512 實驗，先建立目標資料夾，再複製 `input.npy` 與來源 metadata：

```console
python -c "from pathlib import Path; import shutil; src=Path('canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512'); dst=Path('canonical_experiments/my_erf_budget512'); dst.mkdir(parents=True, exist_ok=True); shutil.copy2(src/'input.npy', dst/'input.npy'); shutil.copy2(src/'input.metadata.json', dst/'input.metadata.json')"
```

完成後應看到：

```text
canonical_experiments/my_erf_budget512/input.npy
canonical_experiments/my_erf_budget512/input.metadata.json
```

接著即可進入第 2 節，為 `my_erf_budget512` 產生 config。若要從 GPT-2 與 dataset 重新產生 input，則改走下面第 1.2 節；擷取程式會自行建立目標資料夾，不需要先執行上述複製指令。

### 1.2 從 WikiText-2 重新找出 extreme input

以下指令會完整重現 extreme input 的選擇過程。請先依照 `ENVIRONMENT.md` 準備 `my_local_gpt2/`，並從 repo root 執行。

第一步，掃描 WikiText-2 test split 中每個 prompt、每個 GPT-2 GELU layer，找出單一 prompt/layer 中 input range 最大的組合：

```console
python python_pipeline/formal/find_gpt2_widest_gelu_sample_layer.py --model my_local_gpt2 --tokenizer my_local_gpt2 --dataset-file dataset/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw --max-samples 100000 --max-length 64 --top-n 20 --device cpu --local-files-only --output results/input_analysis/wikitext2_widest_single_prompt_layer.json
```

論文實驗得到的第一名應為：

```text
sample_index = 120
layer = 2
min = -36.88050079345703
max = 62.884376525878906
range = 99.76487731933594
```

第二步，重新執行該 prompt/layer，擷取 GELU pre-activation 並存成新實驗的 input：

```console
python python_pipeline/formal/extract_gpt2_gelu_layer_input.py --model my_local_gpt2 --tokenizer my_local_gpt2 --dataset-file dataset/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw --sample-index 120 --layer 2 --max-length 64 --device cpu --local-files-only --output-dir canonical_experiments/my_erf_budget512 --prefix input
```

這支程式會產生：

```text
canonical_experiments/my_erf_budget512/input.npy
canonical_experiments/my_erf_budget512/input.json
canonical_experiments/my_erf_budget512/input.metadata.json
```

其中 `input.npy` 給 Python approximation pipeline 使用；`input.json` 是相同數值的 JSON 版本；`input.metadata.json` 記錄 dataset、sample、layer、tensor shape 與 min/max 等來源資訊。

若有 NVIDIA GPU，可把 `--device cpu` 改成 `--device cuda`。目前腳本在 macOS 上請使用 `--device cpu`。

### 1.3 選用：分析整個 dataset 的各 layer 範圍

這一步不會產生 `input.npy`，而是統計所有 GPT-2 layer 的 GELU input min/max，只有需要重新做 input-range analysis 時才要執行：

```console
python python_pipeline/formal/analyze_gpt2_gelu_input_range.py --model my_local_gpt2 --tokenizer my_local_gpt2 --dataset-file dataset/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw --max-samples 100000 --max-length 64 --device cpu --local-files-only --output results/input_analysis/wikitext2_gelu_input_range.json
```

## 2. 產生 config.json

交接包提供 Python 版 config 產生腳本：

```text
scripts/new_canonical_experiment.py
```

以 budget512 erf GELU 為例：

```console
python scripts/new_canonical_experiment.py --experiment-id my_erf_budget512 --step-size 0.25 --scale-in-power 11 --scale-coeff-power 18 --target-activation erf --input-path canonical_experiments/my_erf_budget512/input.npy
```

成功後會產生：

```text
canonical_experiments/my_erf_budget512/config.windows.json
canonical_experiments/my_erf_budget512/config.wsl.json
canonical_experiments/my_erf_budget512/README.md
```

目前 `config.windows.json` 與 `config.wsl.json` 的內容相同，且都使用 `/` 與 repo 相對路徑。這兩個檔名是為了相容既有流程而保留，在 Windows、macOS、Linux 都可讀取。

目前主線 budget 對應參數：

| budget | step size | scale_in | scale_coeff | target |
|---:|---:|---:|---:|---|
| 512 | 0.25 | 2^11 | 2^18 | erf |
| 8192 | 0.015625 | 2^19 | 2^26 | erf |
| 32768 | 0.00390625 | 2^23 | 2^30 | erf |

budget8192 範例：

```console
python scripts/new_canonical_experiment.py --experiment-id my_erf_budget8192 --step-size 0.015625 --scale-in-power 19 --scale-coeff-power 26 --target-activation erf --input-path canonical_experiments/my_erf_budget8192/input.npy
```

budget32768 範例：

```console
python scripts/new_canonical_experiment.py --experiment-id my_erf_budget32768 --step-size 0.00390625 --scale-in-power 23 --scale-coeff-power 30 --target-activation erf --input-path canonical_experiments/my_erf_budget32768/input.npy
```

更詳細的 config 產生說明請看：

```text
CONFIG_GENERATION.md
```

## 3. 產生 LUT

以 `my_erf_budget512` 為例：

```console
python python_pipeline/formal/gen_gelu_params.py --config canonical_experiments/my_erf_budget512/config.windows.json --output canonical_experiments/my_erf_budget512/lut.json
```

成功後應看到：

```text
canonical_experiments/my_erf_budget512/lut.json
```

## 4. 產生 Witness 與 Metadata

完整 input：

```console
python python_pipeline/formal/gen_witness_remainder.py --config canonical_experiments/my_erf_budget512/config.windows.json --output canonical_experiments/my_erf_budget512/witness.json --metadata-output canonical_experiments/my_erf_budget512/approximation_metadata.json
```

## 5. 檢查 Python 端輸出

這一步只用來確認前面的 Python 程式已成功產生所有必要檔案，不會修改實驗內容。

```console
python -c "from pathlib import Path; p=Path('canonical_experiments/my_erf_budget512'); required=['config.windows.json','config.wsl.json','input.npy','lut.json','witness.json','approximation_metadata.json']; missing=[name for name in required if not (p/name).is_file()]; print('All required files are ready.' if not missing else 'Missing files: ' + ', '.join(missing)); raise SystemExit(1 if missing else 0)"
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

## 6. Rust：進入 repo root

後續指令都必須從這份 repo 的根目錄執行，也就是能看到 `README.md`、`rust_halo2/` 與 `canonical_experiments/` 的位置。

Windows 建議使用 WSL terminal；macOS 或 Linux 可直接使用系統 terminal。請在 VSCode 對這個資料夾開啟 terminal，便不需要輸入任何寫死的 `cd` 路徑。

`config.wsl.json` 內部使用 repo 內的相對路徑，例如：

```text
canonical_experiments/<experiment_id>/lut.json
canonical_experiments/<experiment_id>/witness.json
```

所以只要從 repo root 執行 Rust 指令，就不需要額外複製 config、LUT 或 witness。
## 7. 更新 Rust Constants

每次換不同 budget，都要先更新 constants。

從 `research_handover/` root 執行：

```bash
python rust_halo2/scripts/update_constants_from_config.py canonical_experiments/my_erf_budget512/config.wsl.json --lib rust_halo2/src/lib.rs
```

然後重新 build：

```bash
cargo build --release --manifest-path rust_halo2/Cargo.toml --bins
```

## 8. 跑 Prover / Verifier

`packing` 表示一個 Halo2 row 內同時驗證多少個 GELU input。`unpacked` 是每個 row 驗證 1 個 input，`packed2` 是 2 個，依此類推，`packed4`、`packed8`、`packed16` 分別代表每個 row 驗證 4、8、16 個 input。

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

```console
python python_pipeline/formal/gen_gelu_params.py --config canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/config.windows.json --output canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/lut.json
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
