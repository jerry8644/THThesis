# Experiment Reproduction Guide

這份文件說明如何依照論文第四章重跑主要實驗。若只是第一次確認 repo 能不能跑通，請先看 `QUICKSTART.md`；若要對應論文表格與完整實驗主線，請看本文件。

論文實驗主線如下：

```text
實驗一：GPT-2 推論穩定性與 Table Rows 分析
實驗二：相同 Table Size 下的 Approximation Accuracy 與 Proving Cost 比較
實驗三：Same-Accuracy 下的 Table Size 分析
補充分析：Row Packing
```

## 0. 共通設定

主要實驗皆使用 exact-erf GELU 作為 baseline activation。這是為了避免 GPT-2 原生 tanh-approx GELU 與 exact-erf GELU 本身的函數差異混入 approximation method 比較。

主要模型與資料：

```text
model = GPT-2 small
datasets = WikiText-2 raw test, LAMBADA validation subset
max_length = 64
baseline_activation = erf
```

Hermite-LUT 主要設定：

| setting | budget | step size | input scale | input range | Hermite rows | range rows | usage |
|---|---:|---:|---:|---|---:|---:|---|
| budget512 | 512 | 0.25 | 2048 | [-64, 64] | 512 | 512 | GPT-2 stability |
| budget8192 | 8192 | 0.015625 | 524288 | [-64, 64] | 8192 | 8192 | intermediate reference |
| budget32768 | 32768 | 0.00390625 | 8388608 | [-64, 64] | 32768 | 32768 | same-table-size / same-accuracy target |

Observed largest-range GELU input：

```text
dataset = WikiText-2 raw test
sample_index = 120
GPT-2 GELU layer = 2
token_count = 64
GELU input tensor shape = [1, 64, 3072]
number of GELU inputs = 196608
min input = -36.8805
max input = 62.8844
observed range = 99.7649
```

對應 canonical experiment：

```text
canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/
canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget8192/
canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/
```

## 1. 共通前處理：產生 Config / LUT / Witness

每個 Hermite-LUT 實驗都遵循同一條流程：

```text
config -> lut.json -> witness.json / approximation_metadata.json -> Rust prover/verifier
```

如果 canonical experiment 已經有 `config.windows.json` 和 `config.wsl.json`，可直接從產 LUT 開始。

在 Windows PowerShell、repo root 執行：

```powershell
python python_pipeline\formal\gen_gelu_params.py --config canonical_experiments\extreme_wikitext2_sample120_layer2_hermite_erf_budget512\config.windows.json
python python_pipeline\formal\gen_witness_remainder.py --config canonical_experiments\extreme_wikitext2_sample120_layer2_hermite_erf_budget512\config.windows.json
```

若 Windows 預設 `python` 不是正確環境，請先啟用自己的 conda / venv，或改用實際 Python 路徑。環境需求請看 `ENVIRONMENT.md`。

其他 budget 只要替換 experiment path，例如：

```text
extreme_wikitext2_sample120_layer2_hermite_erf_budget8192
extreme_wikitext2_sample120_layer2_hermite_erf_budget32768
```

產生後應該會看到：

```text
lut.json
witness.json
approximation_metadata.json
```

其中 `approximation_metadata.json` 可用來取得 local approximation error，對應論文中的 approximation accuracy 相關表格。

## 2. 實驗一：GPT-2 推論穩定性與 Table Rows 分析

對應論文：

```text
表 4-4 GPT-2 推論穩定性結果
表 4-5 GPT-2 推論穩定性與 observed largest-range input coverage 下的 table rows
表 4-6 推論穩定設定下的 proving cost
```

目的：確認將 GPT-2 的 GELU 換成 Hermite-LUT budget512 或 ZKTorch-style sf8 後，推論結果是否仍接近 exact-erf baseline。

主要判斷標準：

```text
perplexity 相對變化率 <= 0.1%
last-token top-1 match rate >= 0.99
```

輔助指標：

```text
mean KL
last-token KL
top-k overlap
mean delta NLL
```

### 2.1 準備 GPT-2 與 Dataset

請先依照 `ENVIRONMENT.md` 下載或準備本地 GPT-2：

```text
my_local_gpt2/
```

本節以 WikiText-2 raw test 作為主要範例：

```text
dataset/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw
```

程式會跳過空行與 section headings。論文環境中，完整 test split 經過過濾後共有 `2185` 筆 evaluation texts。

### 2.2 Hermite-LUT GPT-2 Eval

使用論文全 layer 推論實驗的 budget512 Hermite-LUT 設定：

```text
canonical_experiments/hermite_erf_budget512_full_layer/config.windows.json
```

這個 GPT-2 evaluation 需要 `lut.json`，但不需要 `witness.json`。先產生對應 LUT：

```console
python python_pipeline/formal/gen_gelu_params.py --config canonical_experiments/hermite_erf_budget512_full_layer/config.windows.json
```

第一次測試建議先只跑 10 筆，確認模型、LUT、dataset 與 evaluator 都能正常載入：

```console
python python_pipeline/formal/evaluate_gpt2_zk_gelu.py --config canonical_experiments/hermite_erf_budget512_full_layer/config.windows.json --model my_local_gpt2 --tokenizer my_local_gpt2 --baseline-activation erf --dataset-file dataset/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw --max-samples 10 --progress-every 1 --output runs/gpt2_eval/hermite_budget512_wikitext2_smoke.json --local-files-only
```

Smoke test 成功後，再執行完整 WikiText-2 test evaluation：

```console
python python_pipeline/formal/evaluate_gpt2_zk_gelu.py --config canonical_experiments/hermite_erf_budget512_full_layer/config.windows.json --model my_local_gpt2 --tokenizer my_local_gpt2 --baseline-activation erf --dataset-file dataset/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw --max-samples 100000 --max-length 64 --patch-layers all --progress-every 50 --output runs/gpt2_eval/gpt2_wikitext2_erf_baseline_full_eval.json --local-files-only
```

`--max-samples 100000` 是為了讀完整檔案；實際有效 sample count 應為 `2185`。Hermite simulation 內含逐元素整數插值，完整 evaluation 可能需要較長時間。

### 2.3 ZKTorch-style GPT-2 Eval

ZKTorch-style sf8 使用相同 WikiText-2 與 exact-erf baseline：

```console
python python_pipeline/formal/evaluate_gpt2_zktorch_gelu.py --sf-log 8 --model my_local_gpt2 --tokenizer my_local_gpt2 --baseline-activation erf --dataset-file dataset/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw --max-samples 100000 --max-length 64 --patch-layers all --progress-every 50 --output runs/gpt2_eval/gpt2_zktorch_sf8_wikitext2_erf_baseline_full_eval.json --local-files-only
```

請注意：和 ZKTorch-style 比較時使用 `--baseline-activation erf`，避免混入 tanh/erf activation-form drift。

### 2.4 結果檔

這次重跑的輸出在：

```text
runs/gpt2_eval/
```

`runs/` 已由 `.gitignore` 排除。論文既有結果保留在 `results/gpt2_eval/`，可用來比對，不會被重跑指令覆蓋。

JSON 中請優先看 `aggregate` 欄位，例如：

```text
sample_count
mean_kl
last_token_top1_match_rate
mean_baseline_nll
mean_patched_nll
mean_delta_nll
mean_baseline_ppl
mean_patched_ppl
```

## 3. 實驗二：相同 Table Size 下的 Approximation Accuracy 與 Proving Cost 比較

對應論文：

```text
表 4-7 相同 table size 下的 approximation error 比較
表 4-8 相同 table size 下的 proving cost 比較
```

目的：在相同 table size 32768 下，比較 Hermite-LUT budget32768 與 ZKTorch-style sf8。

使用 input：

```text
observed largest-range GELU input
WikiText-2 sample 120, GPT-2 layer 2
196608 scalar GELU inputs
```

Hermite-LUT 使用：

```text
canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/
```

### 3.1 Hermite-LUT Approximation Error

先產生 LUT / witness / metadata：

```powershell
python python_pipeline\formal\gen_gelu_params.py --config canonical_experiments\extreme_wikitext2_sample120_layer2_hermite_erf_budget32768\config.windows.json
python python_pipeline\formal\gen_witness_remainder.py --config canonical_experiments\extreme_wikitext2_sample120_layer2_hermite_erf_budget32768\config.windows.json
```

看：

```text
canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/approximation_metadata.json
```

### 3.2 Hermite-LUT Proving Cost

在 WSL、repo root 執行：

```bash
cd /mnt/c/ntnu/graduate_handover/research_handover
python3 rust_halo2/scripts/update_constants_from_config.py canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json
cargo build --release --bins --manifest-path rust_halo2/Cargo.toml
cargo run --release --manifest-path rust_halo2/Cargo.toml --bin production_prover_packed4 -- canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed4
cargo run --release --manifest-path rust_halo2/Cargo.toml --bin production_verify_packed4 -- canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/proof_packed4
```

論文主要使用 packed4 作為 Hermite-LUT prototype 的代表 layout。Row packing 細節請看第 5 節。

### 3.3 ZKTorch-style sf8

ZKTorch-style sf8 是論文中相同 table size 的 direct input-output lookup baseline：

```text
scale_factor_log = 8
CQ range = [-16384, 16384)
CQ table size = 2^15 = 32768
input count = 196608
activation reference = exact-erf GELU
```

完整 bundle、固定 upstream commit、`challenge_0018` 準備方式與檔案雜湊請看：

```text
zktorch_experiment/README.md
```

ZKTorch 的實際操作請依該 README 第 1 到第 4 節執行，包括固定版本、bundle 安裝、`challenge_0018` 與 sf8 cold/warm runner。本節只保留論文比較設定與參考結果，避免兩份文件的指令不同步。

論文使用的最新成功結果：

| run | ZKTorch total | setup + encode | prove | verify | wall time | result |
|---|---:|---:|---:|---:|---:|---|
| cold | 122.3749 s | 75.5915 s | 34.4735 s | 0.2137 s | 2:02.49 | success |
| warm | 54.9179 s | 8.7565 s | 34.5772 s | 0.2131 s | 0:55.06 | success |

```text
proof size = 335928 bytes
final accumulated proof size = 2184 bytes
max RSS ~= 266 MB
```

相同 input 下，sf8 對 exact-erf GELU 的 quantization error 為：

```text
max abs error = 0.003900104
mean abs error = 0.001031496
p99 abs error = 0.0026247451
```

sf8 cold/warm raw logs 與 `/usr/bin/time -v` 結果保存在 `zktorch_experiment/reference_results/`。只有 sf7 與 sf8 有完成且通過 verification 的 worst-case full-proof logs；sf17/sf18 是大型 server run 規劃，不應寫成已完成的 proof 實驗。

## 4. 實驗三：Same-Accuracy 下的 Table Size 分析

對應論文：

```text
表 4-9 Hermite-LUT budget32768 approximation error
表 4-10 ZKTorch-style 不同 scale factor 下的 approximation error
表 4-11 ZKTorch-style matching accuracy setting 的 table size 估算
```

目的：以 Hermite-LUT budget32768 的 high-accuracy result 作為 target，估算 ZKTorch-style direct lookup 若要達到相近 accuracy 需要多大的 quantization scale 與 table rows。

Hermite-LUT target accuracy 來自：

```text
canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/approximation_metadata.json
```

論文 target 大致為：

```text
max abs error ~= 2.274e-7
mean abs error ~= 6.335e-8
p99 abs error ~= 1.599e-7
RMSE ~= 7.531e-8
```

ZKTorch-style scale sweep：

```text
sf_log = 8, 12, 16, 18, 20
```

論文結論：

```text
sf_log ~= 22 才接近 mean / p99 accuracy，需要約 2^29 rows
sf_log ~= 23 才可能接近 max accuracy，需要約 2^30 rows
```

這一節重點是 table size analysis，不需要真的對 sf22 / sf23 執行 full proving cost measurement，因為 table size 已超出主要 local environment 可承受範圍。

## 5. 補充分析：Row Packing

對應論文：

```text
表 4-12 Hermite-LUT budget512 不同 packing factor 的 proving cost
表 4-13 Hermite-LUT budget32768 不同 packing factor 的 proving cost
```

目的：分析 Halo2 circuit layout 對 witness rows、k、proof size 與 proving time 的影響。Row packing 是 implementation optimization，不是本文主要演算法貢獻。

Layouts：

```text
unpacked: 1 GELU witness per row
packed2:  2 GELU witnesses per row
packed4:  4 GELU witnesses per row
packed8:  8 GELU witnesses per row
packed16: 16 GELU witnesses per row
```

### 5.1 Budget512 Row Packing

在 WSL、repo root：

```bash
cd /mnt/c/ntnu/graduate_handover/research_handover
python3 rust_halo2/scripts/update_constants_from_config.py canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/config.wsl.json
cargo build --release --bins --manifest-path rust_halo2/Cargo.toml
```

依序執行：

```bash
cargo run --release --manifest-path rust_halo2/Cargo.toml --bin production_prover -- canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/config.wsl.json canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/proof_unpacked
cargo run --release --manifest-path rust_halo2/Cargo.toml --bin production_prover_packed2 -- canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/config.wsl.json canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/proof_packed2
cargo run --release --manifest-path rust_halo2/Cargo.toml --bin production_prover_packed4 -- canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/config.wsl.json canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/proof_packed4
cargo run --release --manifest-path rust_halo2/Cargo.toml --bin production_prover_packed8 -- canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/config.wsl.json canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/proof_packed8
cargo run --release --manifest-path rust_halo2/Cargo.toml --bin production_prover_packed16 -- canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/config.wsl.json canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/proof_packed16
```

### 5.2 Budget32768 Row Packing

替換 config 與 proof output path：

```bash
python3 rust_halo2/scripts/update_constants_from_config.py canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/config.wsl.json
cargo build --release --bins --manifest-path rust_halo2/Cargo.toml
```

然後用相同的 prover bins：

```text
production_prover
production_prover_packed2
production_prover_packed4
production_prover_packed8
production_prover_packed16
```

結果整理請看：

```text
results/row_packing/
```

## 6. Timing 注意事項

- First run 會產生 `params.bin`，因此包含 SRS/params generation。
- Cached run 會讀取既有 `params.bin`，較適合比較 proving pipeline 的穩定時間。
- `keygen time` 是 circuit proving/verifying key generation，不是 SRS generation。
- `total time` 會包含 config/witness/LUT loading、artifact serialization 與 file I/O，因此不一定等於各階段時間直接相加。
- Timing 容易受背景程式、CPU power mode、WSL file I/O 影響；若要重跑論文表格，建議關閉其他 heavy jobs 並在相同環境下執行。



