# Environment

這份文件描述復刻實驗需要的環境。接手者只需要這份 `research_handover` repo；文件中的路徑都以 repo root 為起點。

## Windows / Python

Python 端主要負責：

1. 產生 experiment config。
2. 產生 Hermite LUT。
3. 根據 input 與 LUT 產生 witness / approximation metadata。
4. 選配：執行 GPT-2 evaluation、GELU input range analysis、LAMBADA / WikiText-2 相關分析。

### 必要 Python 套件

核心 Hermite-LUT / witness 產生流程需要：

```text
numpy
tqdm
```

如果要重跑 GPT-2 evaluation 或 dataset / activation range 分析，還需要：

```text
torch
transformers
datasets
```

如果要確認目前環境中的版本，可以執行：

```powershell
python -c "import numpy, torch, transformers, datasets, tqdm; print('numpy', numpy.__version__); print('torch', torch.__version__); print('transformers', transformers.__version__); print('datasets', datasets.__version__); print('tqdm', tqdm.__version__)"
```

若只跑 LUT / witness，不跑 GPT-2，則 `torch`、`transformers`、`datasets` 不一定需要。

## GPT-2 Model

GPT-2 evaluation 會用到 Hugging Face GPT-2 model 與 tokenizer。本 repo 的指令預設把模型放在 repo root 下的：

```text
my_local_gpt2/
```

如果還沒有這個資料夾，可以在有網路的環境執行：

```powershell
python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; model=AutoModelForCausalLM.from_pretrained('gpt2'); tokenizer=AutoTokenizer.from_pretrained('gpt2'); model.save_pretrained('my_local_gpt2'); tokenizer.save_pretrained('my_local_gpt2')"
```

下載完成後，資料夾大致會包含：

```text
my_local_gpt2/
├── config.json
├── generation_config.json
├── model.safetensors 或 pytorch_model.bin
├── merges.txt
├── tokenizer.json
├── tokenizer_config.json
└── vocab.json
```

之後若要離線重跑，請在 GPT-2 eval 指令使用：

```text
--model my_local_gpt2
--tokenizer my_local_gpt2
--local-files-only
```

## Dataset

若要重跑 GPT-2 evaluation，請使用 repo 內的 `dataset/` 資料夾。

目前 repo 內保留的 dataset 檔案包含：

```text
dataset/eval_texts/lambada_1000.txt
dataset/eval_texts/lambada_1000.metadata.json
dataset/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw
dataset/wikitext-2-raw-v1/wikitext-2-raw/wiki.train.raw
dataset/wikitext-2-raw-v1/wikitext-2-raw/wiki.valid.raw
```

用途大致如下：

```text
LAMBADA 1000 subset = GPT-2 inference stability evaluation
WikiText-2 raw test = GPT-2 evaluation 與 GELU input range analysis
```

若只重跑 canonical Hermite/Halo2 proof，則不需要 dataset，因為 canonical experiment 已經包含抽出的 GELU input：

```text
canonical_experiments/<experiment_id>/input.npy
canonical_experiments/<experiment_id>/input.metadata.json
```

## WSL / Rust

Rust/Halo2 prover 和 verifier 建議在 WSL 內執行。Windows 端主要負責產生 config、LUT、witness；WSL 端主要負責跑 Rust proof。

這個 repo 已經包含 Rust 程式碼：

```text
rust_halo2/
```

在 WSL terminal 進入 repo root：

```bash
cd /mnt/c/ntnu/graduate_handover/research_handover
```

因為 Rust 專案放在 `rust_halo2/` 裡面，不是在 repo root，所以執行 cargo 時要加上：

```bash
--manifest-path rust_halo2/Cargo.toml
```

build 指令：

```bash
cargo build --release --bins --manifest-path rust_halo2/Cargo.toml
```

跑 prover / verifier 時也一樣要加 `--manifest-path rust_halo2/Cargo.toml`。完整指令請看 `QUICKSTART.md` 或 `EXPERIMENT_REPRODUCTION.md`。

## Rust Constants

可以直接去看 `QUICKSTART.md`，裡面已經有指令了，但這裡補充一些背景。

Rust/Halo2 端會檢查 compile-time constants 是否和 config 對齊。不同 table budget / scale 參數會對應到不同的 Halo2 電路設定，所以每次切換不同實驗設定，請先更新 constants。

在 WSL repo root 執行：

```bash
python3 rust_halo2/scripts/update_constants_from_config.py canonical_experiments/<experiment_id>/config.wsl.json
cargo build --release --bins --manifest-path rust_halo2/Cargo.toml
```

常見錯誤：

```text
config mismatch
scale value mismatch
scale step mismatch
bias mismatch
```

通常代表忘記更新 Rust constants，或更新後忘記重新 build。
