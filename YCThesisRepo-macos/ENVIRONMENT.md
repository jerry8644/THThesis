# Environment

這份文件描述復刻實驗需要的環境。實際路徑可依機器調整。

## Windows / Python

原研究環境主要使用 Windows 上的 Anaconda `torch` environment：

```powershell
E:\Anaconda3\envs\torch\python.exe
```

常用 Python 套件：

```text
numpy
torch
transformers
datasets
tqdm
```

若要重跑 GPT-2 eval，通常需要本地模型：

```text
my_local_gpt2/
```

部分指令會使用：

```text
--model my_local_gpt2
--tokenizer gpt2
--local-files-only
```

## WSL / Rust

Rust/Halo2 端原本在 WSL 內執行。

常用工作目錄：

```bash
cd ~/zk_nonlinear/zk_gelu
```

這個交接包內的 Rust 程式碼副本在：

```text
research_handover/rust_halo2/
```

若要實際跑 Rust proof，建議仍在 WSL 中建立或同步到一個 Rust project 目錄，再執行：

```bash
cargo build --release --bins
```

## Windows 到 WSL 同步

同步腳本 ( 把 windows 內的資料同步到 wsl 內的資料夾 )：

```powershell
research_handover\scripts\Sync-GeluExperimentToWsl.ps1
```

注意：目前同步腳本仍以原 repo 的 `experiments/<ExperimentId>` 結構為主。如果改用 `research_handover/canonical_experiments`，可能需要調整腳本或先把實驗資料複製回 `experiments/` 標準位置。

## Rust Constants

Rust/Halo2 端會檢查 compile-time constants 是否和 config 對齊。因為不同的參數設定，對應的 halo2 電路也不一樣

每次切換不同 budget，請先跑：

```bash
python3 scripts/update_constants_from_config.py experiments/<experiment_id>/config.wsl.json
```

常見錯誤：

```text
config mismatch
scale value mismatch
scale step mismatch
bias mismatch
```

通常代表忘記更新 Rust constants。
