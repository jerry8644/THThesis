# Config Generation

這份文件說明如何在 `research_handover/` 裡產生新的 canonical experiment config。

正式交接流程使用 Python 版腳本：

```text
scripts/new_canonical_experiment.py
```

舊的 PowerShell 版 `scripts/New-CanonicalExperiment.ps1` 仍保留作為備用，但新接手者建議優先使用 Python 版。

## 1. 工作目錄

請先確認目前位於 `research_handover/`：

```powershell
pwd
```

應該看到類似：

```text
C:\ntnu\nonlinear\research_handover
```

如果不是，先切換：

```powershell
cd C:\ntnu\nonlinear\research_handover
```

## 2. 一個實驗需要哪些檔案

建立 config 前，需要先準備 input：

```text
canonical_experiments/<experiment_id>/input.npy
```

config generator 會產生：

```text
canonical_experiments/<experiment_id>/config.windows.json
canonical_experiments/<experiment_id>/config.wsl.json
canonical_experiments/<experiment_id>/README.md
```

之後 Python pipeline 會再產生：

```text
canonical_experiments/<experiment_id>/lut.json
canonical_experiments/<experiment_id>/witness.json
canonical_experiments/<experiment_id>/approximation_metadata.json
```

## 3. 建立 budget512 erf GELU config

先準備資料夾和 input：

```powershell
New-Item -ItemType Directory -Force canonical_experiments\my_erf_budget512
Copy-Item canonical_experiments\extreme_wikitext2_sample120_layer2_hermite_erf_budget512\input.npy canonical_experiments\my_erf_budget512\input.npy
Copy-Item canonical_experiments\extreme_wikitext2_sample120_layer2_hermite_erf_budget512\input.metadata.json canonical_experiments\my_erf_budget512\input.metadata.json
```

產生 config：

```powershell
E:\Anaconda3\envs\torch\python.exe scripts\new_canonical_experiment.py `
  --experiment-id my_erf_budget512 `
  --step-size 0.25 `
  --scale-in-power 11 `
  --scale-coeff-power 18 `
  --target-activation erf `
  --input-path canonical_experiments\my_erf_budget512\input.npy
```

成功後會看到：

```text
canonical_experiments/my_erf_budget512/config.windows.json
canonical_experiments/my_erf_budget512/config.wsl.json
canonical_experiments/my_erf_budget512/README.md
```

## 4. 目前主線 budget 參數

| budget | step size | scale_in | scale_step | scale_coeff | target |
|---:|---:|---:|---:|---:|---|
| 512 | 0.25 | 2^11 | 512 | 2^18 | erf |
| 8192 | 0.015625 | 2^19 | 8192 | 2^26 | erf |
| 32768 | 0.00390625 | 2^23 | 32768 | 2^30 | erf |

budget8192：

```powershell
E:\Anaconda3\envs\torch\python.exe scripts\new_canonical_experiment.py `
  --experiment-id my_erf_budget8192 `
  --step-size 0.015625 `
  --scale-in-power 19 `
  --scale-coeff-power 26 `
  --target-activation erf `
  --input-path canonical_experiments\my_erf_budget8192\input.npy
```

budget32768：

```powershell
E:\Anaconda3\envs\torch\python.exe scripts\new_canonical_experiment.py `
  --experiment-id my_erf_budget32768 `
  --step-size 0.00390625 `
  --scale-in-power 23 `
  --scale-coeff-power 30 `
  --target-activation erf `
  --input-path canonical_experiments\my_erf_budget32768\input.npy
```

## 5. 產生 LUT / Witness

建立 config 後，產生 LUT：

```powershell
E:\Anaconda3\envs\torch\python.exe python_pipeline\formal\gen_gelu_params.py --config canonical_experiments\<experiment_id>\config.windows.json --output canonical_experiments\<experiment_id>\lut.json
```

產生 witness：

```powershell
E:\Anaconda3\envs\torch\python.exe python_pipeline\formal\gen_witness_remainder.py --config canonical_experiments\<experiment_id>\config.windows.json --output canonical_experiments\<experiment_id>\witness.json --metadata-output canonical_experiments\<experiment_id>\approximation_metadata.json
```

## 6. 從 GPT-2 重新抽 GELU input

若要重新從 GPT-2 dataset 抽 GELU input，可參考：

```text
python_pipeline/formal/extract_gpt2_gelu_layer_input.py
python_pipeline/formal/analyze_gpt2_gelu_input_range.py
python_pipeline/formal/find_gpt2_widest_gelu_sample_layer.py
```

目前交接包已內建 extreme WikiText-2 input，因此新接手者可以先沿用既有 `input.npy` 熟悉流程。
