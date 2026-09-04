# Config Generation Reference

這是一份 config 參數參考文件，不是 `QUICKSTART.md` 的下一個必要步驟。

若只是重跑論文主線，請直接沿著 `QUICKSTART.md` 從頭執行到 prover/verifier。只有要更換 input、table budget、fixed-point scale 或 activation 時，才需要回來查這份文件。

## 何時需要建立新 Config

以下情況需要使用 config generator：

- 使用新的 GELU input。
- 改變 Hermite-LUT / range table budget。
- 改變 `step_size`、`scale_in` 或 `scale_coeff`。
- 在 `erf` 與 `tanh` GELU 之間切換。

產生工具：

```text
scripts/new_canonical_experiment.py
```

## 前置條件

執行前，目標實驗資料夾必須已有 `input.npy`：

```text
canonical_experiments/<experiment_id>/input.npy
```

如何複製既有 input 或從 GPT-2 重新擷取，請看 `QUICKSTART.md` 第 1 節。

## 基本指令

以下是 budget512、exact-erf GELU 的範例：

```console
python scripts/new_canonical_experiment.py --experiment-id my_erf_budget512 --step-size 0.25 --scale-in-power 11 --scale-coeff-power 18 --target-activation erf --input-path canonical_experiments/my_erf_budget512/input.npy
```

執行後會產生：

```text
canonical_experiments/my_erf_budget512/config.windows.json
canonical_experiments/my_erf_budget512/config.wsl.json
canonical_experiments/my_erf_budget512/README.md
```

目前兩份 config 內容相同，且都使用 repo 相對路徑；檔名是為了相容既有流程而保留。

## 主要參數

| 參數 | 說明 |
|---|---|
| `--experiment-id` | 實驗資料夾名稱 |
| `--input-path` | GELU input 的 `.npy` 路徑 |
| `--step-size` | Hermite interpolation 的區間寬度 |
| `--scale-in-power` | `scale_in = 2^n` 的指數 `n` |
| `--scale-coeff-power` | `scale_coeff = 2^n` 的指數 `n` |
| `--target-activation` | `erf` 或 `tanh` GELU |
| `--input-range-low` | 近似範圍下界，預設 `-64` |
| `--input-range-high` | 近似範圍上界，預設 `64` |
| `--sample-count` | 使用的 input 數量，預設 `all` |
| `--overwrite` | 更新已存在的 config；不會刪除 input |

腳本會依參數計算：

```text
(hermite LUT 參數裡面 value 的量化參數) scale_in = 2^scale_in_power
(hermite LUT 參數裡面斜率的量化參數) scale_coeff = 2^scale_coeff_power
(量化過後的區間大小) scale_step = round(scale_in * step_size)
bias = abs(input_range_low) * scale_in
```

## 論文主線參數

| budget | step size | scale_in | scale_step | scale_coeff | target |
|---:|---:|---:|---:|---:|---|
| 512 | 0.25 | 2^11 | 512 | 2^18 | erf |
| 8192 | 0.015625 | 2^19 | 8192 | 2^26 | erf |
| 32768 | 0.00390625 | 2^23 | 32768 | 2^30 | erf |

budget8192：

```console
python scripts/new_canonical_experiment.py --experiment-id my_erf_budget8192 --step-size 0.015625 --scale-in-power 19 --scale-coeff-power 26 --target-activation erf --input-path canonical_experiments/my_erf_budget8192/input.npy
```

budget32768：

```console
python scripts/new_canonical_experiment.py --experiment-id my_erf_budget32768 --step-size 0.00390625 --scale-in-power 23 --scale-coeff-power 30 --target-activation erf --input-path canonical_experiments/my_erf_budget32768/input.npy
```

產生 config 後，請回到 `QUICKSTART.md` 第 3 節繼續產生 LUT、witness 與 proof。
