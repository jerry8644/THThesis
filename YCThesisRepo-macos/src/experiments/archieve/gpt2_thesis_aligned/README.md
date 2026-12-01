# 論文設定的 GPT-2 整數 Hermite PPL 與平均近似誤差

本實驗對齊論文的 WikiText-2 評估流程：移除空行與標題，每段獨立取前
64 個 token；2,185 段，共 113,711 個 next-token 計分位置。
參考模型為 erf GELU，替換模型的全部 12 層採整數 Hermite。
模型與 PPL 的每段交叉熵沿用 CPU float32，最後依計分位置數加權。

## 對齊標準與執行

先跑參考與 h=0.25，再檢查兩個 PPL 與論文原始結果的絕對差。
預設容差為 0.0001；使用者已明確接受本次容差 0.002。
若任一不通過，不執行 h=1、0.5。新執行必須用新目錄。

```sh
.venv/bin/python YCThesisRepo-macos/src/experiments/gpt2_thesis_aligned/run.py --alignment-tolerance 0.002 --output YCThesisRepo-macos/results/gpt2_thesis_aligned/2026-09-22-accepted
.venv/bin/python YCThesisRepo-macos/src/experiments/gpt2_thesis_aligned/figures.py YCThesisRepo-macos/results/gpt2_thesis_aligned/2026-09-22-accepted
```

第一次嚴格對齊結果保留在 `2026-09-22/`，包含失敗的 gate 與診斷。
接受容差不代表重現到小數六位，也未證明殘差確實來自特定版本或硬體。

## 整數尺度

固定輸入／輸出倍率 A=2048，S=A*h，C=S^2，bias=64*A。

| h | 格數 | S | C |
|---|---:|---:|---:|
| 1 | 128 | 2048 | 4194304 |
| 0.5 | 256 | 1024 | 1048576 |
| 0.25 | 512 | 512 | 262144 |

C 必須隨 S 改變，才符合原始整數求值公式。因此本實驗是固定輸入／輸出
解析度並保持原公式尺度一致的比較，不是所有量化參數都不變的單參數實驗。

查表由論文原始 `gen_gelu_params.py` 產生；輸入採 nearest-even 取整，
輸出採 full-remainder floor（向下取整）。事先計算全部 262,144 個整數域
輸出，以加速模型評估；每個輸出均與原 Python 整數模擬器完全核對。
另外核對 9,000 個取整邊界、相鄰浮點值與隨機輸入。
執行時監測每層呼叫與元素數，拒絕非有限值及超出查表域的輸入。

## 圖表定義

圖表是 [-5,5] 內每個 h 寬區間的均勻連續輸入平均絕對誤差：

`U = integral_a^b |integer_Hermite(round(2048*x)) - erf_GELU(x)| dx / h`。

包含輸入取整、端點與導數係數量化、輸出向下取整。
這與之前「未量化理想 Hermite」的圖不同，也不是以 GPT-2 活化值密度
加權的誤差。它不能直接推導 PPL。

對每個輸入取整小區間，以 GELU 原函數精確公式積分，並在函數極值及
誤差變號位置分段；每個小區間再用獨立數值積分核對。
浮點積分驗證紀錄存於 `figures/integration_validation.json`。

## 輸出

- `alignment_gate.json`：本次與歷史 PPL、殘差、容差及通過狀態。
- `results.csv`、`results.json`：PPL 與相對本次 erf 參考的變化量。
- `h*/config.json`、`lut.json`、`integer_outputs.npy`：每組實際設定與表格。
- `h*/validation.json`：逐值整數實作驗證。
- `h*.json`：每段損失、計分數與耗時。
- `figures/integer_uniform_mae_h*.png` / `.svg`：三張新版圖。
- `figures/uniform_integer_mae.csv`：圖表數值。

## 補算論文定義的 Top1 Match

```sh
.venv/bin/python YCThesisRepo-macos/src/experiments/gpt2_thesis_aligned/top1.py YCThesisRepo-macos/results/gpt2_thesis_aligned/2026-09-22-accepted
```

每段最後一個位置的最高機率 token 與同次 erf 參考模型比較，分母為2,185段，
包含只有一個 token、因此未計入 PPL 的段落。不是全部文字位置的一致率，
也不是對真實答案的準確率。補算時每段損失及整體PPL都必須與原結果完全相同。
模型檔、輸入及整數表先驗證指紋；每個替換層的呼叫及元素數也必須一致。
結果及各段最後預測保存於 `top1/`，既有PPL結果保留不覆寫。
