# GPT-2：全部 GELU 替換成 Hermite 後的 input 分布

這個實驗重新執行 GPT-2，替換全部 12 個 `block.mlp.act`，收集替換後模型真正進入各 Hermite GELU 的 input。舊的原始 input 陣列只用於第一段文字的參考核對，不用來產生新版圖表。

## 層間資料路徑

上一層的 Hermite output 先經過 `c_proj`（線性投影,把通道數轉回模型所需大小）及 residual connection（殘差連接,把原有資料加回），再經過下一層的 attention（注意力,結合前文資訊）、LayerNorm（層正規化,調整數值尺度）與 `c_fc`（線性投影,產生該層 GELU 的 input），才進入下一個 Hermite GELU。

因此下一層 input **受到**上一層 Hermite output 影響，但兩者不直接相等。保留 GPT-2 原本的整條計算路徑及模型權重。

## 本次設定

- 目標函數：erf GELU；分段三次端點 Hermite，每格寬度 `h=0.25`，範圍 `[-64,64]`，共 512 格。
- 這是沿用既有主要實驗的設計預設。原附圖使用 tanh GELU，因此新舊差異同時包含目標函數由 tanh 改為 erf 的影響與 Hermite 近似的影響，不能全部歸因於 Hermite 插值誤差。
- 係數先用 80 位十進位精度產生，再存為 float32（32 位元浮點數,模型實際使用的有限精度數值）。模型與 Hermite 求值都用 float32，不是整個模型的任意高精度計算，亦未做整數量化。
- 範圍外或非有限 input 會停止執行，不會夾到邊界或改回原始 GELU。
- CPU（中央處理器,本機執行計算的處理器）、4 執行緒、`eager` attention、`eval()`、關閉梯度與模型快取。只略過最後不影響這 12 層 input 的詞彙預測輸出計算。
- 與附圖相同：兩組資料各取前 1,000 個非空文字行，每行最多 64 個 token（文字單位,模型一次讀取的一小段文字）；WikiText 標題行也保留。
- LAMBADA：63,985 token，12 層共 2,358,743,040 個 input。
- WikiText-2：42,980 token，12 層共 1,584,414,720 個 input。
- 全部 input 即時計數，沒有從 activation（活化值,神經網路中間運算的數字）抽樣；不另存約 15.8 GB 的逐值原始陣列。每層完整的分格計數與精確觀測最小／最大值另存。
- 圖表分格寬度為 0.05，與 Hermite 格寬 0.25 是不同設定。百分位數由 0.05 寬分格估計。

## 執行

從 `/Users/jerry/Desktop/THThesis` 執行，`--output` 必須是尚不存在的目錄：

```sh
.venv/bin/python YCThesisRepo-macos/src/experiments/gpt2_hermite_propagated/run.py --output YCThesisRepo-macos/results/gpt2_hermite_propagated/2026-09-15-erf-h0.25
```

可用 `--h 0.5`、`--h 0.125` 或 `--target tanh` 建立另一次實驗。`--limit 2` 僅供小規模檢查，正式圖使用預設 1,000 段。

## 驗證與輸出

- 獨立的 80 位精度 Hermite 基底公式核對全部格子的端點及內部位置；檢查非法 input 是否拒絕。
- 同一次執行中比較原模型与全部替換模型：第一層 input 逐位元相同，後續 11 層 input 與最終狀態改變。
- 單獨只替換第一層的介入檢查：確認影響確實傳到後續所有層。
- 每層呼叫次數與全部計數必須精確符合文字數及 `token 數 × 3072`。
- 原始保存資料未記錄完整套件／運算裝置版本；第一段文字與目前重跑原模型存在約 `1.94e-5` 以下的數值差異。保留完整差異紀錄，不聲稱與舊執行逐位元相同。

結果目錄包含：

- `hermite_gelu_curve_with_input_distribution.png`：與附圖同樣三區的正式圖。
- `hermite_gelu_curve_with_input_distribution.svg`：向量圖,放大不失真。
- `hermite_gelu_input_bin_counts.csv`：兩組資料合併全部層的分格計數。
- `*_histograms.npz`：每組資料全部 12 層的完整分格計數。
- `*_summary.json`、`summary.json`：整體及逐層範圍、百分位數與總數。
- `validation.json`：公式、傳遞與舊資料核對紀錄。
- `hermite_coefficients.npy`：本次使用的實際係數。
- `manifest.json`：資料與模型檔案指紋、完整文字／token 清單、設定、套件版本及輸出指紋。

此實驗描述 input 分布，不測量模型的預測正確率。

## 新舊圖外觀接近時的完整對照

`audit_paired.py` 會對原本全部 2,000 段文字重新做配對執行：每段先跑原始 tanh GELU，再以同一份模型權重及設定跑全部 12 層 Hermite GELU。

```sh
.venv/bin/python YCThesisRepo-macos/src/experiments/gpt2_hermite_propagated/audit_paired.py YCThesisRepo-macos/results/gpt2_hermite_propagated/2026-09-15-erf-h0.25
```

產物存入該結果目錄下新的 `paired_audit/`；既有目錄存在時拒絕覆寫。

- 對每個 input 直接配對比較，記錄每層平均／最大絕對改變量、改變比例與跨越 0.05 分格邊界的比例。
- 全部文字的第一層 input 必須與同次原模型逐位元相同。
- 重新產生的全部 24 組逐層分布必須與已交付圖表所用的數據逐格完全一致。
- 計數全部 Hermite 層的 output 呼叫；每組資料前兩段的全部 output 再用另一種多項式求值方式核對。
- `paired_input_difference.png` 單獨繪製差異；`per_layer_input_changes.csv` 保存完整逐層數字。

比較的是原始 tanh 與 erf 目標的 Hermite，不是固定目標函數後的純插值誤差，也不是模型預測正確率的評估。
