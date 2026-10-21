# GPT-2 Hermite step size 與 PPL

用完整 WikiText-2 raw test 比較原始 GPT-2、直接 erf GELU，及
step size = 1、0.5、0.25 的 erf GELU 分段三次 Hermite 近似。
全部 12 層都替換，後續層接收近似後模型真正產生的輸入。
不使用舊的固定活化輸入陣列估算 PPL。

## 計算設定

- 本機快取 GPT-2 權重與 tokenizer；完整原始測試文字，不刪標題或空行。
- 286,221 個 token；第一個沒有前文，其餘 286,220 個各計分一次。
- 前文視窗最多 1024、滑動步長 512；此步長與 Hermite step size 不同。
- 原版保留 `gelu_new` 的 tanh 公式；直接 erf 對照使用 `GELU(approximate='none')`。
- Hermite 範圍 [-64,64]，係數用 80 位精度建立，再存為 float32。
- MPS 裝置、float32 模型與近似運算、eager attention、關閉梯度及模型快取。
- 詞彙分數移到 CPU 後，以 float64 計算負對數似然。
- PPL = exp(所有計分位置的負對數似然總和 / 計分位置數)。
- ΔPPL = 近似模型 PPL − 參考 PPL；Δ% = (近似 / 參考 − 1) × 100%。
- 不做整數量化；輸入超出範圍或不有限時停止，不夾值或退回其他公式。

## 執行

在 `/Users/jerry/Desktop/THThesis`：

```sh
.venv/bin/python -m unittest discover -s YCThesisRepo-macos/src/experiments/gpt2_hermite_ppl -p test_evaluation.py -v
.venv/bin/python YCThesisRepo-macos/src/experiments/gpt2_hermite_ppl/run.py --output YCThesisRepo-macos/results/gpt2_hermite_ppl/2026-09-22-full
```

`--smoke-tokens 1537` 僅做小規模驗證，必須另設輸出目錄，不能當作完整測試結果。
`--resume` 先核對程式、模型、資料與設定，再重用已完成的整組結果。

## 驗證與產物

`test_evaluation.py` 檢查每個目標位置恰好計分一次，並使用小型高精度模型
將計分器與獨立的完整詞彙輸出／交叉熵寫法核對。
高精度避免不同矩陣形狀的 float32 捨入掩蓋位置或正規化錯誤。
正式模型仍使用 float32；每種 Hermite 另與高精度基底公式核對，
並核對所有層的呼叫次數與處理元素數。

- `results.csv` / `results.json`：PPL、兩個參考的絕對及百分比變化。
- `REPORT.md`：結果表格。
- 各條件的 JSON：全部視窗負對數似然、計數、層呼叫稽核、執行時間。
- `manifest.json`：資料、token、模型、程式指紋與套件版本。
- `*_coefficients.npy`：實際使用的近似係數。

對原版的變化同時包含 tanh→erf 與 Hermite 近似的影響；對直接 erf 的變化
才比較接近固定目標函數後的插值影響，仍包含 float32 計算差異。
結果只描述此模型、此資料與此評估設定，PPL 變化不等於正確率變化。
