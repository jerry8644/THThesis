# GPT-2 有界誤差實驗：加速修改與執行前估時

- 狀態：加速版短程驗證完成；正式加速實驗尚未啟動，必須等待使用者明確允許。
- 原正式程序已於 2026-09-15 21:32 暫停，先前結果保留。

## 修改

將 NumPy 多次掃描和暫存陣列改為 C++ 單次逐元素迴圈，以 4 個 CPU 工作執行緒並行。
保留 float32 儲存、float64 加法與 TwoSum 精確誤差邊界、nextafter 向內修正、所有逐元素稽核。
同時最多執行兩個模型程序，各以原本 batch size 1 處理分配到的 30 個非零條件。
兩者各自重新建立原模型參考並通過零誤差驗證；合併時要求參考 NLL、逐窗 NLL、Top1 完全一致。
合併只計入一個零誤差條件，最終仍是規格定義的 61 組，並保留每個程序的原始檔案。

## 短程實測

| 方式 | 工作量 | 時間 |
|---|---:|---:|
| 原始版本，單程序 | 32 視窗 | 25.86 秒 |
| 加速版，單程序、8 個 CPU 工作執行緒 | 32 視窗 | 7.03 秒 |
| 加速版，兩程序、各 4 個 CPU 工作執行緒 | 200 視窗合計 | 34.25 秒 |

以較長測速計算的總吞吐量約是原版的 **4.7 倍**。32 視窗配對的所有 NLL、Top1 與逐層完整誤差稽核完全一致。
25 組真實 GPT-2 小型整合的合併指標與逐層稽核，也全部和原始版本完全一致。
CPU 測試與獨立審查另驗證條件分配、精確數值邊界、零誤差去重、遺漏/錯誤資料拒絕、建置與輸出指紋。
此處的 25 組是短程驗證，不是完整資料的正式研究結果。

## 預估

- 初始 61 組：從獲准開始算起，約 **1 小時 40 分～2 小時 15 分**。
- 依初始結果追加 1–2 個測點：另約 **20～45 分鐘**。
- 含追加與整理：預留約 **2～3 小時**。

這是依短程實測的估計，會受到長時間運算速度與電腦其他負載影響。
測點與有效資料量、精度、原始 activation、亂數配置、全部誤差檢查均依原規格。
新加速版會重新建立參考，原版已跑數據保留但不混入新批次。

## 相關檔案

- `src/experiments/gpt2_gelu_bounded_error_fast/README.md`
- `docs/research/2026-09-15-gpt2-gelu-bounded-error-fast-review-spec.md`
- `docs/research/2026-09-15-gpt2-gelu-bounded-error-fast-review-numerics.md`
- `results/gpt2_gelu_bounded_error/optimization/benchmark_summary.json`
- `results/gpt2_gelu_bounded_error/optimization/smoke-parallel-final/`

## 等待批准的命令

```sh
/Users/jerry/Desktop/THThesis/.venv/bin/python src/experiments/gpt2_gelu_bounded_error_fast/parallel.py --workers 2 --native-threads 4 --output results/gpt2_gelu_bounded_error/2026-09-15-fast-full
```

使用者批准前，不恢復原程序、不啟動正式加速版，也不啟動定時續跑。
