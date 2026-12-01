# GPT-2 全層 GELU bounded error 實驗

規格：`docs/research/2026-09-15-gpt2-gelu-bounded-error-spec.md`。

使用本機既有 GPT-2 權重與完整 WikiText-2 原始測試文字；不訓練、不使用 Hermite。
預設模型在 MPS（Apple GPU）以 float32 運算。原始 activation 模組在模型装置上計算後，
每個輸出都送 CPU，以 float64 相加、轉存 float32、逐元素檢查實際差值。
差值另以 error-free TwoSum 保留 float64 捨去的尾數，避免邊界超限被檢查本身掩蓋。
超限時用 `nextafter` 朝原值修正，再次完整檢查；沒有抽樣檢查。
所有後續層都收到正常模型路徑傳來的受擾動資料。

## 驗證

從本目錄執行：

```sh
/Users/jerry/Desktop/THThesis/.venv/bin/python -m unittest -v test_experiment
```

驗證目標涵蓋、尾端、精確誤差界、捨入修正、隨機方向配對、61 組條件、
指標正負號，以及小型 12 層 GPT-2 的零誤差和跨層傳遞。

## 正式執行

從專案根目錄執行；第一次輸出目錄必須尚不存在：

```sh
/Users/jerry/Desktop/THThesis/.venv/bin/python src/experiments/gpt2_gelu_bounded_error/run.py --output results/gpt2_gelu_bounded_error/2026-09-15-full
```

`--resume` 從完整完成的條件繼續；當前未完成條件會重跑。
程式、規格、資料、權重或設定不同時拒絕續跑。
`--smoke-tokens 1537 --epsilons 0.001` 只供小型整合驗證，不得當正式結果。
`--device cpu` 可以選 CPU，但必須另開結果目錄，整批條件固定裝置。

先保存原始參考，再執行唯一零誤差條件；必須逐詞元 Top1 完全一致及總 NLL 完全相等，
才會開始 60 個非零條件。視窗長 1024、步長 512；每個可預測詞元恰好計分一次。
不添加起始詞元、不補長度、不自行生成文字。重疊的前文仍參與各層計算及誤差加入。

隨機方向由 `PCG64(SeedSequence([seed, window_index, layer_index]))` 逐位置與維度產生；
亂數種子不含 epsilon。每個非零上限固定 seeds 0–9。

## 輸出

- `manifest.json`：實際版本、資料與程式 SHA256、裝置、精度、完整執行設定。
- `token_ids.npy`、`windows.json`：全部詞元序列與計分位置。
- `reference.json`、`reference_top1.npy`：原模型參考統計與每個位置的最高分詞元。
- `conditions/*.json`：每次 PPL、NLL、指標及所有層的實際誤差、零誤差比例。
  最大誤差另存 `max_actual_local_error_components`；兩個數字的精確和才是精確最大值。
  各層對應欄位為 `max_actual_error` 加 `max_actual_error_residual`。
- `results.csv`、`REPORT.md`：61 列主要結果，僅列帶正負號的 PPL 相對變化與 Top1 Match。
- `random_summary.json`：各 epsilon 的平均、樣本標準差（分母 9）、最小值、最大值。
- `*.png`、`*.svg`：兩個指標的關係圖，隨機條件繪製平均與樣本標準差。
- `status.json`：目前條件與視窗；僅 `state=completed` 表示全部完成。
- `artifact_hashes.json`：完成時的結果檔案 SHA256。

實驗不設 PPL 或 Top1 的通過門檻，不能推論所有有界誤差組合都具備相同結果。
初始結果完成後才判斷在哪些區域追加 epsilon，不能預設單調變差。
