# GPT-2 bounded GELU 加速版數值審查

- 日期：2026-09-15
- 最終結論：**PASS**。
- 審查範圍：`native.cpp`、`native.py`、`core.py`、`test_experiment.py`；後續擴充審查 `parallel.py` 與 `run.py` 分片流程。以已審查通過的舊版 `gpt2_gelu_bounded_error/core.py` 為數值對照。
- 本次只執行短 CPU 測試，未啟動或恢復正式實驗，未使用 GPU。
- PASS 僅代表本次程式數值審查通過；正式實驗仍須先向使用者報告估時並取得允許。

## 結論依據

1. **原始 arithmetic 相同。** 原值先精確轉為 float64，加上 double epsilon 乘正負方向，再儲存成 float32。`std::nextafter` 的兩個實參都是 float，使用 float32 向原輸出方向移動一個可表示值，與 NumPy 原版一致。
2. **編譯限制正確。** 實際編譯旗標包含 `-fno-fast-math`、`-ffp-contract=off`，禁止破壞 TwoSum 運算順序的浮點重組與乘加融合。使用 Apple clang 21.0.0。
3. **精確邊界檢查保留。** C++ 的 `residual` 與舊版 error-free TwoSum 計算順序相同；在 float64 高部分恰好等於 epsilon 時，用殘差方向判斷真正超限。向內修正前、後都執行相同檢查。
4. **最大值的高、低部分保留。** 每個 worker 以 `(max_actual_error, max_actual_error_residual)` 比較，主程序合併時也以同一順序比較；沒有平均或丟掉殘差。零誤差、修正數與元素數以整數相加。
5. **執行緒資料範圍正確。** 各 worker 處理 `[count*t/threads, count*(t+1)/threads)`，覆蓋全部元素且沒有重疊；各自寫入獨立輸出區段及獨立 Audit。全部 join 後才合併。建立 worker 失敗時先 join 已建立者再回報失敗。
6. **ctypes 與記憶體對應正確。** C++ struct 與 ctypes 欄位順序一致，整數為 uint64、浮點為 double、status 為 int；count 使用 size_t。原值與符號陣列先轉為 contiguous，呼叫期間由 Python 區域變數持有；輸出另行配置，返回後恢復原 shape。非連續切片已納入獨立測試。
7. **模型路徑未改變。** `core.py` 匯入 native `bounded_add`，並把原本函式保留為 `numpy_bounded_add`；後續新增 `assigned_conditions` 只分配完整實驗條件。隨機方向產生、原始 activation 呼叫、12 層傳遞及稽核彙整保持相同。

## 獨立執行結果

Python：`/Users/jerry/Desktop/THThesis/.venv/bin/python`。

### 既有測試

```text
python src/experiments/gpt2_gelu_bounded_error_fast/test_experiment.py -v
Ran 8 tests in 0.085s
OK
```

包含 1、2、4、8 個 worker 的 float32 輸出 bit-pattern 與完整 audit 字典比較；也包含精確 Fraction 邊界檢查、12 層小模型傳遞、零擾動及隨機方向配對。

### 直接與舊版檔案比較

另以 importlib 載入**舊版檔案本身**，避免只與複製到加速版的 reference 函式比較。測試包含：

- 1、3、8 個 worker；單元素與不能平均分配的 17 元素陣列。
- 隨機 float32 bit patterns、正負零、正負極小值、正負 float32 最大有限值、最小正 subnormal。
- 二維非連續切片，確認輸出形狀及順序。
- epsilon：`0`、`1e-6`、`1e-5`、`1e-4`、`1e-3`、`1e-2`、`2**-10`、`float(np.float32(1e-6))`、`1e-50`、`1e20`、`1e300`。
- 每組使用全正、全負與 int8 隨機正負。

**396 個條件、72,369 個輸出元素全部 bitwise 相同，完整 audit 字典全部相同。** 未發現阻擋缺陷。

## 後續分片與合併審查：PASS

本節涵蓋新增的 `parallel.py`、`core.assigned_conditions` 及 `run.py` 分片設定；native 核心未變。本次仍只執行 CPU 測試，沒有啟動模型評估或正式實驗。

- **完整條件分配：**每個 worker 先取得 epsilon=0 條件，再以切片分配非零條件；兩個 worker 各有 30 個不同的非零條件，合併後為 60 個非零條件與 1 個零條件，共 61 個。分片不切開視窗、不改 batch size，也不更動亂數方向座標。
- **reference 精確比較：**合併前確認所有 worker 的模型、資料、程式與計算設定一致；逐一比較 `nll_sum`、`count`、`window_nll_sums`，並以 `np.array_equal` 比較全部 reference Top1。
- **零誤差去重：**各 worker 自己通過零誤差關卡；合併時要求 0% PPL 相對變化及 100% Top1，並確認重複零條件的 NLL、逐窗 NLL、全部層級 audit 與最大誤差高低部分一致，再只保留一份。
- **精確最大誤差：**合併以 `Fraction(max_actual_error) + Fraction(max_actual_error_residual)` 比較每層上限，避免再次把微小超限捨入掉。條件 JSON 原樣複製，所以高、低部分及所有原始統計量都保留，沒有跨條件平均誤差。
- **完整性檢查：**要求 worker 完成、分片索引正確、預期條件集合完全吻合、來源檔案 SHA256 正確、每條件有效位置數正確、12 層及各層呼叫數正確。非零條件不得重複，合併集合必須恰好等於完整規劃集合。
- **合併副本追溯：**審查建議將根目錄 `conditions/*.json` 納入合併後的 `artifact_hashes.json`；最終 `parallel.py` 已採納並核對程式。

### 新版測試結果

9 個 unittest 全部通過（含新增的 1、2、3 個分片完整性測試；此次執行約 0.075 秒）。另以臨時資料夾建立純合成 worker 結果，直接呼叫 `parallel.merge`，不啟動 subprocess 或模型；圖表輸出在此獨立測試中暫以空函式替代。測試結果：

| 案例 | 結果 |
|---|---|
| 合法兩分片 | 成功合併 61 條件；每份條件 JSON 與來源 byte-for-byte 相同 |
| reference NLL 相差 `1e-12` | 拒絕，`Worker references differ` |
| reference Top1 有一項不同 | 拒絕，`Worker reference Top1 predictions differ` |
| 缺少一個非零條件 | 拒絕，`Worker has missing or unexpected conditions` |
| 來源檔案內容與 hash 不符 | 拒絕，`Worker artifact fingerprint mismatch` |
| 最大誤差高部分等於 epsilon、低部分為 `1e-30` | 拒絕，`Layer audit violates experiment requirements` |
| 兩份零條件的逐窗 NLL 不同 | 拒絕，`Zero condition differs across workers` |
| worker manifest 設定不同 | 拒絕，`Worker model/data/source/settings differ` |

合成測試使用的數字只供流程驗證，不是研究實驗結果。分片與合併的數值審查無未解決阻擋項；正式執行仍須使用者允許。

## 本次建置紀錄

- compiler：`/usr/bin/clang++`
- version：`Apple clang version 21.0.0 (clang-2100.3.34.2)`
- flags：`-std=c++17 -O3 -fno-fast-math -ffp-contract=off -pthread -dynamiclib`
- 產物 SHA256：`03996f90c2d2ad0ed1208d16a01e5164abed2646ea557ed3e3639b6544f87025`
- 產物：`src/experiments/gpt2_gelu_bounded_error_fast/__pycache__/bounded_add_2ed16804f0b1fd543e04.dylib`

## 最終受審程式 SHA256

| 檔案 | SHA256 |
|---|---|
| `src/experiments/gpt2_gelu_bounded_error_fast/native.cpp` | `7f2c6b25de2fc0002d963d026e8be4356d8f6d7d8d9a69846d9e2a820de06b19` |
| `src/experiments/gpt2_gelu_bounded_error_fast/native.py` | `7bfc468506ab39e16526544f17df920d2afce7ba732dbcff5fcb566a7923c406` |
| `src/experiments/gpt2_gelu_bounded_error_fast/core.py` | `c94928870056f25e58fd0afc1dcb36496349fba1562fafcde6ba4ecd2ad26210` |
| `src/experiments/gpt2_gelu_bounded_error_fast/test_experiment.py` | `e97132d3b4767f50518e22eced6126dfae4b748bba272ed6759d88cc46676009` |
| `src/experiments/gpt2_gelu_bounded_error_fast/parallel.py` | `9faa9225893786b78f0074d4cbd7a247fd09ee3489a5e7caa5e7155204fab64d` |
| `src/experiments/gpt2_gelu_bounded_error_fast/run.py` | `baef8739f06d39b76a162fb487788242ad294d52f3068b3f93f5e53612fe71de` |
| 對照：`src/experiments/gpt2_gelu_bounded_error/core.py` | `bea3ad4a6e02489b92953e2272fa5be291c19af88f86180f7211c393fd8ba831` |

## 下一步

由主代理彙整測速與其他審查，先報告預估實驗時間，等使用者允許後才能執行正式實驗。
