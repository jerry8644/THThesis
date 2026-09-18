# GPT-2 全層 GELU 有上限誤差：加速版獨立規格審查

- 日期：2026-09-15
- 審查者：獨立 subagent `spec_review`
- 結論：**PASS（含兩程序分工最終重審）**。未發現阻擋本加速版實驗的規格或執行紀錄缺陷。
- 基準：`docs/research/2026-09-15-gpt2-gelu-bounded-error-spec.md` 與已審查原版。
- 本審查沒有啟動或恢復正式實驗，沒有執行 GPU 測試，沒有修改受審實作。
- 使用者已要求先提供新估時，獲得明確許可後才啟動加速版正式實驗；本報告不是啟動許可。

## 規格與原版差異核對

| 項目 | 結果 | 核對證據 |
|---|---|---|
| 原模型與全層誤差路徑 | PASS | core 的唯一行為變更是由 native 模組匯入 bounded_add；原 NumPy 版本改名保留供比較。原始 activation、12 層、float32、受擾動結果向後傳遞均不變。 |
| 視窗、資料與計分位置 | PASS | run 的 evaluate 沒有改變；完整原始 WikiText-2、1024 context / 512 stride、尾端涵蓋、第一詞元排除、同一目標位置同時計算 PPL 與 Top1。 |
| 原始參考與零誤差 gate | PASS | run 的 reference 保存與 epsilon=0 gate 未改變；仍要求 NLL 完全相同和逐位置 Top1 相同，才進入非零條件。 |
| 61 組條件及隨機配對 | PASS | 條件與 directions 函式未改變；CPU 執行緒只處理已生成陣列的不同區塊，不生成或重排亂數；沒有模型 batch 變更。 |
| 實際誤差上限 | PASS | C++ 保留 float64 加法、float32 儲存、TwoSum 邊界残值檢查、朝原值 nextafter 修正及逐元素再次稽核；禁止 fast-math / 浮點融合。 |
| 多執行緒彙整 | PASS | 每個元素只屬於一個連續區塊；elements / zero / repaired 使用整數加總；精確最大值用高位及殘值的字典序比較，沒有浮點加總順序差異。 |
| 指標、彙整與圖表 | PASS | PPL 相對變化、Top1、10 seeds 的平均/樣本標準差/最小/最大與圖表產出完全沿用原版。 |
| 保存完整性 | PASS | 所有原始統計與每層精確最大誤差兩分量沿用；source_sha256 擴及 .cpp，bounded_add_backend 加入編譯與執行設定。 |
| resume 一致性 | PASS | 新 manifest 整體仍須與已保存 manifest 完全相等；來源程式、C++ 檔案、編譯旗標、編譯器版本、載入函式庫 hash 或 requested worker count 改變均會拒絕沿用舊結果。 |

## 實際 CPU 驗證

1. 執行 `GPT2_BOUNDED_THREADS=1 python -m unittest -v test_experiment`：**9/9 通過（最終版）**。
2. 其中新舊實作等價測試使用 20,000 組隨機 float32 位元模式（排除非有限值），另加極小正負值及正負零；檢查 1、2、4、8 執行緒，7 個 epsilon，正、負及混合方向。所有儲存值以 uint32 逐位比較一致，全部稽核欄位完全一致。
3. 額外獨立核對非連續、三維陣列（3×5×4）及 4 個 epsilon，新舊實作儲存值與稽核相同。
4. 額外獨立核对 build_info：C++ source SHA256 與檔案一致、library SHA256 與實際檔案一致、必要編譯旗標存在；環境執行緒設定 1 改 8 時 build_info 的 threads 欄位改變，其他欄位保持相同。因此整體 manifest 比對會拒絕不同執行緒設定的續跑。

本次觀察到的建置：

- 編譯器：`/usr/bin/clang++`，`Apple clang version 21.0.0 (clang-2100.3.34.2)`。
- 旗標：`-std=c++17 -O3 -fno-fast-math -ffp-contract=off -pthread -dynamiclib`。
- 函式庫 SHA256：`03996f90c2d2ad0ed1208d16a01e5164abed2646ea557ed3e3639b6544f87025`。
- 測試執行緒數：1、2、4、8；正式數量待測速決定並固定。

## 審查限制與下一步

- 沒有在這次審查執行完整 GPT-2 / MPS 比較或正式 61 組實驗；端到端新舊一致性與速度由主代理的短程測量另外確認。
- CPU 測試通過不等於正式實驗已完成；正式仍須從新結果目錄保存 manifest、reference 並通過零誤差 gate。
- 本次只做靜態程式核對與小型 CPU 測試。未改動正式程序狀態。

## 兩程序分工最終重審

新增受審範圍：`parallel.py`、`assigned_conditions`、run 的分工參數與 manifest、分工測試及 README。

| 項目 | 結果 | 證據 |
|---|---|---|
| 60 個非零條件不重疊分工 | PASS | 以條件列表索引 round-robin 切分，2 個程序各 30 個非零條件；各自另有 1 組零誤差。 |
| 隨機方向與模型形狀 | PASS | 依然一次一個條件、一個視窗；seed/window/layer 配置沒有加入 worker 編號，不改變跨 epsilon 配對。 |
| 各程序獨立 gate | PASS | 每個 worker 沿用同一 run 流程，先原始參考與零誤差驗證；完成個別分工才可進入合併。 |
| 參考完全一致 | PASS | merge 檢查總 NLL、有效位置數、各視窗 NLL 及逐詞元 Top1 完全一致；不使用容差。 |
| 合併唯一零條件 | PASS | 驗證每份 zero_validation_passed、0% PPL 變化、100% Top1，並比對兩份零誤差 NLL 與稽核欄位；只複製第一份零條件。 |
| 完整 61 組 | PASS | worker 條件檔案集合須恰為其分配集合；非零重複拒絕；合併後必須恰為全部條件集合。 |
| 來源、設定與資料一致 | PASS | 比對 worker manifest 全欄位，僅排除 shard_index、condition_count、assigned_conditions 這些允許不同的分工欄位。C++、Python、binary、裝置、精度、執行緒、模型及資料指紋均參與比較。 |
| 重啟與失敗處理 | PASS | 父程序核對 parallel_config，worker 照常核對完整 manifest；worker 非零退出會令父程序標記失敗並停止其他 worker；無放寬原零誤差 gate。 |
| 保存與彙整 | PASS | 保留各 worker 完整原始輸出；合併前逐檔驗证 worker 指紋，再保存合併 manifest 與 worker manifest 指紋；根目錄結果指紋也涵蓋合併後的 conditions/*.json；完整隨機 seeds 合併後才生成總彙整。 |

額外獨立 CPU 合併測試（臨時合成測試資料，沒有模型推論）：

1. 兩份分工資料合併成功，得到完整 **61** 個唯一條件且零誤差只一個。
2. 下列 **7** 種失敗情境全部正確拒絕：來源指紋不同、參考 NLL 不同、參考 Top1 不同、缺條件、零誤差 gate 未通過、worker 狀態失敗、結果檔案指紋不符。
3. 合成測試只檢查合併與拒絕邏輯，沒有代替真實 GPT-2 小型整合或正式實驗。

README 已澄清 `--device cpu` 適用於直接執行 `run.py`。目前審查未發現阻擋缺陷；正式加速版仍須等使用者收到新估時後明確允許。

## 受審檔案 SHA256

- `src/experiments/gpt2_gelu_bounded_error_fast/core.py`：`c94928870056f25e58fd0afc1dcb36496349fba1562fafcde6ba4ecd2ad26210`
- `src/experiments/gpt2_gelu_bounded_error_fast/run.py`：`baef8739f06d39b76a162fb487788242ad294d52f3068b3f93f5e53612fe71de`
- `src/experiments/gpt2_gelu_bounded_error_fast/native.py`：`7bfc468506ab39e16526544f17df920d2afce7ba732dbcff5fcb566a7923c406`
- `src/experiments/gpt2_gelu_bounded_error_fast/native.cpp`：`7f2c6b25de2fc0002d963d026e8be4356d8f6d7d8d9a69846d9e2a820de06b19`
- `src/experiments/gpt2_gelu_bounded_error_fast/parallel.py`：`9faa9225893786b78f0074d4cbd7a247fd09ee3489a5e7caa5e7155204fab64d`
- `src/experiments/gpt2_gelu_bounded_error_fast/test_experiment.py`：`e97132d3b4767f50518e22eced6126dfae4b748bba272ed6759d88cc46676009`
- `src/experiments/gpt2_gelu_bounded_error_fast/README.md`：`5e471d7c73d2985bedfcb16c5853d39009b60b7bf414bc00e9c14acd784ef769`
