# GPT-2 全層 GELU 有上限誤差：獨立規格審查

- 日期：2026-09-15
- 審查者：獨立 subagent（分工代理,另外檢查實作的人）`spec_review`
- 結論：**PASS（最終修正版重審）**。本次審查未發現阻擋初始 61 組實驗的規格缺陷。
- 已重新核對 TwoSum 邊界修正、精確最大值保存及不碰撞的條件檔名；下列 SHA256 對應最終修正版。
- 基準：`docs/research/2026-09-15-gpt2-gelu-bounded-error-spec.md`
- 本報告只代表程式審查通過，不代表正式實驗已完成或指標符合任何品質門檻。

## 規格逐項核對

| 項目 | 結果 | 實作證據 |
|---|---|---|
| 完整測試文字與 tokenizer | PASS | 讀取指定原始資料的全部位元組，UTF-8 解碼；不添加特殊詞元、不截斷；只有明確啟用 smoke 參數才縮小資料，並保存標記。 |
| 1024 / 512 視窗、尾端與有效位置 | PASS | `windows` 用 previous_end 指向第一個尚未計分目標；首位置 1 起算；最後視窗涵蓋尾端。`evaluate` 將目標位置轉成前一個 hidden state 的 logits；assert 全部有效位置恰為 token_count - 1。 |
| PPL 與 Top1 同位置 | PASS | 相同 logits 及目標切片同時計算兩項指標；teacher forcing 使用固定資料前文；沒有自由生成。 |
| 原模型參考與零誤差 gate | PASS | 先跑未包裝模型，保存原始統計與 Top1；包裝後唯一 epsilon=0 條件須 NLL 總和完全相等且所有 Top1 相等，否則中止。續跑也查零誤差通過標記。 |
| 原始 GELU 與全層傳遞 | PASS | 保留每層原始 activation 並以該次實際輸入計算，再加入誤差；assert 12 層 gelu_new；逐層確認呼叫次數及元素總數。 |
| 有限精度實際誤差 | PASS | 以儲存後 float32 和同次原值的 float64 差值逐元素稽核；TwoSum 殘值檢查差值捨入恰落在 epsilon 的邊界；超限向原值 nextafter 修正；再檢查上限、有限性與方向；保存最大值的精確兩分量、零比例及修正數。 |
| 61 組初始條件 | PASS | 1 組零誤差，5 個預設非零 epsilon，各有全正、全負和 seeds 0–9，合計 61。 |
| 跨 epsilon 隨機方向固定 | PASS | PCG64 的 SeedSequence 僅含 seed、window、layer；shape 的 C-order 對應位置和維度，不含 epsilon。 |
| 指標公式 | PASS | 全部目標 NLL 加總後除總數；`expm1((NLL-NLL0)/N)` 計算帶符號 PPL 相對變化；argmax 固定最低索引；Top1 與參考而非正確標籤相比。 |
| 隨機彙整 | PASS | 每 seed 先獨立算指標，再對 10 次算平均、ddof=1 樣本標準差、最小及最大值。 |
| 輸出保存及關係圖 | PASS | 主表只列相對 PPL / Top1；原始 PPL、NLL、逐層誤差另存；兩張關係圖呈現全正、全負及隨機平均±樣本標準差，epsilon=0 用參考線。 |
| 可重現設定 | PASS | manifest 保存模型檔案及 revision、資料、tokens、來源程式的 SHA256，以及版本、裝置、精度、視窗、seed、deterministic 設定；續跑需 manifest 完全一致。 |

## 實際驗證

1. 既有測試：執行 `python -m unittest -v test_experiment`，最終修正版 7/7 通過。新增浮點邊界捨入回歸檢查及相鄰 epsilon 不覆蓋檔名的檢查；涵蓋視窗尾端、以 Fraction 獨立檢查儲存後誤差界、捨入修正、隨機方向、條件數、指標正負號及小型 12 層模型的零誤差和傳遞。
2. 獨立計分檢查：另建立小型 12 層 GPT-2，29 個輸入詞元、context=12、stride=6，共 4 視窗與 28 個有效目標；逐位置以標準模型輸出和 log_softmax 重新計算。Top1 全相同；NLL 差 7.91288812251878e-10，低於預先採用的 1e-7 數值比較容差。
3. 同一多視窗案例啟用 12 層包裝、epsilon=0 後，NLL 完全相等、Top1=100%，每層呼叫與視窗數一致。

獨立 oracle 初次使用 1e-12 容差時未通過，原因是標準 forward 計算全部位置的 LM head，而實作只計算尚未評分位置；float32 矩陣乘法形狀不同會帶來極小捨入差。這不改變實驗條件間共同計算路徑，沒有放寬程式內的零誤差 gate（仍要求完全相等）。

## 審查限制與後續

- 本審查未跑完整資料的正式 61 組實驗；正式執行仍須由零誤差 gate 與逐元素稽核決定是否可繼續。
- 規格第 8.5 節的追加測點需先看初始結果；目前程式提供 `--epsilons` 自訂測點，但沒有臆測需增加的區域。
- 未修改受審實作。

## 最終修正版重審補充

- 數值審查代理發現初版對額外二進位精確 epsilon 的特殊微小輸入可能被 float64 差值捨入掩蓋超限。最終版已加入 TwoSum 殘值檢查；本版 PASS 取代初版結論。
- `max_actual_local_error_components` 保存所有層精確最大值的兩個分量；各層保留 `max_actual_error` 和 `max_actual_error_residual`，README 說明需以精確和解讀，manifest 明確記錄檢查方式。
- `condition_id` 改用 float 的 round-trip 表示；原先 8 位有效數字造成非常接近的自訂測點可能共用檔名的情況已排除。讀寫條件和產出結果均使用同一函式。
- 視窗計分、參考與零誤差 gate、61 組條件、彙整與圖表規則未改變。

## 受審檔案 SHA256

- `src/experiments/gpt2_gelu_bounded_error/core.py`：`bea3ad4a6e02489b92953e2272fa5be291c19af88f86180f7211c393fd8ba831`
- `src/experiments/gpt2_gelu_bounded_error/run.py`：`1a0b0536138f84a776825e8716981a33de94a919c22a08a945755a4fc00b25dc`
- `src/experiments/gpt2_gelu_bounded_error/test_experiment.py`：`cb101982e6c10fc40e3ed33cd401ccc2c5e87104a0f17d89adc488a44cd651f1`
- `src/experiments/gpt2_gelu_bounded_error/README.md`：`80718918faa69c6dc8116505969cd045527dc394ead7a5ce07222c1fa017a978`
