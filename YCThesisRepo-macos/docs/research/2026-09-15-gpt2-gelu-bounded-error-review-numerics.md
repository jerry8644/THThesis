# GPT-2 GELU bounded-error 數值審查

- 日期：2026-09-15
- 最終結論：**PASS。首次審查的數值邊界缺陷已修正，獨立重審通過。**
- 範圍：`core.py`、`run.py`、`test_experiment.py` 對實驗規格第 2–4、8 節的數值正確性；未執行正式完整實驗。
- 審查方式：獨立閱讀、重跑 6 個現有測試、額外精確有理數比較；未修改實作。

## 首次審查缺陷與修正歷史

### float64 差值仍可能把真正超限的誤差捨入回上限

位置：修正前 `src/experiments/gpt2_gelu_bounded_error/core.py:49`–`56`。以下敘述保留首次 FAIL 的原因；最終版本已修正。

當原值與擾動後值的量級差距很大，兩個 float32 儲存值的差不一定能由單一 float64 完全表示。目前只有 `abs(difference) > epsilon` 才向內修正，因此比較本身仍可能掩蓋超限，違反規格第 3.2 節。

可重現案例：

```python
original = np.array([-1e-30], dtype=np.float32)
epsilon = 2**-10  # 0.0009765625，合法額外測點
output, audit = bounded_add(original, epsilon, 1)
exact = Fraction(float(output[0])) - Fraction(float(original[0]))
assert exact > Fraction(epsilon)
```

實際回傳 `output = 0.0009765625`；`audit` 記錄 `max_actual_error = epsilon`、`repaired_elements = 0`。然而精確差值比上限多 `1.0000000031710769e-30`。超限很小，但本研究明確要求不能由檢查本身的捨入掩蓋超限。

初始五個非零測點的下列測試未出現此缺陷；案例影響目前接受任意正數的 `--epsilons` 與規格允許的後續加密測點。

建議以 error-free TwoSum 保存 float64 差值的高、低兩部分。在高部分的絕對值恰好等於 epsilon 時，再用低部分的方向判斷是否實際超限；修正後以同樣方式確認。加入上述精確有理數回歸測試後重新審查。

**修正確認：**最終版本新增 `difference_residual` 與 `exceeds_bound`，以 TwoSum 恢復相減時遺失的殘差。修正前、後都使用完整邊界判斷；最大誤差以 `max_actual_error` 加 `max_actual_error_residual` 兩部分保存，跨視窗最大值以高、低部分成對比較。正負方向的原案例均已修正並納入回歸測試。

**另項改善：**原 `condition_id` 的 `.8g` 會讓非常接近的額外 epsilon 共用檔名；已改用 `repr(float(epsilon))`。已確認 `1e-6` 與 `1.000000001e-6` 的檔名不同。

## 已通過的檢查

1. 原始 GELU：wrapper 直接呼叫原有 activation 模組 `self.original(x)`，未重寫 `gelu_new` 公式。
2. 全層傳遞：安裝前確認 12 層，逐層替換 activation；輸出照原模型路徑傳遞。現有小型 12 層模型測試證實第一層輸入相同，而其餘 11 層的實際輸入隨擾動改變。
3. float32 儲存：模型以 float32 載入；wrapper 確認 GELU 輸出 dtype，擾動後仍回傳 float32。
4. 一般捨入超限：使用 `np.nextafter` 朝原值方向移動一個 float32 可表示值，再重新計算差值。
5. 隨機方向：PCG64 的 SeedSequence 只包含亂數編號、視窗編號、層編號，不含 epsilon；C-order 陣列固定文字位置與維度。相同設定跨 epsilon 方向一致。
6. 零誤差關卡：未修改模型先評估，再逐層安裝 wrapper；epsilon=0 必須 NLL 總和完全相同且 Top1 陣列相同，否則停止非零條件。
7. 層級稽核：每層核對呼叫次數、元素數量，保存實際最大差值、零誤差比例及修正數量。
8. 條件：初始包含 1 個零誤差條件與 60 個非零條件；全正、全負、10 個隨機編號。

## 執行證據

- Python：`/Users/jerry/Desktop/THThesis/.venv/bin/python`。
- `python -m unittest discover -s src/experiments/gpt2_gelu_bounded_error -p test_experiment.py -v`：6 個測試全部通過。
- 獨立產生 30,000 個隨機 float32 bit patterns，排除非有限值，加入正負零及正負最小 subnormal；對初始六個 epsilon 分別使用全正、全負、固定隨機方向。
- 使用 `Fraction` 精確比較儲存前後值，共 **537,804** 個局部誤差檢查全部通過；過程涵蓋 **78,163** 次 `nextafter` 修正。
- 額外測點 `epsilon = 2**-10` 的上述案例可穩定重現缺陷，因此現有測試通過不足以授予最終 PASS。

## 修正後獨立重審

- 7 個現有測試全部通過，包含新增加的 float64 邊界回歸測試與條件名稱不碰撞檢查。
- 重新執行上述 bit-pattern 測試，除初始六個 epsilon，額外加入 `2**-10` 及 `float(np.float32(1e-6))` 兩個可精確表示的邊界測點。
- 共 **717,072** 個局部誤差由 `Fraction` 精確比較，全部符合上限與指定方向；涵蓋 **121,697** 次向內修正。
- 每一批資料的最大精確有理數誤差，都與回報的 `max_actual_error + max_actual_error_residual` 精確相同；零誤差元素數量亦全部吻合。
- 未發現尚未修正的數值阻擋問題。PASS 代表本審查範圍的程式可進入正式實驗，不代表已產生正式研究結果。

## 下一步

由主代理彙整其他 subagents 的審查，全部通過後執行正式完整實驗。

## 最終受審程式 SHA256

下列值與獨立重審通過時的程式相同；補寫報告時再次核對，未修改程式。

| 檔案 | SHA256 |
|---|---|
| `src/experiments/gpt2_gelu_bounded_error/core.py` | `bea3ad4a6e02489b92953e2272fa5be291c19af88f86180f7211c393fd8ba831` |
| `src/experiments/gpt2_gelu_bounded_error/run.py` | `1a0b0536138f84a776825e8716981a33de94a919c22a08a945755a4fc00b25dc` |
| `src/experiments/gpt2_gelu_bounded_error/test_experiment.py` | `cb101982e6c10fc40e3ed33cd401ccc2c5e87104a0f17d89adc488a44cd651f1` |
