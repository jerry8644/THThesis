# 30,000 筆互異輸入的 Halo2 排列

EZKL 作者的 `cartesian_coord` 依元素位置決定欄和列。在同一個區塊中，每列有 W 個運算欄，第 i 個元素進入第 i 除以 W 的餘數欄，以及第 i 除以 W 再無條件捨去的列。數值相不相同不影響排列。以 W=4 為例，單一連續資料區放下 30,000 個值需 7,500 列。這是儲存排列算例，整體高度仍由所有約束和表格決定。[EZKL 作者原始碼](https://github.com/zkonduit/ezkl/blob/e196b111c1bafaa61b92ae431cd3c3fe9371da05/src/tensor/var.rs#L318-L326)

ZKML 作者則把計算本身橫排。每一對輸入和輸出使用兩個欄位，針對每對建立獨立的 lookup（查表，核對這對數字出現在正確對照表中），所有欄對共用同一張表。四對結果每列需要八個相應的運算欄。若本地電路每筆另有區間、多項式或取整約束，須逐一保留。[ZKML 作者原始碼](https://github.com/uiuc-kang-lab/zkml/blob/50d0cf30e2bbcb8b1f31839b775c1d018b720527/src/gadgets/nonlinear/non_linearity.rs#L27-L55) · [EuroSys 論文第 5.2 節](https://ddkang.github.io/papers/2024/zkml-eurosys.pdf)

公開輸入要另算。EZKL 的 `new_instance` 建立一個 instance column（公開輸入欄，驗證者從這欄逐列取得公開值）。將其錨定到運算區時，第 i 筆的來源仍是原欄第 i 加起始偏移的列，目的才分散到不同運算欄。若 30,000 筆原值全部在同一公開欄逐列列出，該欄本身就要求 30,000 個可用列，k 至少 15。公開值分欄或改成驗證摘要需另外設計並保留公開聲明與資料的綁定。[EZKL 公開欄建立](https://github.com/zkonduit/ezkl/blob/e196b111c1bafaa61b92ae431cd3c3fe9371da05/src/tensor/val.rs#L390-L404) · [公開欄到運算欄的逐筆綁定](https://github.com/zkonduit/ezkl/blob/e196b111c1bafaa61b92ae431cd3c3fe9371da05/src/tensor/var.rs#L461-L471)
