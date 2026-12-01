# 大量輸入讓 Halo2 電路變高，可以借用哪些研究？

## 最貼近逐元素計算的是 ZKML

Chen 等人的 ZKML（EuroSys 2024）第 5.2 節直接示範如何在同一列處理多筆輸入。以 ReLU（負數變零，正數保留）為例，每兩欄放一對輸入、輸出，每對各自查同一張表。因此 8 個可用的運算欄能在一列檢查 4 個元素。假設原本每列處理一個元素，10,000 個元素的這一段可以排成 2,500 列。這是用論文方法算出的示例，整張電路還要容納固定表格和其他步驟。作者第 7 節對不同欄數模擬所需列數，估算證明時間，再選配置。[作者論文第 5.2、7 節](https://ddkang.github.io/papers/2024/zkml-eurosys.pdf) · [作者程式中每兩欄共用同一張表的實作](https://github.com/uiuc-kang-lab/zkml/blob/50d0cf30e2bbcb8b1f31839b775c1d018b720527/src/gadgets/nonlinear/non_linearity.rs#L27-L55)

能借用的是把每個元素的完整檢查並排。若既有 GELU 每筆要確認區間、分段多項式和整數取整，仍要替每筆保留這些約束。直接換成整個輸入輸出對照表，所需表列數取決於可取輸入值的數量。查詢變少列之後，這張表仍可能決定整個電路的最低高度。[ZKML 的查表與運算取捨，第 2、5 節](https://ddkang.github.io/papers/2024/zkml-eurosys.pdf)

## 大型實例是 ZK-IMG

Kang 等人的 ZK-IMG（2022 預印本）第 7.3 節把多個像素的局部運算橫排到同列，並依記憶體限制一起選擇列數與欄數。作者還舉出裁切影像的例子，讓下游運算直接引用原有儲存格，節省把同一像素再寫一次的成本。借到數值電路時，可先檢查資料載入是否單獨占了一段，以及下游能否直接引用已綁定的儲存格。[作者論文第 7.3 節，PDF 第 8 頁](https://arxiv.org/pdf/2211.04775#page=8)

## 若每筆包含多個連續步驟，可參考 Tabby

Liu 等人的 Tabby（OOPSLA 2025）找出重複執行的算式，合成 custom gate（自訂閘，用專用的多項式等式檢查這段運算），編譯到 Halo2。研究對象含內積與整數電路。可參考其方法，把每筆輸入內重複出現的數個步驟合併；論文沒有實測本專案的 GELU。該文定義的 table size 計算總儲存格，引用數字時須與列數區分。[作者論文第 4–6 節](https://chyanju.github.io/publications/oopsla25-tabby.pdf)

Halo2 的可用容量要同時容納所有欄，以 2^k 在每欄配置總列數，另需留協定保留列。橫向並排對逐元素運算有效；若單一公開輸入欄或固定查表仍有更高的列數，應一併量測。欄數也會影響證明成本。建議同一批資料比較並排前後的實際使用列數、最小 k、欄數、產生證明的時間與尖峰記憶體。[Halo2 官方電路模型](https://zcash.github.io/halo2/concepts/arithmetization.html) · [Halo2 官方證明結構](https://zcash.github.io/halo2/design/implementation/proofs.html) · [Halo2 實作的可用列檢查](https://github.com/zcash/halo2/blob/main/halo2_proofs/src/plonk/keygen.rs)
