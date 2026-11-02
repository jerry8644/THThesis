# 取消純三次限制後：高引用研究如何用於 Hermite GELU 補償

查核日：2026-10-30（Asia/Taipei）。使用者已取消最後必須純三次；保留 Hermite lookup 的 GELU 改善目標、zkp 用途、學術來源限定。這次只做文獻與方案研究，沒有新增模型或電路實驗。

## 結論

優先以既有方法②「共用誤差形狀」為研究主線：Eckart–Young 的低秩近似提供最直接的數學依據；EIM/DEIM 提供選取代表點、離線建構與誤差放大的後續工具。再以同一格點、同一次數的高次 Remez 作最大誤差對照。不能將三次 Remez 與八次共用形狀的結果當成演算法本身的公平排名。

## 引用數核對

全部採 OpenAlex `cited_by_count`，2026-10-30 直接查詢，不混用 Google Scholar 或 Crossref 數字。這是該索引收錄的引用數，不是完整引用總數。原始欄位與更新日期另存 `2026-10-30-high-cited-hermite-citation-snapshot.json`。

| 論文 | 年份 | OpenAlex 引用數 | 用途 |
|---|---:|---:|---|
| Eckart & Young, The Approximation of One Matrix by Another of Lower Rank | 1936 | [3814](https://api.openalex.org/works/https://doi.org/10.1007/BF02288367) | 共用誤差形狀的直接低秩近似基礎 |
| Chaturantabut & Sorensen, Nonlinear Model Reduction via Discrete Empirical Interpolation | 2010 | [1937](https://api.openalex.org/works/https://doi.org/10.1137/090766498) | 由少量代表位置重建，分析選點造成的誤差放大 |
| Barrault, Maday, Nguyen & Patera, An ‘empirical interpolation’ method: application to efficient reduced-basis discretization of partial differential equations | 2004 | [1535](https://api.openalex.org/works/https://doi.org/10.1016/j.crma.2004.08.006) | 共用函數基底、代表點與離線／線上分工 |
| Berrut & Trefethen, Barycentric Lagrange Interpolation | 2004 | [1252](https://api.openalex.org/works/https://doi.org/10.1137/S0036144502417715) | 穩定建立與表示較高次補償多項式 |
| Nakatsukasa, Sète & Trefethen, The AAA Algorithm for Rational Approximation | 2018 | [419](https://api.openalex.org/works/https://doi.org/10.1137/16M1106122) | 可另研究有理函數補償，需處理分母 |
| Pachón & Trefethen, Barycentric-Remez algorithms for best polynomial approximation in the chebfun system | 2009 | [78](https://api.openalex.org/works/https://doi.org/10.1007/s10543-009-0240-1) | 仍是直接相關的最大誤差對照，不屬本表千次引用組 |
| Brisebarre, Muller & Tisserand, Computing Machine-Efficient Polynomial Approximations | 2006 | [52](https://api.openalex.org/works/https://doi.org/10.1145/1141885.1141890) | 係數可表示格式的約束最佳化，相關但非高引用主文獻 |

## 如何套用

保留原 Hermite H_i，將每格映射到 t∈[0,1]，計算 r_i(t)=GELU(a_i+h_i t)−H_i(t)。把各格在相同位置的誤差排成矩陣 E，行是格子、列是格內位置。

1. **Eckart–Young / SVD**：以截斷 SVD（奇異值分解,找出少數能代表多條曲線的共同形狀）得到 E≈AΨ。原研究的低秩最小平方結果可作「固定形狀數量下，樣本矩陣平方誤差最小」的依據。原文並未處理 GELU、Hermite 或 zkp。來源：[出版社原文頁](https://link.springer.com/article/10.1007/BF02288367)。
2. **把離散形狀變成小型公式**：將共同形狀擬合成 ψ_k(t)=t²(1−t)²P_k(t)。使用者既有版本的 P_k 是四次，所以最終最高八次。修正兩端的值及一階導數皆為零；這是此構造的直接代數性質，不是聲稱原論文使用同一公式。
3. **誤差分開檢查**：低秩截斷誤差、把共同形狀擬合成多項式的誤差、係數與乘加取整誤差。SVD 對離散平方誤差的最佳性不會自動保留為整格最大誤差最佳性；將形狀限制成端點消失的多項式後，也不能沿用未受限 SVD 的最優宣稱。
4. **EIM/DEIM 可選擴充**：若以後有大量格寬、格點或函數版本，可研究如何選少量代表位置建立／重建誤差。原 EIM 處理參數化 PDE；原 DEIM 處理非線性降階，並不是直接的 Hermite 補償論文。對目前固定六格，完整離線擬合已經便宜，未必需要加入選點機制。來源：[EIM 原論文](https://archive.numdam.org/item/10.1016/j.crma.2004.08.006.pdf)、[DEIM 原文頁](https://epubs.siam.org/doi/10.1137/090766498)。
5. **Barycentric / Chebyshev 供離線建表**：使用穩定的多項式表示及適當採樣節點，避免提高次數後引入不必要的數值不穩。建表完成可以轉成乘加求值形式；不能因重心表示外觀有分母，就認為最終多項式必須在 zkp 裡做變數除法。這篇改善的是插值的表示與求值穩定性，本身不提供「原三次 Hermite 固定條件下自動更準」的保證。來源：[Berrut–Trefethen 原論文](https://people.maths.ox.ac.uk/trefethen/barycentric.pdf)。

## 公平對照與目前建議

下一個研究對照應固定 U1 格點與顯示／評估範圍 [-2,4]，兩側方法都補償同一範圍，再比較：原三次 Hermite、既有三個共用形狀的八次版本、逐格八次 minimax（最小最大誤差,壓低整格最壞位置的誤差）版本。若要求接縫保持原值和斜率，再另列同樣限制的多項式對照。

原 Remez 論文處理一般次數 n，並不限三次；之前只跑了受限的三次候選。無約束逐格八次的最佳最大誤差，在精確實數下不會比同格八次共用形狀更差，因為後者是前者允許的候選之一。但逐格獨立係數的儲存、接縫、量化與證明成本可能不同，不能由這個誤差包含關係直接選出 zkp 最佳方案。來源：[Pachón–Trefethen 原文 §2](https://people.maths.ox.ac.uk/trefethen/publication/PDF/2009_132.pdf)。

對 zkp，SVD、找代表點與擬合均可在建表時完成。每次輸入只取合法係數並執行固定乘加，但仍要量測表格欄位、乘法與取整範圍檢查成本。因輸入各有自己的 t，共用形狀並不等於每個輸入免算。

若試 AAA（自適應有理近似,用分子除以分母描述曲線），可令 C≈r 為有理函數再加回 H。它不自動給出整個連續區間的最小最大誤差證書，且需另查極點與近似消去的零極點。分母也使 zkp 的非零條件與定點語義增加工作，所以暫列第二階段，不以引用數高就優先。來源：[AAA 原論文](https://people.maths.ox.ac.uk/trefethen/AAAfinal.pdf)。

定點係數可接著參考 [Brisebarre 等人 2006](https://perso.ens-lyon.fr/nicolas.brisebarre/Publi/TruncToms.pdf)，但係數受限的實數多項式最佳，不等於每一步取整後輸出最佳；須用真實電路運算重測。

## 使用範圍

這是把通用近似理論應用到使用者的 Hermite lookup 的研究設計，不聲稱上述論文已實測此 GELU 或 zkp 系統。引用多只支持其學術影響，不能替代本系統的誤差驗證或成本量測。
