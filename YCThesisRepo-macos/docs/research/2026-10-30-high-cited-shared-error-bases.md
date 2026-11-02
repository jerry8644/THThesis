# 用高引用研究改善 Hermite 的共用誤差形狀

查詢日：2026-10-30。範圍：U1 的 GELU Hermite lookup，使用者已取消最後必須純三次的限制；評估關心 `[-2,4]`。本文只使用原作者、學術出版社及學術索引。這是文獻與方法設計，沒有新增實驗，也沒有宣稱量測到新的改善倍數。

## 結論

既有方法②「用三個共用形狀補回各格的 Hermite 誤差」最直接的研究根據是 **Eckart–Young 的低秩逼近**。EIM 與 DEIM 是後續相關研究：從大量誤差曲線建立少量共用基底，再用少量取樣決定係數。它們不是原本就針對 GELU、Hermite 或 zkp 的補償公式，這裡的連結是將原論文的框架用在 Hermite residual（殘差,真正曲線減去目前近似的差）。

推薦順序：先建立 SVD 共用殘差基底的明確誤差分解，再比較固定三個或更多基底，以及較高次多項式的表示誤差。EIM 可當另一種選基底的方法；固定 GELU 各格的係數都能離線算好時，不必為了引用 DEIM 而增加線上步驟。

## 引用數與原始來源

所有引用數使用同一學術索引 **OpenAlex 的 `cited_by_count`**，不混用 Google Scholar 或出版社數字。索引收錄範圍不同會造成數字差異；高引用代表這些方法有廣泛研究基礎，不能直接證明對這個 GELU 設定最好。

| 研究 | 年份 | OpenAlex 引用數 | 對目前工作的用途 |
|---|---:|---:|---|
| Carl Eckart、Gale Young, *The Approximation of One Matrix by Another of Lower Rank* | 1936 | 3,814 | 既有 SVD 三個共用形狀的直接數學根據 |
| Maxime Barrault、Yvon Maday、Ngoc Cuong Nguyen、Anthony T. Patera, *An ‘empirical interpolation’ method: application to efficient reduced-basis discretization of partial differential equations* | 2004 | 1,535 | 依誤差挑選共用基底及插值點，適合當作替代基底建構法 |
| Saifon Chaturantabut、Danny C. Sorensen, *Nonlinear Model Reduction via Discrete Empirical Interpolation* | 2010 | 1,937 | 在離散取樣矩陣上，結合 POD/SVD 基底與少數取樣點重建 |

原始 API 回應保存於同目錄 [OpenAlex metadata JSON](2026-10-30-high-cited-shared-error-bases-openalex.json)。對應 API： [Eckart–Young](https://api.openalex.org/works/https://doi.org/10.1007/BF02288367)、[EIM](https://api.openalex.org/works/https://doi.org/10.1016/j.crma.2004.08.006)、[DEIM](https://api.openalex.org/works/https://doi.org/10.1137/090766498)。前者索引更新日為 2026-10-29；後兩者為 2026-10-28。

## 1. Eckart–Young：三個形狀為何有研究根據

DOI：`10.1007/BF02288367`。原刊 *Psychometrika* 1(3), 211–218，1936。已核對[學術出版社原文頁與摘要](https://www.cambridge.org/core/journals/psychometrika/article/abs/approximation-of-one-matrix-by-another-of-lower-rank/B29672E1EDD0FA1B7611D4DFAFC321B3)，全文受存取限制；出版社頁的 2025 上線日期不是研究首次發表年份。摘要明確是以最小平方誤差將矩陣近似成較低秩矩陣。

把第 i 格映射到 t∈[0,1]，定義 r_i(t)=GELU(a_i+h_i t)−H_i(t)，以相同 t 位置取樣，建立矩陣 E[i,j]=r_i(t_j)。SVD（奇異值分解,從很多曲線找出最能共同描述它們的少數形狀）給出

\[
E=U\Sigma V^T,\qquad E_r=U_r\Sigma_r V_r^T.
\]

在 rank≤r 的矩陣中，截斷 SVD 最小化離散 Frobenius 誤差，也就是所有格與取樣點的平方誤差總和；其平方誤差為被捨棄奇異值平方的總和。這是低秩逼近定理的標準寫法。每個 V 向量是一個共用誤差形狀，每格只需要 r 個權重。

**對目前方法的限制：**這個最優性不等於連續區間最大誤差最小，也不等於 PPL 最佳。r=3 是實驗選擇，不是定理保證足夠。若把離散形狀再擬合成多項式，會增加表示誤差；不能把截斷 SVD 的最優性直接套到最終多項式。

## 2. EIM：用誤差決定要加入哪個形狀

DOI：`10.1016/j.crma.2004.08.006`。*C. R. Acad. Sci. Paris, Ser. I* 339, 667–672。已閱讀 [MIT 原作者提供的完整論文](https://www.mit.edu/~cuongng/publication/pub1/pub1.pdf)。

EIM（Empirical Interpolation Method,從一族函數挑選少量代表形狀與取樣點）在論文 §2 用 greedy selection（逐步挑選,每次優先處理目前最難描述的函數）建立 q_m，接著將新基底的插值殘差絕對值最大位置選為新取樣點。論文原本處理參數化 PDE 的係數，不是 GELU。

本題可以把「格的位置與格寬」視為參數 μ，把局部座標 t 視為論文的 x，把 r_i(t) 視為函數族。於是

\[
r_i(t)\approx\sum_{m=1}^{r}\beta_{im}q_m(t),\qquad
B\beta_i=[r_i(t_1),\ldots,r_i(t_r)]^T,\quad B_{jm}=q_m(t_j).
\]

原論文證明 B 是對角為 1 的下三角矩陣，因此插值係數唯一。§3.1 的誤差界是最佳基底逼近誤差乘上 `1+Lebesgue constant`；取樣點可能放大誤差，因此不能宣稱 EIM 必然比 SVD 或每格 minimax 更準。§3.2 的額外一點誤差估計只有在額外假設下是嚴格上界，不能直接當作 GELU 連續區間誤差證明。

**實際用途：**與現有 SVD 三形狀做公平對照，固定相同基底數和最終多項式次數，測試 EIM 選出的形狀是否更能照顧最差格。各格 β 全部離線算完，線上只查表與代入多項式。若直接在線上使用含真實 GELU 的原始 snapshot 基底，會把原本要避免的 GELU 計算帶回來，所以需要另行近似基底。

## 3. DEIM：少量取樣重建，對固定 lookup 不一定必要

DOI：`10.1137/090766498`。*SIAM Journal on Scientific Computing* 32(5), 2737–2764。已核對 [SIAM 原文摘要](https://epubs.siam.org/doi/abs/10.1137/090766498)；出版社全文未能取得。下列公式另外核對[原作者 2009 年研究海報](https://www.cmor-faculty.rice.edu/~sc3/files/DEIMposterIMA09_sc.pdf)，不假裝已讀取 2010 全文。

DEIM（Discrete Empirical Interpolation Method,從離散資料選少數位置來重建整條曲線）以 POD/SVD 基底 U 配合選取矩陣 P，得到

\[
\widehat{r}=U(P^TU)^{-1}P^Tr.
\]

U 提供共用形狀，P^T r 只取部分位置的誤差。作者的 greedy 演算法逐次選擇基底插值殘差最大的座標，並保證 P^T U 可逆。原論文的目的是減少非線性降階模型的計算量；其 PDE/ODE 速度提升不能直接轉述為 Hermite lookup 或 zkp 的速度提升。

**實際用途：**如果未來要為大量不同函數、格寬或模型重新產生係數，少量取樣可能降低離線建表成本。對目前固定 GELU 的六個 U1 區間，各格係數能事先存好，DEIM 不一定讓線上電路更省。逆矩陣可完全離線預算，還要檢查條件數與量化誤差放大。

## 如何落到現有方法②

既有形式是

\[
\widehat f_i(t)=H_i(t)+w(t)\sum_{k=1}^{r}c_{ik}P_k(t),\qquad w(t)=t^2(1-t)^2.
\]

這個 w 會在兩端同時讓補償值與一階導數為零，因此保留原 Hermite 的端點值與斜率。若 P_k 是四次，總次數最高八次；解除純三次限制後，可以直接研究這個結構。此 bubble factor（邊界消失因子,讓新增補償在兩端自動歸零）的應用是針對本題的設計，並非上述論文已提出 GELU 的同一公式。

必須分清楚兩個不同自由度：r 決定共用形狀數量，P_k 的次數決定每個形狀能彎曲到多細。把 r 從 3 增加到 4 不一定增加多項式次數，但會增加每格係數；提高多項式次數不一定增加 r，卻會改變線上算術成本。

建議先直接擬合 w(t)P_k(t) 到 r_i(t)，避免在端點直接算 r_i/w 所造成的 0/0。若使用 r_i/w 建基底，需要用正確可去奇點極限處理端點。這兩種資料矩陣的最小平方權重不同，不可將它們當成相同的 SVD 目標。

把真實殘差寫成 r_i、理想共用基底重建寫成 s_i、可部署多項式寫成 p_i，則

\[
\|r_i-p_i\|_\infty\le\|r_i-s_i\|_\infty+\|s_i-p_i\|_\infty.
\]

第一項是形狀數量不夠造成的誤差，第二項是把形狀換成短多項式造成的誤差。zkp 的固定點量化、取整與有限域範圍還會增加另一層實作誤差。這個分解能避免看到最終誤差後，只盲目增加形狀或次數。

下一個合理實驗：在相同 `[-2,4]` U1 六格上，固定訓練點與獨立驗證點，比較原 Hermite、原方法②、SVD r=1/2/3/4 及不同基底多項式次數，再以每格最大絕對誤差與固定點實作成本決定取捨。若使用 minimax（最大誤差最小化,專門壓低最差位置的誤差）重新調整固定基底的係數，那是額外的最佳化步驟，不能說成截斷 SVD 已經自動完成。

本備忘錄沒有量測新的 error、PPL 或實際 zkp 成本。先前方法②的結果只可視為其既有設定的結果，不能直接當作新範圍、基底或量化設定的證明。
