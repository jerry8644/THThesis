# 不逐一重跑候選 interval 的條件式選參方案

日期：2026-09-08。固定要求：相對 exact-erf 基準，PPL 絕對相對變化 ≤0.1%，每段最後位置 top-1 一致率 ≥99%。

**可以把選參改成「基準資料＋經證明的模型誤差傳播界 → epsilon → interval」。** 關鍵前提是能取得不過度保守的傳播界；一回普通模型前推本身不足以得到它。本次只建立方案，未取得目前 GPT-2 的真實傳播界，不能給出已保證可用的數值 interval；沒有重跑模型或 proof（證明,供驗證者檢查的計算憑證）。

## 1. 固定基準與可證明的擾動模型

固定權重、exact-erf GELU、評估集、文字切段、有效預測位置及 token（文字單位,模型處理的一小段文字）權重；不以候選模型自己生成的不同文字比較。PPL（困惑度,衡量模型對真實文字有多難預測）採有效 token 加權平均損失後取指數；最後位置一致率按固定的 N 段等權計算。[既有指標與範圍](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/docs/research/2026-09-08-zkp-gelu-value-error-budget.md:76)。

將**所有層、所有 token 位置、所有分量**的 GELU 替換共同表示為

\[
\widehat f(u)=f(u)+e,\qquad |e|\le\varepsilon.
\]

這裡的 u 是受之前層擾動影響後的實際輸入，不只限於基準模型走過的輸入。設定分析半徑 R>0，對整個擾動網路證明：對每段 i、位置 t，以及所有 0≤epsilon≤R 的合法共同擾動，

\[
\|\widehat z_{it}-z_{it}\|_\infty\le G_{it}\varepsilon.
\]

logits（候選詞分數,模型給每個詞的未正規化分數）記為 z；G 是整個指定擾動域成立的最大放大倍率，不是單一輸入上的 gradient（梯度,只描述當下位置附近的變化率）。例如，可在此域上證明整個網路相對所有 e 的 Jacobian（偏導數矩陣,描述各擾動如何影響各輸出）的適當範數上界，再沿擾動路徑積分。不能只取得半徑 R 的輸出界 B(R)，就未經證明地假設 B(R)/R 在所有更小半徑仍是有效 G。

分析須包含 LayerNorm（層正規化,依當前資料的平均與分散程度調整值）、attention（注意力,依內容混合不同位置的資料）及其他運算在整個擾動域的狀態。量化與取整造成的 GELU 局部誤差須包含在 epsilon；若還要包含模型其餘浮點或量化運算誤差，必須另設誤差預算並重新傳播，不能默認此式已涵蓋。

## 2. 由兩項要求直接推出 epsilon

一次 baseline（基準模型評估,保存後續比較所需的原始結果）取得各段最後位置第一名與第二名的 margin（領先差距,第一名比第二名多出的分數）m_i。若要求嚴格數學保證，這些差距須是基準計算語義下的可靠下界，而非未控制誤差的浮點估計。

令 w_it≥0 是與 PPL 相同的有效 token 權重、總和為1，並令

\[
\overline G=\sum_{it}w_{it}G_{it},\qquad
\varepsilon_{\rm PPL}=\frac{\log(1.001)}{2\overline G}.
\]

理由：每個 token 的 NLL（負對數似然,預測正確文字所承受的損失）改變至多 2G_it epsilon；加權平均後，PPL 比值位於 [exp(−2Gbar epsilon), exp(2Gbar epsilon)]，所以上式是絕對相對變化 ≤0.1% 的充分條件。Gbar=0 時，此項不限制 epsilon。[NLL 與 PPL 推導](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/docs/research/2026-09-08-zkp-gelu-value-error-budget.md:132)。

對最後位置定義

\[
t_i=\frac{m_i}{2G_{i,\rm last}},\quad
k=N-\lceil0.99N\rceil+1,\quad
\varepsilon_{99}=t_{(k)},
\]

其中 t_(k) 是 t_i 升序排列後第 k 小的值。實作可用整數式 `k = N - (99*N + 99)//100 + 1`，避免浮點百分比的取整問題。G_i,last=0 代表 logits 完全不變，可令 t_i=∞；G_i,last>0 且 m_i=0 時令 t_i=0。

若 **epsilon < epsilon99**，至少 ceil(0.99N) 段滿足 m_i>2G_i,last epsilon，因此最後位置 top-1 不變。必須使用嚴格小於，等號可能讓兩候選並列。此結論只保證固定評估集的99%，不自動推廣至未見資料分布。

選定安全係數 0<alpha<1，設

\[
\boxed{\varepsilon_*=\alpha\min\{R,\varepsilon_{\rm PPL},\varepsilon_{99}\}.}
\]

只要 epsilon*>0，且實作局部誤差在所有可達輸入上不超過 epsilon*，兩項要求即獲得上述條件式保證。若 epsilon99=0 或上界太鬆導致無實作配置可用，只代表本證明方案未取得可用證書，不能反推實際模型一定不通過。

## 3. 再由 epsilon 反推 interval

對理想精確端點與導數的 Hermite 插值，令 c4=1/(96√(2π))，則可取

\[
\boxed{h\le(\varepsilon_*/c_4)^{1/4}.}
\]

目前實作若固定輸入尺度 A，依現行代數關係使用 S=Ah、C=S²，且符合最近取整產表、精確整數中間運算、正確區間與最後向下取整等條件，對原始實際輸入 u 的局部總誤差可用

\[
U(h)=c_4h^4+\frac{L_f+3}{2A}+\frac1{8A^2h},\qquad L_f\approx1.12890414518515.
\]

解一個 scalar inequality（單變數不等式,只需求 h 的可用範圍）`U(h) <= epsilon*`，再取符合 S、C、表格與整數規格的合法 h。U 是 h>0 上的嚴格凸函數，無限制連續域的最低點為 h0=[1/(32A²c4)]^(1/5)；若預算高於最低值，兩側求根可界定可用區間，再檢查離散合法配置。這是便宜的數值求根，不是逐一重跑候選 GPT-2。

此界是充分條件，不能保證找到實際模型可接受的最大 h；`U(h)>epsilon*` 也不證明真誤差必然超標。若實際產表精度或求值規則不同，改用 c4h⁴+L_f delta_x+delta_V+h delta_D/4+E_eval，不能照搬理想半格誤差。合法表格範圍須包含上述共同擾動所能到達的 GELU 輸入。[原始公式與條件](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/docs/research/2026-09-06-hermite-floor-formula-audit.md:65)。

目前 A=2048、h=0.25 的原始輸入条件式上界為 0.0010243854508062；這個數字是局部數值上界，不是已求出的 epsilon*。本次未取得 G，因此不能斷言此配置一定通過上述證明。[既有配置代入](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/docs/research/2026-09-08-zkp-gelu-value-error-budget.md:51)。

## 4. 真正需要新增的工作與限度

真正瓶頸是建立能產生**正且實作可達的 epsilon*** 的 G。norm bound（範數上界,限制整組數值最多放大多少）、interval bound（區間上界,用包住所有可能值的範圍推算）或 LiRPA（線性鬆弛擾動分析,用有保證的線性界追蹤擾動）是可研究的工具；不代表現有 GPT-2、內部多處擾動與全部運算已由某工具開箱支援。

Lipschitz 與 margin 的關係可參考 [Lipschitz-Margin Training 原始論文](https://arxiv.org/abs/1802.04034)；一般計算圖的有保證擾動傳播可參考 [Automatic Perturbation Analysis 原始論文](https://arxiv.org/abs/2002.12920)。本筆記把這些方向用於內部 GELU 共同擾動；上面的 PPL、99%次序統計量與 U(h) 組合是本次推導，不能聲稱兩篇論文已直接提供此專案完整方案。

實作設計也可優先直接約束損失變化，以及原第一名相對每個其他詞的分數差；這可能比控制全部 logits 的最大變化更緊，但只是後續設計方向，不代表目前 GPT-2 已可直接執行。attention 會跨位置傳播誤差，G 不能只看同一位置。

這條路不需要逐個 h 重跑模型，但仍需基準評估與額外驗證分析；可能需調整 R 或細化上界，也不保證比模型掃描便宜。若再考慮 proof 成本，最粗 h 不自動最低成本，仍需按完整合法配置衡量。

已做：保存不逐個重跑候選模型的條件式推導。

是否成立：給定對完整擾動域有效的 G 與局部誤差界，公式成立；目前尚未取得這些 G。

下一步：先對目前 GPT-2 的所有 GELU 共同擾動建立一組有保證且可用的 G，才能填入真實 epsilon 與 h。
