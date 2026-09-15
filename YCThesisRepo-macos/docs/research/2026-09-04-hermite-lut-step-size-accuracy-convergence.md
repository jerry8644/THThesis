# Hermite LUT step size 是否有 accuracy 收斂點？

日期：2026-09-04

## 研究問題與範圍

問題是：當 Hermite LUT 的 step size (h) 持續縮小，是否存在某個正值 (h_*)，使 accuracy 從此不再提高？

本筆記只使用數學推導、論文、官方文件與原始 source code（原始碼,實際定義系統行為的程式），不使用專案內的量測數字。這裡把「accuracy」拆成三層，因為三層的答案不同：

1. exact arithmetic（精確算術,完全沒有量化與捨入）下，Hermite 對 activation function 的近似誤差；
2. fixed-point（定點數,用固定小數位的整數表示實數）實作的總數值誤差；
3. end-to-end model accuracy（端到端模型準確率,整個模型在資料集上的最終分數）。

## 直接結論

**有可能觀察到 plateau（平台期,縮小 (h) 但分數不再變），但沒有一個只由 Hermite interpolation 理論就能給出的通用正 step size。**

| 層次 | 是否有通用正收斂點？ | 可嚴格說明的結論 |
|---|---:|---|
| exact arithmetic 的 cubic Hermite error | 否 | 在 (f\in C^4) 且固定有界區間內，可證上界是 (O(h^4))；一般要到 (h\to0) 才趨近零。 |
| fixed-point Hermite LUT | 可能有實務 crossover（交會點,插值誤差降到其他誤差以下的位置） | coefficient、slope、input 與每次乘法／rescaling 的 quantization error（量化誤差,實數映射到離散值造成的差）可形成 error floor（誤差底線,再縮小 (h) 也難以降低的其他誤差）。但它依格式與演算法而定，不是 Hermite 的固定常數。 |
| finite benchmark 的 exact-match／top-1 accuracy | 必然是離散值，但 plateau 位置不通用 | (N) 筆樣本的 accuracy 只能以 (1/N) 為單位改變；只要縮小 (h) 沒讓任何 prediction（預測結果）跨過 decision boundary（決策邊界,兩個答案交換勝負的位置），分數就不變。 |
| perplexity／loss 等連續 metric | 不一定 | prediction 不變時，log-likelihood 仍可能改變，因此不能把 top-1 plateau 當成所有 metric 都已收斂。 |

### 三層 accuracy baseline

若要回答「accuracy 最後收斂到哪裡」，應先固定三個 baseline（基準線,用來分離不同誤差來源的比較對象）：

- \(A_{\mathrm{fp}}\)：原始 full-precision model（全精度模型,使用原生 activation 與原生數值運算）的 accuracy。
- \(A_{\mathrm{oracle}}\)：保留目標 fixed-point pipeline、input/output scale、rounding、rescaling 與其他 quantized operations，但 activation 由 high-precision oracle（高精度參考函數,直接計算目標 activation）產生後，再量化到與 LUT 相同的 output interface。它隔離「不是 Hermite interpolation 造成」的 fixed-point gap。
- \(A(h)\)：在完全相同 pipeline 下，改用 step size \(h\) 的實際 Hermite LUT。

因此應分別看

\[
A_{\mathrm{fp}}-A_{\mathrm{oracle}}
\quad\text{與}\quad
A_{\mathrm{oracle}}-A(h).
\]

第一項主要是 fixed-point pipeline 相對 full precision 的差；第二項才是 Hermite LUT 相對同一離散 interface 的 incremental gap（增量差距,換成 LUT 後額外出現的差）。即使 \(h\to0\)，也不能從 Hermite 理論假設 \(A(h)\) 會回到 \(A_{\mathrm{fp}}\)，因為 input、weight、intermediate rounding 與其他 quantized operations 的誤差仍存在。更精確的目標是讓 LUT 的逐輸入 outputs 或逐樣本 predictions 接近 \(A_{\mathrm{oracle}}\) 對應的 oracle system。benchmark accuracy 可能因 decision flips 偶然高於或低於任一 baseline，所以這三個 accuracy 數值不是彼此的數學 upper bound。

---

## 1. Exact arithmetic：沒有一般性的正 (h_*)

### 1.1 Cubic Hermite 的可證上界

在單一區間 ([x_i,x_{i+1}])、長度 (h=x_{i+1}-x_i) 上，若使用**精確的 endpoint values 與 endpoint derivatives**，而且 (f) 在該區間有連續四階導數，classical cubic Hermite interpolation（古典三次 Hermite 插值,以兩端函數值與斜率決定三次式）滿足：

\[
\lvert f(x)-H_i(x)\rvert
\le \frac{M_{4,i}}{384}h^4,
\qquad
M_{4,i}=\max_{\xi\in[x_i,x_{i+1}]}\lvert f^{(4)}(\xi)\rvert.
\]

這個 theorem（定理,在假設成立時可證明的命題）與 (1/384) 常數可直接見 [Amat et al., *Journal of Scientific Computing*, Theorem 1](https://link.springer.com/article/10.1007/s10915-023-02191-9)。同一篇論文也指出：若 endpoint derivative 不是精確值，要維持整體 (O(h^4))，derivative approximation 至少需達 (O(h^3)) 精度。

在固定 compact domain（緊緻區間,封閉且有界的輸入範圍）上，若 (M_4=\max |f^{(4)}|<\infty)，則全域 maximum absolute error（最大絕對誤差,所有合法輸入中的最壞差值）有：

\[
E_{\mathrm{Hermite}}(h)\le \frac{M_4}{384}h^4.
\]

所以把 uniform grid（均勻網格,每段寬度相同的切分）從 \(h\) 減半，**可證上界**縮小為原本的 \(1/16\)。這句只描述 upper bound（上界,保證不會超過的值），不等於每一次實際 maximum error 都必然嚴格下降。

換句話說，在 exact arithmetic、同一 smooth region 且 \(M_4\) 可視為相同時，step-halving 的 ideal error ratio（理想誤差比,縮小前誤差除以縮小後誤差）為

\[
\frac{E_{\mathrm{Hermite}}(h)}
     {E_{\mathrm{Hermite}}(h/2)}
\approx 16.
\]

對 theorem 的 upper bounds，這個比例恰為 16；對 actual errors 只能預期漸近接近 16，不能把偏離 16 自動判成錯誤，因為不同 interval 的 \(f^{(4)}\) 與誤差抵消可能改變實際比例。

### 1.2 為何不能從此推出正的「停止改善點」

只要 (M_4>0)，上式對任意 (h>0) 都仍有可縮小的 (h^4) 項。因此，在 exact arithmetic 與連續輸入域裡，一般結論是：

\[
h\to0 \quad\Longrightarrow\quad E_{\mathrm{Hermite}}(h)\to0,
\]

而不是「到某個正 (h_*) 之後 mathematically 不可能再改善」。

另外，(O(h^4)) theorem 也**沒有**宣稱 actual error 對每一組非巢狀網格都嚴格單調；它保證的是 asymptotic convergence rate（漸近收斂率,當 (h) 很小時誤差縮減的速度）。

### 1.3 必須保留的反例與條件

- **三次以下多項式是反例。** 若 (f^{(4)}\equiv0)，cubic Hermite 對 (f) 本來就 exact（完全相等）；所有 (h) 都已在 plateau。故「一定要縮到某個特定 (h) 才收斂」不是一般定理。
- **不夠 smooth（平滑,具有所需連續導數）的函數不適用 (O(h^4)) 結論。** 上述 theorem 明確要求 sufficiently smooth。GELU 的原始定義是 (x\Phi(x))，見 [Hendrycks & Gimpel](https://arxiv.org/abs/1606.08415)；SiLU 是 input 乘 sigmoid，見 [Elfwing, Uchibe & Doya](https://doi.org/10.1016/j.neunet.2017.12.012)。這兩個常用 activation 在任何固定有界區間都符合 smoothness 條件；但 tail policy（尾端策略,超出 LUT 主區間後怎麼處理）若使用 clamp 或不平滑切換，必須另算。
- **approximate slopes 可能破壞四階收斂。** 固定不變的粗糙 slope error 不自動滿足 (O(h^3))；不能只縮小 (h) 而假設仍保有 (h^4) rate。[同一 Hermite 論文的 Remark 1](https://link.springer.com/article/10.1007/s10915-023-02191-9)給出此條件。

---

## 2. Fixed-point：真正的 error floor 從哪裡來

### 2.1 Fixed-point 不是 real arithmetic

binary fixed-point format（二進制定點格式,用固定分母 (2^{f_b}) 的離散數表示值）的 representable values（可表示值,格式實際能存的數）間距為

\[
\Delta=2^{-f_b}.
\]

乘法後若要回到固定 fractional bits（小數位元,小數部分保留的 bit 數），需要 rounding（捨入,映射到附近可表示值）或 truncation（截斷,直接丟棄低位）；超出範圍還要選 saturation 或 wrap-around。這些是實作 relation（關係,電路實際證明的運算規則）的一部分，不是 Hermite theorem 的一部分。[Baranowski et al., *An SMT Theory of Fixed-Point Arithmetic*](https://soarlab.org/papers/2020_ijcar_bhlnr.pdf)正式定義了 fixed-point 的離散 rational set、rounding mode 與 overflow mode。

因此要分開比較：

\[
f(x)
\quad\text{vs.}\quad
H_h(x)
\quad\text{vs.}\quad
\widehat H_h(\widehat x),
\]

其中 (H_h) 是 real-valued Hermite polynomial，而 (widehat H_h) 是量化 coefficient、量化 slope、fixed-point evaluation 與 rescaling 後的實際函數。

### 2.2 一個可檢查的誤差分解

令 input quantization 後為 (widehat x)。在 normalized local coordinate（正規化局部座標,把每段輸入換成 (t\in[0,1])）下：

\[
H(t)=h_{00}(t)y_i+h_{10}(t)m_i+h_{01}(t)y_{i+1}+h_{11}(t)m_{i+1},
\]

其中 (m_i=h f'(x_i)) 是 scaled slope（縮放斜率,先乘上區間寬度的斜率）。若沒有 overflow，並假設：

- (f) 對 input 的 Lipschitz constant（Lipschitz 常數,輸入誤差最多被放大的倍率）是 (L_f)；
- input error 至多 (delta_x)；
- 每個 endpoint value 的量化誤差至多 (delta_y)；
- 每個 scaled slope 的量化誤差至多 (delta_m)；
- polynomial evaluation 與 rescaling 的總誤差上界是 (E_{\mathrm{eval}})；

則由 Hermite basis（Hermite 基底,組合兩端值與斜率的四個權重）在 (t\in[0,1]) 的界，可推得一個保守分解：

\[
\boxed{
E_{\mathrm{total}}(h)
\le
L_f\delta_x
+\frac{M_4}{384}h^4
+\delta_y
+\frac{\delta_m}{4}
+E_{\mathrm{eval}}
}
\]

這是本筆記由標準 Hermite basis 直接推導的 bound（界限,保守地包住所有誤差）：value basis 非負且相加為 1，而兩個 slope basis 的絕對值總和為 (t(1-t)\le1/4)。若實作儲存的是 unscaled slope (f'(x_i))，且其誤差是固定 (delta_d)，則 slope 項改為 (h\delta_d/4)，不再是固定 floor。也就是說，**是否有 floor 取決於實際儲存格式，不能只看 (h)。**

fixed-point error 需要沿著每次運算傳播，而不是只看最後一次 rounding；[Simić et al., *Tight Error Analysis in Fixed-point Arithmetic*](https://doi.org/10.1145/3524051)把 fixed-point program error 定義成 exact mathematical value 與 finite-precision result 的差，並逐運算處理 quantization、rounding、underflow 與 overflow。

### 2.3 可用的 crossover，不是硬性收斂 theorem

把暫時視為不依賴 (h) 的其他誤差合併成

\[
E_{\mathrm{floor}}
=L_f\delta_x+\delta_y+\frac{\delta_m}{4}+E_{\mathrm{eval}},
\]

令 Hermite term 與它相等，可得到設計估計：

\[
\boxed{
h_{\mathrm{cross}}
=\left(\frac{384E_{\mathrm{floor}}}{M_4}\right)^{1/4}
}
\]

當 (h\ll h_{\mathrm{cross}}) 時，繼續縮小 (h) 只會降低已經較小的 interpolation term；總誤差很可能由 fixed-point terms 主導。這就是實務上最合理的「收斂點」定義。

但它不是 universal threshold，原因包括：

1. (M_4) 隨 activation、domain 與 interval 改變；
2. (delta_y,\delta_m,E_{\mathrm{eval}}) 隨 fractional bits、rounding rule、evaluation order 與 coefficient representation 改變；
3. table 變大可能迫使 bit-width 或 rescaling policy 改變，使 floor 本身也跟著 (h) 變；
4. 上式是 upper-bound crossover，不保證 actual errors 不會互相抵消。

### 2.4 兩種真正的離散 plateau

**A. Input-grid plateau。** 若所有合法 inputs 本來就是間距 (Delta_x) 的 fixed-point grid，而且 LUT knots 與這些 inputs 完全對齊，當每個合法 input 都已成為 Hermite endpoint 時，real Hermite interpolation 在這些離散 inputs 上已沒有 interpolation error。再加入落在兩個合法 inputs 中間的 knots，對這個 legal domain（合法定義域,電路允許出現的全部輸入）不會再提供新的查詢點。

這個結論需要「grid 對齊」；只說 (h<\Delta_x) 並不充分。若 segment boundaries 未對齊，合法 input 仍可能落在 segment 內部。

**B. Circuit-function plateau。** 若兩個相鄰候選 (h_1,h_2) 在量化後產生相同 table entries、相同 segment selection 與相同 fixed-point outputs，則它們定義的是完全相同的離散函數；任何 deterministic evaluation（確定性評估,同輸入必得同輸出）都必然得到相同 accuracy。這是「真正不再改善」，但要比較整個離散 relation 才能知道，不能由 real-valued (h^4) 式單獨判定。

### 2.5 縮小 (h) 甚至可能讓 final error 變差

quantizer（量化器,把連續值映射到有限格點的規則）是 discontinuous（不連續,輸入只改一點但輸出可能跳一格）的。以 nearest-integer quantizer (Q) 為純數學反例：target 為 (0.49)，兩個 real approximations 分別為 (0.40) 與 (0.51)。後者的 real error (0.02) 明顯較小，但

\[
|Q(0.40)-0.49|=0.49,
\qquad
|Q(0.51)-0.49|=0.51.
\]

所以「real approximation 變好」不推出「quantized output 也單調變好」。這個反例不是宣稱特定 Hermite implementation 一定會惡化，而是排除任何無條件 monotonicity theorem（單調定理,保證 (h) 越小 final error 越小的命題）。

另一個風險是 coefficient basis。Hermite polynomial 若直接寫在全域 power basis（冪次基底,以 (1,x,x^2,x^3) 儲存係數），係數公式含 (h^{-2}) 與 (h^{-3})；[Amat et al. 的式 (10)](https://link.springer.com/article/10.1007/s10915-023-02191-9)可直接看到這些除數。當 (h) 變小而 word length 不變時，range growth、cancellation 或 overflow 風險可能增加。用 (t=(x-x_i)/h\in[0,1]) 並儲存 (h f'(x_i)) 可避免這個特定的 coefficient growth，但仍需分析其量化誤差。

---

## 3. End-to-end accuracy：為何會 plateau，但不能只由 (h) 推出

### 3.1 Finite accuracy 本來就是階梯函數

對 (N) 筆 evaluation samples（評估樣本,用來計算模型分數的固定資料），top-1 accuracy 可寫成

\[
\operatorname{Acc}(h)
=\frac{1}{N}\sum_{n=1}^{N}
\mathbf 1\!\left[\arg\max_j z_{n,j}(h)=y_n\right].
\]

因此它只能落在 (0,1/N,2/N,\dots,1)。在常用 LM evaluation 實作中，exact match 也是先做逐樣本 Boolean comparison，再取 mean；可直接見 [EleutherAI lm-evaluation-harness 的 `exact_match_hf_evaluate`](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/api/metrics.py)。

所以，只要一段 \(h\) 範圍內沒有任何樣本改變 prediction，accuracy 就完全不動。這個 plateau 可能遠早於 activation maximum error 停止改善。

但 **aggregate accuracy 相同不代表 predictions 相同**。例如兩個 \(h\) 都答對 \(N-1\) 題，前者可能錯第 1 題、後者錯第 2 題；兩者 accuracy 都是 \((N-1)/N\)，prediction vector（預測向量,逐樣本排列的全部答案）卻不同。故判定 model plateau 時至少要比較逐樣本 predictions、correctness vector（對錯向量,每筆資料是否答對）或其可重現 hash，不能只比較最後一個 accuracy 數字。

反過來，該 source code 也把 perplexity 定義為 mean log-likelihood 的 exponential；它不是逐樣本 0/1 indicator。故 top-1／exact-match 不動時，perplexity 仍可能持續變化。[同一原始碼](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/api/metrics.py)同時列出兩種 aggregation。

### 3.2 何時能「證明 prediction 已不會再變」

對某個樣本，令 reference model 的 winning logit（勝出分數,模型選中類別的未正規化分數）與第二名差距為 margin（邊界距離,第一名領先第二名的量）

\[
\gamma_n=z_{n,(1)}-z_{n,(2)}>0.
\]

若 Hermite LUT 造成的所有 logit perturbations（logit 擾動,近似造成的輸出分數變化）滿足

\[
\|\widetilde z_n-z_n\|_\infty<\frac{\gamma_n}{2},
\]

則原第一名最多下降該誤差、競爭者最多上升該誤差，兩者仍不會交換，prediction 因而可證不變。用 Lipschitz constant 與 classification margin 建立 perturbation-invariance certificate（擾動不變證明,保證小誤差不改變分類）的做法可參考 [Tsuzuku, Sato & Sugiyama, *Lipschitz-Margin Training*](https://arxiv.org/abs/1802.04034)。

若從被替換 activation 到 logits 的 amplification bound（放大上界,後續網路最多把誤差放大多少）為 (A_n)，activation error bound 為 (e(h))，則簡化的 sufficient condition（充分條件,滿足就能保證結果但未必必要）是：

\[
A_n e(h)<\frac{\gamma_n}{2}.
\]

若希望固定資料集的所有 reference predictions 都不變，可用最小 margin 與最大 amplification 做更保守的 certificate：

\[
A_{\max}\left(E_{\mathrm{floor}}+\frac{M_4h^4}{384}\right)
<\frac{\gamma_{\min}}{2}.
\]

在 (gamma_{\min}/(2A_{\max})>E_{\mathrm{floor}}) 時，解出：

\[
h
<
\left[
\frac{384}{M_4}
\left(
\frac{\gamma_{\min}}{2A_{\max}}-E_{\mathrm{floor}}
\right)
\right]^{1/4}.
\]

這是一個**條件式、充分但可能很保守**的 model-level threshold。若 floor 已大於允許的 logit error，則不論把 (h) 縮多小，這套 bound 都無法 certify（認證,用數學保證）prediction equivalence。

實際 Transformer 有多層、多個 activation sites、residual connections 與其他 quantized operations，誤差需逐層傳播或做等價性驗證。QEBVerif 把 quantized network 與 real-valued network 的 output difference 當成獨立 verification problem（驗證問題,要證明所有指定輸入都滿足的性質），而不是從單一局部量化誤差直接推定；見 [Zhang, Song & Sun, CAV 2023](https://faculty.sist.shanghaitech.edu.cn/faculty/songfu/publications/CAV23a.pdf)。

### 3.3 為何不能從 Hermite error 推出 benchmark accuracy 單調增加

- 較小的 activation error bound 只限制誤差大小，不決定每個 logit 改變的方向。某些原本正確的低-margin samples 可能翻成錯誤，某些原本錯誤的 samples 也可能意外翻成正確。因此 ground-truth accuracy 不必對 (h) 單調。
- 一個近似模型甚至可能在特定 benchmark 上偶然高於 reference model；所以「到達 reference accuracy」不是數學上的最高可能分數，只能解讀為「已 matching reference predictions」。
- 對 autoregressive generation（自回歸生成,前一個 token 會成為下一步輸入），一次 token choice 改變會使後續 states 與 margins 全部改變。要證明完整 generation 不變，需要逐步 margin／error certificate；單一 activation 的 (M_4h^4/384) 不足以推出。
- 在有限候選 (h) 上看到多次相同 accuracy，只證明那些測試點與該 evaluation set 上分數相同；它不證明中間所有 (h)、其他資料或 tail inputs 都已收斂。

---

## 4. 應如何定義與實作「收斂點」

建議不要找一個未加條件的 (h_*)，而是分成四個可操作門檻：

1. **Real interpolation target**
   
   找最大的 (h)，使 (M_4h^4/384\le\varepsilon_{\mathrm{interp}})。這是純 Hermite guarantee。

2. **Numerical crossover**
   
   以 (h_{\mathrm{cross}}=(384E_{\mathrm{floor}}/M_4)^{1/4}) 當作「再縮小已進入 diminishing returns（邊際效益遞減,多花成本只少降一點總誤差）」的估計。必須用實際 coefficient、slope、input、rounding、rescaling 與 overflow rules 重算 (E_{\mathrm{floor}})。

3. **Discrete-function equivalence**
   
   比較相鄰 (h) 對完整 legal input domain 產生的 table、segment selection 與 output；若 relation 完全相同，則已到真正的 fixed-point plateau。

4. **Model-metric plateau**
   
   若目標是「prediction 與 reference model 相同」，用 layer-wise error propagation 加上每個樣本的 logit margin 來 certify。若目標是 benchmark ground-truth accuracy、perplexity 或 generation quality，理論只能提供條件與 bounds，最終 plateau 位置仍需對明確 metric 與 dataset 驗證。

### 可實作的 step-halving stopping rule

固定 legal domain、tail policy、fixed-point formats、rounding/rescaling rules、evaluation order、dataset 與 decoding 設定，產生候選

\[
h_0,\;h_0/2,\;h_0/4,\ldots
\]

並對每次 \(h_j\to h_j/2\) 同時記錄以下三層，而不是只看 accuracy：

1. **Ideal Hermite layer**
   
   記錄 analytic bound \(B_j=M_4h_j^4/384\)，或以 high-precision oracle 計算完整指定 domain 的 ideal interpolation error。step-halving 時，bound ratio 應為 16；actual ideal error ratio 只要求在進入 asymptotic region 後接近 16。

2. **Fixed-point LUT layer**
   
   對完整 legal fixed-point input set（若有限且可枚舉）比較 \(\widehat H_{h_j}(x)\) 與 quantized oracle output；否則使用 certified error bound。記錄 maximum error、不同 output 的 input 數量，以及相鄰候選的完整 output hash。這一層回答「縮小 \(h\) 是否還改變電路定義的函數」。

3. **Model layer**
   
   同時報告 \(A_{\mathrm{fp}},A_{\mathrm{oracle}},A(h_j)\)，並保存每個 candidate 的逐樣本 prediction vector、correctness vector、logits／log-likelihood 差與 oracle margin。accuracy 的解析度是 \(1/N\)，但停止判定不能只看 aggregate accuracy。

建議使用兩種停止條件之一：

- **Certified stop（推薦做論文結論）**：當 monotone upper envelope（單調上包絡,保證 \(h\) 越小不會變大的保守界）
  \[
  U(h)=E_{\mathrm{floor}}+M_4h^4/384
  \]
  已滿足既定 activation tolerance，且 \(A_{\max}U(h)<\gamma_{\min}/2\) 可證所有指定 samples 的 oracle predictions 不變，就停止縮小並選擇滿足條件的**最大** \(h\)。這個規則能給出保守 guarantee，而不是靠「看起來平了」。

- **Empirical discrete stop（無法取得 tight certificate 時）**：只有在連續兩次 step-halving 都同時滿足  
  (a) fixed-point maximum error 的改善小於預先登記的 \(\tau_{\mathrm{num}}\)；  
  (b) 完整 legal-input output hash 不變，或無法枚舉時，指定 coverage 下沒有 output change；  
  (c) prediction vector 與 oracle prediction vector 相同，或至少連續兩次完全不變；  
  (d) logit／log-likelihood 差也低於預先登記的 \(\tau_{\mathrm{model}}\)；  
  才稱為「在已測候選與指定 domain／dataset 上的 practical plateau」。常用的 \(\tau_{\mathrm{num}}\) 可設成一個 output quantum，若要求 bit-exact equivalence 則設為 0。

第二種規則仍不是「所有更小 \(h\) 永遠不會再變」的 theorem，因為 quantization 非單調；報告時必須保留「在已測候選與指定 evaluation scope 內」這個限定。無論使用哪一條規則，最後選的是達標候選中的最大 \(h\)，因為更小 \(h\) 已不帶來被目標 metric 認可的收益。

## 5. 把 accuracy plateau 轉成 ZKP step-size 決策

在 accuracy 條件已通過後，應選擇**最大的合格 step size**，再檢查更小 step 是否仍留在相同 circuit-cost plateau（電路成本平台,電路形狀與主要成本參數沒有改變的區段）。Halo2 官方文件指出每個 table entry 佔一 row，而整個 circuit 使用 (n=2^k) rows；因此縮小 step 造成的 LUT row 增加，可能在 (k) 不變時影響有限，也可能在跨過容量邊界時使成本跳升。見 [Halo2 lookup tables](https://zcash.github.io/halo2/user/lookup-tables.html) 與 [circuit commitments](https://zcash.github.io/halo2/design/proving-system/circuit-commitments.html)。

實際選擇順序是：先通過完整 legal domain、tail relation 與 numerical/model accuracy 門檻，再在候選中比較 LUT rows、(k)、columns、lookup arguments、prover time 與 peak memory。不能只因 accuracy 已 plateau 就宣稱下一個更小 step 的 ZKP 成本一定成比例變高；成本仍需按實際 circuit shape 或 matched benchmark 判斷。

## 6. 最適合論文使用的一句話

> 對 smooth activation 的 exact cubic Hermite interpolation，誤差上界以 (O(h^4)) 收斂，因此不存在通用的正 step-size accuracy ceiling；實作中的 plateau 來自 fixed-point input/coefficient/evaluation quantization 或有限資料集的離散 prediction metric，而其位置取決於數值格式、完整誤差傳播與 model margins，不能由 step size 單獨決定。

## 7. 證據層級

| 結論 | 層級 |
|---|---|
| exact endpoint value/slope 時的 (M_4h^4/384) bound | 已發表 theorem |
| approximate derivative 需 (O(h^3)) 才保留四階 accuracy | 已發表論文 remark／推導 |
| fixed-point 是離散 rational set，rounding 與 overflow 屬於運算語義 | 已發表 formal semantics |
| (E_{\mathrm{total}}) 的 basis-level 分解與 (h_{\mathrm{cross}}) | 本筆記在明列假設下的推導 |
| finite exact-match accuracy 以 indicators 的 mean 聚合 | 原始 source code 定義 |
| logit error 小於 margin 一半可保 prediction 不變 | 直接 inequality；與已發表 margin certificate 方法一致 |
| 某一個實際 model 的最佳 (h) 或 plateau 位置 | 本筆記未測量，不能由上述理論單獨給值 |

## Primary sources

1. Amat, Li, Ruiz-Álvarez et al., *Adapting Cubic Hermite Splines to the Presence of Singularities Through Correction Terms*, Journal of Scientific Computing, 2023. <https://link.springer.com/article/10.1007/s10915-023-02191-9>
2. Baranowski et al., *An SMT Theory of Fixed-Point Arithmetic*, IJCAR 2020. <https://soarlab.org/papers/2020_ijcar_bhlnr.pdf>
3. Simić et al., *Tight Error Analysis in Fixed-point Arithmetic*, Formal Aspects of Computing, 2022. <https://doi.org/10.1145/3524051>
4. Zhang, Song, Sun, *QEBVerif: Quantization Error Bound Verification of Neural Networks*, CAV 2023. <https://faculty.sist.shanghaitech.edu.cn/faculty/songfu/publications/CAV23a.pdf>
5. Tsuzuku, Sato, Sugiyama, *Lipschitz-Margin Training: Scalable Certification of Perturbation Invariance for Deep Neural Networks*, NeurIPS 2018. <https://arxiv.org/abs/1802.04034>
6. EleutherAI, `lm-evaluation-harness/lm_eval/api/metrics.py`. <https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/api/metrics.py>
7. Hendrycks, Gimpel, *Gaussian Error Linear Units (GELUs)*. <https://arxiv.org/abs/1606.08415>
8. Elfwing, Uchibe, Doya, *Sigmoid-weighted linear units for neural network function approximation in reinforcement learning*. <https://doi.org/10.1016/j.neunet.2017.12.012>
9. The Halo2 Book, *Lookup tables* and *Circuit commitments*. <https://zcash.github.io/halo2/user/lookup-tables.html>, <https://zcash.github.io/halo2/design/proving-system/circuit-commitments.html>
