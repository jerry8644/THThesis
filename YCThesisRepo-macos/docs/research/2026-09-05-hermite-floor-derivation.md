# E_floor(h) 的 repo 對應公式與交點驗證

研究日期：2026-09-05。問題：其他數值誤差如何隨 h 改變，且 `M4*h^4/384 = E_floor(h)` 是否選到最佳 accuracy？

這次的決策範圍是固定 `SCALE_IN=262144`、exact-erf GELU、相同輸入域與取整規則。先推導，再檢查現有 activation data，最後替換 GPT-2 的全部 12 層 activation 做模型測試。研究問題只有一個：交點能否作為 accuracy 最佳化規則？若存在更低函數誤差、模型分數相同但不同 h，或模型分數次序相反，就需要把「交點」和「最佳」分開。量測資料與圖表見同目錄的 `2026-09-05-hermite-floor-results.md`。

## 1. 先定義 E_floor：上界與實測值不能混在一起

**不存在一個不指定實作、輸入集合與誤差指標的唯一 E_floor(h)。** 這裡給出兩個明確、可以重算的定義。

令 `q=round(A*x)`、`xq=q/A`，`H_h(xq)` 是使用精確函數值與精確導數的 Hermite polynomial，`Fhat_h(xq)` 是 repo 整數運算輸出除以 A。定義有正負號的其他誤差：

\[
r_h(x)=\widehat F_h(\widehat x)-H_h(\widehat x)+f(\widehat x)-f(x).
\]

因此，下式是逐輸入恆等式：

\[
\widehat F_h(\widehat x)-f(x)
=\underbrace{H_h(\widehat x)-f(\widehat x)}_{\text{插值誤差}}
+\underbrace{r_h(x)}_{\text{其他數值誤差}}.
\]

對指定集合 D，真正的量測算法為：

\[
\boxed{E_{\mathrm{floor},\infty}^{D}(h)=\max_{x\in D}|r_h(x)|}
\]

也可以算 `mean(abs(r_h))` 或 `sqrt(mean(r_h^2))`，但需要換標籤，不能把平均值代入宣稱最大誤差保證的式子。**不能用 `max(total_error) - M4*h^4/384` 算 floor**：最大值可能發生在不同輸入，而且誤差會抵消。

另一個定義是數學上界 `B_floor(h)`，滿足 `E_floor,infinity(h) <= B_floor(h)`。它通常容易解方程式，但不是誤差必然達到的下限。即使名字叫 floor，也不代表正的 lower bound（下界，保證至少有多少誤差）。

## 2. 實際 relation、輸入域與儲存格式

對應原始碼：

- `reference/zk-gelu-research-hermiteLUT-main/python_pipeline/formal/gen_gelu_params.py`: `generate_lut`。
- 同目錄 `gen_witness_remainder.py`: `get_witness_for_input`、`compute_hermite_with_remainder_py`。
- `rust_halo2/src/hermite.rs`: `compute_hermite_with_remainder`。
- `rust_halo2/src/circuits/full_circuit_packed2.rs`：`lhs_with_remainder - rhs` 與四個 remainder limb 的約束實現相同整數關係。

使用記號：

\[
A=\texttt{SCALE\_IN},\quad S=\texttt{SCALE\_STEP}=Ah,\quad C=\texttt{SCALE\_COEFF}=S^2.
\]

輸入與端點值用 nearest ties-to-even（最近值取整，正好一半時取偶數）：

\[
q=\operatorname{round}(Ax),\quad
V_i=\operatorname{round}(Af(x_i)),\quad
D_i=\operatorname{round}(Cf'(x_i)).
\]

**D_i 儲存的是未乘 h 的導數**；h 是在 Hermite 組合時計入。不能把導數誤差直接當作已乘 h 的斜率誤差。

原始完整輸入域是 `-64A <= q < 64A`，共有 `128A=33,554,432` 個整數。檢查的是量化後 q；原始浮點 x 接近上界時可能取整到 `64A` 而被拒絕。超界一律拒絕，未以 percentile 排除 tail。統計資料的最大最小值不定義電路合法域。

取 `i=(q+64A)//S`、`d=(q+64A)%S`、`t=d/S`，整數多項式是：

\[
\begin{aligned}
P_{00}&=2d^3-3d^2S+S^3,&P_{01}&=-2d^3+3d^2S,\\
P_{10}&=d^3-2d^2S+dS^2,&P_{11}&=d^3-d^2S,\\
N&=V_iSP_{00}+V_{i+1}SP_{01}+D_iP_{10}+D_{i+1}P_{11},\\
Y&=\lfloor N/S^4\rfloor,&\widehat F_h&=Y/A.
\end{aligned}
\]

原電路以 `Y*S^4+remainder=N` 且 `0<=remainder<S^4` 確定這個商。`compute_hermite_int` 的負數向零取整 helper 不等同於這個 witness relation；本次使用與電路相符的向下取整版本。

本次 C++ 只加速上述相同整數運算；使用 signed 128-bit 中間整數，與 Python 任意精度整數逐項交叉檢查。S 不超過 65536，故 `S^4<=2^64`，餘數可存 u64，中間值遠小於 signed 128-bit 上限。本次沒有產生新 Halo2 proof，也沒有改動原 circuit constants。

## 3. 逐項推导 B_floor(h)

Hermite basis 為：

\[
b_0=2t^3-3t^2+1,\ b_1=-2t^3+3t^2,
c_0=t^3-2t^2+t,\ c_1=t^3-t^2.
\]

在 `0<=t<=1`，有 `b0,b1>=0`、`b0+b1=1`，以及 `|c0|+|c1|=t(1-t)<=1/4`。

將真實端點與導數替換成表格值後，尚未輸出取整的實數多項式為：

\[
\widetilde H=b_0V_i/A+b_1V_{i+1}/A+h(c_0D_i/C+c_1D_{i+1}/C).
\]

誤差來源與保證如下：

| 來源 | 逐項最大絕對誤差 |
|---|---:|
| 輸入量化 | `Lf/(2A)` |
| 端點值量化，合併兩端權重 | `1/(2A)` |
| 導數量化，合併兩端權重並乘 h | `h/(8C)` |
| 最後一次向下取整 | 嚴格小於 `1/A` |

這裡沒有每次浮點乘法重新量化的額外項：電路裡的 polynomial 是整數精確計算，最後才除以 `S^4`。不能把其他實作的逐乘法 rounding term 加到這份 relation 上。

因此：

\[
\boxed{B_{\mathrm{floor}}(h)=\frac{L_f+3}{2A}+\frac{h}{8C(h)}}.
\]

代入 repo 的 `C(h)=A^2h^2`：

\[
\boxed{B_{\mathrm{floor}}(h)=\frac{L_f+3}{2A}+\frac{1}{8A^2h}}.
\]

這正是這份 repo 需要的 h 相依性。**h 變小使導數儲存 scale 以 h² 變小，導數量化誤差放大，再乘 h 後留下 1/h。** 若未來改成固定 C，這一項會變成 `h/(8C)`，整個推導與最佳化都要重算。

如果比較目標本來就是 `f(q/A)`，輸入已经是合法定點值，不需加輸入量化項：

\[
\boxed{B_{\mathrm{floor},q}(h)=\frac{3}{2A}+\frac{1}{8A^2h}}.
\]

因此，未說清楚是原始 float input 還是 q/A，會得到不同交點。

### 使用表格 data 收緊公式

對實際表格、全部使用到的端點，定義：

\[
\delta_V(h)=\max_i|V_i/A-f(x_i)|,\quad
\delta_D(h)=\max_i|D_i/C-f'(x_i)|.
\]

則可用更貼近實作、仍然有依據的公式：

\[
\boxed{B_{\mathrm{floor,data}}(h)=\frac{L_f}{2A}+\delta_V(h)+\frac h4\delta_D(h)+\frac1A}.
\]

這是推薦的「公式 + repo data」版本；它保留每個表格自身的量化誤差，通常不會是完美光滑曲線。若要取得實際而非上界的 floor，就使用第 1 節的逐輸入 r_h 算法。

理論中 `round` 是對真實函數值取整；實際 generator 先以 float64 求函數。為核對這個差別，本次以 80 位十進位精度檢查 `|x_i|<=12` 的全部端點；外側以 Gaussian tail bound（高斯尾界，限制兩側微小剩餘量）證明 nearest rounding 是 0 或對應線性值。所有測試表格的整數值皆一致。量測中 ideal polynomial 使用 float64；全域數值掃描保留 `1e-12` 計算容差，並未把該掃描宣稱為 interval-arithmetic 形式化證明。

## 4. GELU 的 M4 與 Lf，不由資料最大值猜測

令 `f(x)=x*Phi(x)`，phi 是標準常態密度，Phi 是其累積函數。

\[
\begin{aligned}
f'(x)&=\Phi(x)+x\phi(x),\\
f''(x)&=(2-x^2)\phi(x),\\
f'''(x)&=(x^3-4x)\phi(x),\\
f^{(4)}(x)&=(-x^4+7x^2-4)\phi(x),\\
f^{(5)}(x)&=x(x^4-11x^2+18)\phi(x).
\end{aligned}
\]

四階導數的極值候選是 `0, +/-sqrt(2), +/-3` 與邊界；比較後，全實軸最大絕對值在 0：

\[
M_4=4/\sqrt{2\pi}=1.5957691216057308.
\]

一階導數極值在 `+/-sqrt(2)`；最大絕對值為：

\[
L_f=\Phi(\sqrt2)+\sqrt2\phi(\sqrt2)\approx1.128904145185155.
\]

這些全實軸常數也適用於 `[-64,64)`，以及診斷用最後一小段延伸表格。經典插值誤差上界為：

\[
B_I(h)=M_4h^4/384.
\]

此 `1/384` 常數可查 [Amat et al., Theorem 1](https://link.springer.com/article/10.1007/s10915-023-02191-9)；也可從 Hermite remainder `f''''(xi)*(x-x_i)^2*(x-x_{i+1})^2/4!`，利用 `max t²(1-t)²=1/16` 直接得到。

## 5. 解交點與解最小總上界是不同方程式

固定 A 後，用 bracketed root search（夾界求根，維持一左一右兩個異號點逐步縮小區間）解：

\[
\frac{M_4}{384}h^4=\frac{L_f+3}{2A}+\frac1{8A^2h}.
\]

左邊嚴格遞增、右邊遞減，在正 h 有唯一解。A=262144 時：

\[
h_{\mathrm{cross}}\approx0.20864435194465433.
\]

若比較基準改成已量化輸入，交點為 `0.19263194301975664`。這不是新的最佳 accuracy 宣稱，只是少了一個誤差來源。

若改用第 1 節的實測 `max_D |r_h|`，而非上界，本次在相同 196,608 個輸入上以整數二分搜尋找到相鄰 S 的局部變號：`S=52980` 時 `B_I-E_floor=-4.016525e-7`，`S=52981` 時變成 `+9.302479e-8`；对应 `h=0.2021026611` 與 `0.2021064758`。因表格量化會跳動，不應宣稱這裡必定存在精確等號解或全域唯一交點。兩個相鄰點都另做了相同 512 筆模型測試，結果見實測筆記。

更關鍵的是，若你要最小化**這個總上界**：

\[
U(h)=\frac{M_4}{384}h^4+\frac{L_f+3}{2A}+\frac1{8A^2h},
\]

應解 `U'(h)=0`，不是令兩類誤差相等。計算得：

\[
\boxed{h_{U,\min}=\left(\frac{12}{A^2M_4}\right)^{1/5}
\approx0.010181840020094025}.
\]

`U''(h)>0`，故這是連續正 h 上唯一總上界最小點。**它仍然不是實際函數誤差或模型 accuracy 的最優點。** 量化誤差的方向、端點對齊與模型預測，都沒有被這個保守包絡精確描述。

直觀上，交點只說「兩筆誤差預算一樣大」；最小化總和需要看繼續改變 h 時，一邊減少多少、另一邊增加多少。

## 6. 如何實測交點而不偷換電路範圍

連續交點不是整數 S；本次測 `S=round(A*h_cross)=54695`，即 `h=0.20864486694335938`。也測上界最小點投影 `S=2669`。

原本 `[-64,64)` 的均勻表格若要完整且精確覆蓋，要求 `S` 整除 `128A=2^25`。這使原結構的合法 S 為 2 的冪，連續交點無法原封不動放進該設定。原 generator 的 `int(128/h)` 會漏掉最後部分輸入；不能無聲地沿用它測非整除 S。

本次非整除兩點只是數值診斷：表格採 `ceil(128A/S)`，並在求值入口明確檢查原 q 域。**這不是未修改的原 Halo2 配置**；若部署，必須將額外 q 範圍約束納入 circuit，或改選原結構可表達的 h。

原結構可表達的測試值由交點自動導出：取交點相鄰的 dyadic steps（以二分方式產生的間距），從 1/4 起逐次減半，直到第一次低於上界最小點。因此得到 `1/4,1/8,1/16,1/32,1/64,1/128`，不是先手選幾個看起來好的候選。

## 7. 模型與 oracle 的實際含義

- native：原始 GPT-2 的 tanh-approx GELU。
- erf：改為 exact-erf GELU，其餘模型仍是 float32。
- oracle：輸入 nearest quantization，直接求 exact-erf GELU，輸出 floor 到相同 A；其餘模型仍是 float32。
- 各 h：把全部 12 層 activation 替换為精確整數 Hermite 求值，其餘模型仍是 float32。

因此這是 **activation-only replacement（只替換啟動函數，其他模型運算保持原精度）** 的端到端測試，不是完整定點 GPT-2 或整個模型的 ZKP accuracy。

模型指標是 next-token top-1 accuracy（下一個 token 的第一名預測是否正確），並同時保存每個 token 的 prediction、correctness、NLL（負對數機率，越低代表給正確答案的機率越高）與整體 perplexity。512 筆文字按固定順序取樣，每筆最多 64 tokens；這不是完整 WikiText-2 benchmark，也不宣稱全域最佳。

oracle 的 tail 特別重要：`1+erf(x/sqrt(2))` 在負尾會因 float cancellation（相消，兩個接近的數相减後失去微小差值）變成 0。直接 floor 這個值會和數學上的微小負值不同。實驗使用穩定形式：

\[
\lfloor Af(q/A)\rfloor=\max(q,0)-\left\lceil |q|\Phi(-|q|/A)\right\rceil.
\]

q 非零時，右側尾項嚴格正，不能把 underflow 的 0 當作真正 0。接近非零整數邊界時另以 80 位精度核對。原 LUT 仍保留 repo 的生成規則。這個 oracle 是參考系統，不是任何 accuracy 指標的數學上限，也不是 h 趨零後必然達到的相同離散函數。

## 8. 決策與重開條件

建議以 `B_floor,data(h)` 描述保守誤差預算，以逐輸入 r_h 描述實際 floor；將交點當作自動搜尋起點。最後根據預先指定的 accuracy 指標、容忍誤差與成本選 h，不能用交點方程式直接宣布 accuracy 最好。

已知：原實作的 floor bound 含 1/h；交點與最小總上界的 h 不同。未解決：所有可表達 h、其他模型、其他資料集的全域 accuracy 最佳值。重開条件：A、導數 scale、取整方式、activation target、合法域或目標 metric 改變時，必須重新推導和量測。

下一步：用本次結果決定論文採用的明確指標。若是函數近似，選定 mean/max/RMSE；若是模型 accuracy，先指定可接受差距，再從合格且可表達的 h 中選成本較低者。
