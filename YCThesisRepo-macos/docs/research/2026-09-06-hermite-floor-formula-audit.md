# E_floor 公式獨立查核

查核日期：2026-09-06。三個 subagents 分別負責數學推導、原始程式對應、數值反例與新測試；主代理交叉核對原筆記及外部來源。

**結論：公式作為非插值誤差上界成立；不能視為實際誤差等式或誤差必然到不了的下限。** 原 9/4 筆記已定義 scaled slope（縮放斜率,先將導數乘上區間寬度）為 m=h f′，因此並沒有漏掉 h。9/5 筆記改用 B_floor 的命名較不易誤解。

## 1. 逐項證明

令原始輸入為 x，量化後輸入為 x̂，區間為 [a,a+h]，t=(x̂-a)/h∈[0,1]。設精確端點值 y_j=f(x_j)，精確縮放斜率 m_j=h f′(x_j)。

四個 Hermite basis（Hermite 基底,用來組合兩端函數值與斜率的權重）為

\[
b_0=(1-t)^2(1+2t),\quad b_1=t^2(3-2t),\quad
c_0=t(1-t)^2,\quad c_1=-t^2(1-t).
\]

精確 Hermite 多項式 H=b₀y₀+b₁y₁+c₀m₀+c₁m₁。將端點資料換成實際儲存值，但仍精確運算，得到 H̃。假設每個端點值誤差不超過 δ_y、每個縮放斜率誤差不超過 δ_m，則

\[
|\widetilde H-H|
\le (b_0+b_1)\delta_y+(|c_0|+|c_1|)\delta_m
=\delta_y+t(1-t)\delta_m
\le\delta_y+\delta_m/4.
\]

這說明兩端值合計是 δ_y，而非 2δ_y。t=1/2 時 c₀=1/8、c₁=−1/8；兩端斜率誤差分別為 +δ_m、−δ_m 時恰好達到 δ_m/4。因此在只知道這些個別誤差界時，1/4 不能再縮小；不需要誤差獨立的統計假設。

設實際輸出為 F̂(x̂)，求值誤差滿足 |F̂−H̃|≤E_eval，並有 |x̂−x|≤δ_x。L_f 是涵蓋 x 到 x̂ 之間的 Lipschitz constant（Lipschitz 常數,輸入差異最多被放大的倍率）。定義

\[
r(x)=\widehat F(\widehat x)-H(\widehat x)+f(\widehat x)-f(x).
\]

由三角不等式，

\[
\boxed{|r(x)|\le B_{\mathrm{floor}}(h)
:=L_f\delta_x+\delta_y+\frac{\delta_m}{4}+E_{\mathrm{eval}}.}
\]

等號是對 B_floor 的定義；實際 residual（剩餘誤差,扣除理想插值部分後的有號誤差）r 一般不等於此總和。各項可能互相抵消。

另有精確分解 F̂(x̂)−f(x)=[H(x̂)−f(x̂)]+r(x)。若 f 四次連續可微，且完整插值區間上 |f⁽⁴⁾|≤M₄，則

\[
\boxed{|\widehat F(\widehat x)-f(x)|\le M_4h^4/384+B_{\mathrm{floor}}(h).}
\]

四次可微是此插值項的條件，不是前面基底擾動界本身所需的條件。

## 2. 最容易誤用之處與反例

- δ_m 必須量度 h f′。若 δ_d 量度尚未乘 h 的 f′，請用 hδ_d/4。
- 所有 δ 都是指定域上的最大絕對誤差保證，不能拿平均誤差代替。
- t 必須在 [0,1]。超出表格的外插、端點位置誤差、t 額外取整，都要另行處理或納入 E_eval。
- 中間整數不能溢位，輸出轉型不能丟失數值。E_eval 必須涵蓋真正的求值運算。
- 產表時求 f、f′ 的數值誤差也必須計入；理想最近取整的半格界不是對所有浮點產表程序的自動保證。
- 若比較目標是 f(q/A)，而非原始 f(x)，就不加輸入量化項。

漏 h 的具體反例：取 [0,2] 上 f(x)=x(2−x)/8。兩端值為 0，兩端導數為 ±1/4；導數取最近整數皆為 0，量化後 Hermite 多項式為 0。在 x=1 處誤差是 1/8。若誤用 δ_d/4，只得到 1/16，無法包住誤差；正確 hδ_d/4=1/8。此例沒有插值誤差，因為 f 為二次多項式。

「上界不是下限」也可直接看出：在恰可表示的節點上，端點資料與输出均可能完全精確，實際誤差為 0，但通用量化誤差預算仍為正。

## 3. 程式對應與成立條件

原始碼根目錄：`reference/zk-gelu-research-hermiteLUT-main/`。

- `python_pipeline/formal/gen_gelu_params.py:136–147`：V=round(Af)，D=round(Cf′)，儲存的是未乘 h 的導數。
- `rust_halo2/src/hermite.rs:87–123`：帶餘數版本先精確整數運算，再求向下取整的商；負餘數時調整商。`compute_hermite_int` 是另一個向零取整函式，不能混為同一輸出規則。
- `rust_halo2/src/lib.rs:19–24`：目前原始碼 A=2048、S=512、C=262144，即 h=S/A=1/4 且 C=S²。這是原始碼值，不是對現有已編譯執行檔的鑑定。
- `src/experiments/hermite_floor/experiment.py`：9/5 實驗固定 A=262144，和上述原始碼配置不同，不能直接移植數值結論。

在 S=Ah、C=S² 的條件下，整數多項式除以 AS⁴，恰好重建 b₀V₀/A+b₁V₁/A+h(c₀D₀/C+c₁D₁/C)。整數中間運算精確時，最後向下取整造成的實數誤差嚴格小於 1/A，因此可取 E_eval=1/A，不能取最近取整的 1/(2A)。

若輸入及表格均符合相對真值的理想最近取整，則

\[
\delta_x=1/(2A),\quad\delta_y=1/(2A),\quad
\delta_m=h/(2C),\quad E_{\mathrm{eval}}=1/A,
\]

\[
\boxed{B_{\mathrm{floor}}(h)=\frac{L_f+3}{2A}+\frac{h}{8C}
=\frac{L_f+3}{2A}+\frac{1}{8A^2h}.}
\]

最後一步使用 C=A²h²；若修改 C 的規則，需要重新代入，不能繼續沿用 1/h。也不能僅改 generator 的 C 而保留假設 C=S² 的整數求值式。

更一般且適合核對實際表格的寫法為

\[
\boxed{B_{\mathrm{floor,data}}(h)=L_f\delta_x+\delta_V(h)+\frac h4\delta_D(h)+E_{\mathrm{eval}},}
\]

其中 δ_V=max|V/A−f(x_i)|、δ_D=max|D/C−f′(x_i)|。這兩項需要相對真實目標函數核對，包括產表函數本身的誤差。

## 4. 本次新驗證與歷史證據

| 本次查核 | 數量 | 結果 |
|---|---:|---|
| 精確分數基底及誤差符號組合 | 1,001 個 t × 16 = 16,016 | 0 違反；1/4 可以達到 |
| Python 原始整數函式與獨立精確分數重建 | 5 組資料 × 512 offsets = 2,560 | 全部一致；餘數與最後取整界成立 |
| 重新編譯的實驗 C++ 與 Python 整數函式 | 9 組參數，合計 2,648 個 q | 0 輸出差異 |
| 80 位十進位精度端點取整核對 | 跨設定合計 3,904 個端點 | 0 取整差異 |
| 已量化輸入的非插值誤差界 | 2,648 個 q | 0 違反 |
| 原始輸入的非插值誤差界與總界 | 每個 q 加 ±0.49/A，合計 2,648 個 x | 0 違反 |

新數值查核涵蓋 9/5 實驗的 8 組設定及目前原始碼的 A=2048、S=512；目標函數固定為 exact-erf GELU。包含邊界、部分節點、段內位置、過去最大誤差位置，以及固定種子的隨機點。共包含 156 次負數非整除商。

目前原始碼設定的 293 個 q 中，相對 f(q/A) 的非插值誤差最大觀測值為 0.0004913728036985502，上界為 0.0007325410842895508；加入輸入量化後最大觀測值為 0.0007392076118329881，上界為 0.0010081524478601452。這些是有限集合的觀測最大值，不是全域最大值。

可重跑的 [查核腳本](../../results/hermite_floor/2026-09-06-formula-audit/verify_formula.py) 與 [原始結果 JSON](../../results/hermite_floor/2026-09-06-formula-audit/verify_formula.json) 已保存。腳本會在 /tmp 重新編譯實驗 C++，並將 JSON 寫到腳本旁：

```sh
/Users/jerry/Desktop/THThesis/.venv/bin/python /Users/jerry/Desktop/THThesis/YCThesisRepo-macos/results/hermite_floor/2026-09-06-formula-audit/verify_formula.py
```

2,560 筆精確分數重建由程式查核 subagent 額外執行，不包含在上述 JSON。JSON 收錄其餘新測試及負數取整、漏 h、外插與非下界的例子。

歷史檔案 `results/hermite_floor/2026-09-05-validated/domain_audit.json` 記錄 A=262144 的 8 組設定，各掃描 33,554,432 個合法整數輸入，通用上界違反數為 0，浮點比較容差為 1e-12。本次讀取此舊紀錄，沒有重跑整個域；它也不是目前 A=2048 的全域驗證。

80 位精度求值仍是數值核對，並非 interval arithmetic（區間算術,每次運算都以保證包含真值的區間表示）的形式化證明。全域保證仍以第 1–3 節的推導及明確條件為依據。

## 5. 來源範圍

- [原 9/4 筆記](2026-09-04-hermite-lut-step-size-accuracy-convergence.md)：原式已明確定義 m=h f′。
- [9/5 推導筆記](2026-09-05-hermite-floor-derivation.md)：已將上界與實測量分開；本次獨立重做關鍵代數。
- [Hermite 基底課程講義，第 5 頁](https://www.csl.cornell.edu/courses/cs5620/lectures/07_Modeling1.pdf)：核對標準基底及端點值/導數条件。
- [Amat 等人，Theorem 1](https://link.springer.com/article/10.1007/s10915-023-02191-9)：支持 M₄h⁴/384 的經典插值上界。四項 B_floor 是由上述基底與三角不等式直接推導，不能寫成該論文原文已給出完整公式。

本次結論是函數近似與整數求值的誤差分析，沒有重新產生 proof（證明,交由驗證者檢查的計算憑證），也不構成完整電路健全性查核。模型精度最佳 h 不由這個上界自動決定。
