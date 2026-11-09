# 線性 Φ 乘 x 與直接三次 Hermite GELU：實作前的來源與公平評估

日期：2026-11-02（Asia/Taipei）。本文件是 research subagent 的原始來源調查、解析推導與評估條件。沒有實作新證明電路、沒有產生候選 proof、沒有跑新模型 PPL，也沒有修改既有實驗或正式雙圖。

**初步判斷：值得保留為低成本候選，但現有證據不足以支持全面取代 Hermite。高精度時，三次 Hermite 的較快收斂通常是重要優勢；新方法最可能的價值是少一些每筆證明欄位與範圍檢查，不能僅從格數或乘法數推定 proving time 與 memory size 都更好。**

## 1. 先修正比較對象

前一輪「Φ 比 GELU 容易線性插值」比較的是兩種**線性插值**。現在基準是直接三次 Hermite，使用端點值與端點導數；這是不同精度階數，不能把前一輪的誤差倍數套用。

本次固定精確目標為

\[
g(x)=x\Phi(x),\qquad \phi(x)=\frac{e^{-x^2/2}}{\sqrt{2\pi}}.
\]

這是原始 GELU 定義，不是 tanh 近似。[GELU 原論文，Hendrycks、Gimpel](https://arxiv.org/abs/1606.08415)

每格 \([a,b]\)、寬 \(h=b-a\)：

- 基準 \(H_3(x)\)：直接插值 \(g(a),g(b),g'(a),g'(b)\) 的三次式。
- 候選 \(Q(x)=xL_\Phi(x)\)：先以兩端真實 Φ 值建直線 \(L_\Phi\)，再乘 \(x\)。它是特定的二次式，不是直接線性 GELU，也不是任意最佳二次擬合。

以下推導均假設理想實數與精確係數；定點實作另行核對。

## 2. 精準度：四次方收斂對二次方收斂

三次 Hermite 的標準餘項界為

\[
\|g-H_3\|_{\infty,[a,b]}
\leq \frac{h^4}{384}\max_{[a,b]}|g^{(4)}|.
\]

可直接核對 [Amat 等人（2023），Theorem 1](https://link.springer.com/article/10.1007/s10915-023-02191-9)。精確 GELU 有

\[
g^{(4)}(x)=(-x^4+7x^2-4)\phi(x),\qquad
\sup_{\mathbb R}|g^{(4)}|=\frac4{\sqrt{2\pi}},
\]

故全域充分上界為 \(h^4/(96\sqrt{2\pi})\)。這項 GELU 代入與極值求解是本專案的解析推導；完整核對見 [既有 Hermite 收斂筆記](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/docs/research/2026-09-07-gelu-pure-hermite-convergence.md)。

線性插值的餘項是

\[
\Phi(x)-L_\Phi(x)
=\frac{\Phi''(\xi)}2(x-a)(x-b),\qquad \xi\in(a,b).
\]

由 [NIST 插值餘項公式](https://dlmf.nist.gov/3.3#E5) 代入 \(\Phi''(x)=-x\phi(x)\)，得到本次推導：

\[
|g(x)-Q(x)|
=|x|\,|\Phi(x)-L_\Phi(x)|
\leq \frac{h^2}{8}\max_{[a,b]}|x|\max_{[a,b]}|\Phi''(x)|.
\]

因此在固定有界輸入範圍，Hermite 的一般誤差為 \(O(h^4)\)，候選一般為 \(O(h^2)\)。白話說：格寬減半，足夠細時前者通常接近縮小 16 倍，後者接近 4 倍；這不是任一粗格、任一點、模型 PPL 的固定倍數規律。

靠近零有特殊情形：\(\Phi''(0)=0\)，若整格也隨 \(h\) 縮向零，Φ 插值可以是 \(O(h^3)\)，再乘 \(x=O(h)\) 得到 \(O(h^4)\)。不能只測中央一格就宣稱候選在整個 \([-4,2]\) 都是四階。

對包含 \(\pm\sqrt2\)、零對齊且足夠細的等距網格，局部中點展開給出：

\[
E_Q(h)\sim\frac{\max_x x^2\phi(x)}8h^2
=\frac1{4e\sqrt{2\pi}}h^2
\approx0.0366907h^2,
\]

\[
E_H(h)\sim\frac1{96\sqrt{2\pi}}h^4
\approx0.00415565h^4.
\]

這是本次解析漸近推導，不是候選已完成定點或 ZKP 實測。它說明高精度時，線性 Φ 可能需要多出很多格，即使每格係數較少，也不必然省表格記憶體。

## 3. 候選有一個值得另外檢查的偏差方向

若所有格子都不跨越零：正側 Φ 為凹函數，連接兩端的直線低於 Φ；負側 Φ 為凸函數，直線高於 Φ，但乘上負數後不等號反向。故理想實數下兩側皆有

\[
Q(x)=xL_\Phi(x)\leq x\Phi(x)=g(x).
\]

這是由二階導數與凸凹性直接推得，端點取等號。定點係數捨入可破壞極小誤差處的嚴格方向；若格子跨零也不能直接套用。應保存 signed mean（有號平均誤差，保留偏高或偏低方向）作診斷，而不是只看最大絕對誤差。

**GELU 輸出偏低不代表模型 loss 必然下降或上升。**權重、後續層、樣本位置都參與傳播。專案已存在曲線精度與 PPL 排序不同的實測；例如 [既有局部多項式 PPL 表](/Users/jerry/Desktop/THThesis/output/gelu-local-polynomial-ppl-2026-11-02/RESULTS.md)。因此本輪純函數測試不能代替候選模型 PPL。

## 4. 真正可能省下的是每筆證明的結構

現有 [proof benchmark 說明](/Users/jerry/Desktop/THThesis/scripts/gelu_proof_bench/README.md) 固定輸入縮放 \(S=2^{24}\)、係數與輸出縮放 \(C=2^{40}\)，精確整數求值後只在最後向下取整一次。

候選可研究以下同語義的表示，並不需要中間先把 Φ 取整：

\[
t=x-a,\quad L_\Phi(x)=mt+b,\quad
X=Sx,\quad T=St,\quad A=\operatorname{round}(Cm),\quad B=\operatorname{round}(Cb),
\]

\[
N=X(AT+BS),\qquad
Y=\left\lfloor\frac{N}{S^2}\right\rfloor,\qquad
N=YS^2+r,\quad0\leq r<S^2.
\]

這是設計推導，尚未建電路。候選需 48-bit 餘數；原三次式的分母 \(S^3\) 需 72-bit 餘數。候選可只存兩個斜率／截距係數；原三次合併式每格四個係數。仍須約束輸入、選格、表列係數、有號整數、商與餘數，並排除模數繞回。

假設係數皆取最近值且產表誤差可忽略，同一已量化輸入的額外誤差可保守界為

\[
|x|\frac{|t|+1}{2C}+\frac1C.
\]

原始實數輸入到 \(X/S\) 的誤差要另外算，不能把已量化輸入誤差當成總誤差。一般 fixed-point（定點數，把小數放大為整數表示）與函數近似的限制亦是 [Sridhar 等人，USENIX Security 2026](https://www.usenix.org/conference/usenixsecurity26/presentation/sridhar) 討論的核心，但該論文並未證明本候選比此專案的 Hermite 快。

**兩次乘法不等於 proving time 是三次乘法的三分之二。**在查表後，係數是受約束的電路值；它們也參與限制式的代數次數。lookup 本身還有額外排列與乘積欄位。Halo2 官方文件清楚列出表欄、排列欄與乘積欄，且表按 \(2^k\) 行表示。[Halo2 lookup 設計](https://zcash.github.io/halo2/design/proving-system/lookup.html)

官方 Halo2 書用來解釋結構，不當作本機 PSE fork 的實測。實際版本以 [Cargo.lock](/Users/jerry/Desktop/THThesis/scripts/gelu_proof_bench/Cargo.lock:181) 的 commit `73408a140737d8336490452193b21f5a7a94e7de` 與本次 proof_cost subagent 的逐行核對為準。

本次另獨立核讀 [現有電路](/Users/jerry/Desktop/THThesis/scripts/gelu_proof_bench/src/main.rs:225)、固定版本 `lookup.rs` 的 `required_degree` 與 `domain.rs` 的 `EvaluationDomain::new`，確認 proof_cost subagent 的結構計數合理：在窄格、同一列一筆、同樣選格規則下，三次基準為 26 個 advice（證明工作欄位，放待驗算數值），兩係數融合候選可規劃為 21 個；lookup 論證數 19 → 16；表欄 7 → 5，兩者另各有一個 selector（啟用標記，指定哪些列要受檢查）固定欄。

但目前查表輸入包含 selector 乘 advice，代數次數為 2；表表達式次數為 1。固定版本的 `required_degree=max(4,2+input_degree+table_degree)` 因此仍為 5。三次基準的算術 gate 次數 5、候選 4，最後**總限制式次數兩者仍為 5**。固定 \(k=15\)，延伸運算範圍皆為 131,072 點；不會僅因改二次式就縮半。這些是原始碼推導，候選尚未配置、編譯或 prove。完整可重現計數與原始碼指紋見 [成本結構 JSON](/Users/jerry/Desktop/THThesis/output/gelu-phi-linear-feasibility-2026-11-02/proof_cost/cost_assessment.json)。

兩係數融合式沒有看出必需增加中間 Φ 取整或額外 Φ witness（輔助數值，讓證明系統核對計算）的理由。但要保留原本 input/index/endpoint 關係、整列係數 lookup、輸出範圍與餘數位元檢查；並對候選 N、Y、r 重新驗證整數界。上述計數不等於已完成新電路的健全性驗證。

此外，原始研究已指出過大的非線性查表會造成效率問題，需要比較、截斷與分解等配套；不能只把表格大小和函數公式長度各自最佳化。[Hao 等人，USENIX Security 2024](https://www.usenix.org/conference/usenixsecurity24/presentation/hao-meng-scalable)

## 5. memory size 必須拆成兩個數字

| 指標 | 公平定義 | 本輪可否直接推算 |
|---|---|---|
| 最小係數／邊界表 | 相同數值位寬下實際要存的係數、節點、標記 | 可以計數，需明示共享端點與對稱規則 |
| 證明期間程序 RSS | 整個證明程序實際常駐用量，包含參數、金鑰、輸入、暫存 | 未建候選電路前不能給實測數字 |

專案 memory size 指第二個數字。不能以第一個較小來宣稱第二個也較小。既有 6／12／24 格 Hermite 在相同 \(k=15\) 下，時間約 4.211／4.224／4.279 秒，最高抽樣 RSS 約 623.4／627.7／604.0 MiB；只有三次正式、也非獨占主機。這些資料至少顯示「格數乘四，時間或記憶體就乘四」不符合既有量測，不能拿小幅波動當穩定優勢。[既有完整報告](/Users/jerry/Desktop/THThesis/output/gelu-hermite-remez-proof-benchmark-2026-11-02/RESULTS.md)

反過來，原始係數表較大也不自動代表 RSS 較大。若候選增加到幾百格，仍能放進相同 \(k=15\) 填充後欄位；此時較少的工作欄位可能比原始表多幾百列更重要。必須同時報兩個數字，不能只憑原始表較大就判定 no-go（不值得繼續）。

lookup 的實際成本亦依證明方案而變；[Plookup 原論文](https://eprint.iacr.org/2020/315) 的表成員檢查方法與成本討論不是所有 Halo2/其他 lookup 實作的通用時間公式。

## 6. 公平的初評與下一階段門檻

本次可做的初評：

1. 同輸入範圍 \([-4,2]\)，同精確 erf GELU；先用等距格對照，再把不等距最佳化公平施於兩邊。
2. 報同格數的最大絕對誤差、區間均勻平均絕對誤差、signed mean，以及既有 16,384 輸入上的樣本最大與平均誤差。樣本最大不稱全域最大。
3. 更重要的是同精準度對照：候選至少達到指定 Hermite 的最大誤差與平均誤差門檻，再比較格數、係數／邊界數量與定點整數位數。不能讓候選以較差精準度換較快後宣稱三項全面勝出。
4. 同 \(2^{24}\) 輸入、\(2^{40}\) 輸出與係數、相同一次向下取整。比較相同量化輸入的真 GELU，也另報原輸入的總誤差。
5. 若採對稱表：\(\Phi(-x)=1-\Phi(x)\)，但 GELU 亦有 \(g(-x)=g(x)-x\)，兩者都能用正半邊。若尾端改成 0／x，也必須兩者同樣規則、同尾端誤差預算。這兩項不能算候選獨有收益。

只有上述數值比較通過，且結構分析確實有較少有效欄位／檢查，才值得建立最小候選電路。下一階段測量須維持同一 16,384 輸入、相同公開輸入輸出條件、安全設定、版本、參數、執行緒與計時邊界；交錯或隨機安排配對的獨立程序、多次正式量測，報中位數、分布與 RSS 軌跡，包含 warm-up（暖機，先執行一次讓環境穩定）而不混入正式數字。

預先指定可接受的效果，例如「精度不劣、時間至少改善 10%、RSS 不增加」；10% 是可討論的工程門檻，不是文獻定理。若只有幾個百分點差異而落在量測波動內，結論應是不確定；若時間下降而 RSS 上升，應列為取捨，不能宣稱三項都改善。

全模型 PPL／top-1 應留到候選固定後獨立驗證。既有 PPL 已提醒：同一資料上的微小正負抵消不等於跨資料改善；本輪不以曲線誤差捏造候選 PPL。

## 7. 初步 go / no-go

- **有條件值得做小電路測試**：容許中低精度、候選匹配精準度後表仍不大、主要瓶頸是每筆範圍檢查與欄位；結構審查顯示能省掉有效工作。這時可能以較大的原始表換較少證明暫存與較短時間。
- **不建議現在全面替換**：目標高精度或極小原始表、候選需很多額外格、候選沒有跨越實際運算容量級距，或還未測最終定點輸出。Hermite 的四階收斂與既有穩定證明流程仍有價值。

已做：核對原始論文、官方 lookup 說明與本機設定，完成誤差階數、偏差方向與固定精度設計推導。
是否成功：可判斷研究價值與實驗條件；尚不能聲稱候選的 proving time、RSS 或模型品質勝出。
你的下一步：以本輪數值 subagent 的「相同精準度」結果，選出至多兩個有實際欄位節省的配置，再決定是否建立最小證明測試。
