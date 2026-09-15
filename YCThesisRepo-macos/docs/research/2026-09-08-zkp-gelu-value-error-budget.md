# ZKP GELU Hermite：如何設定可接受的 value error

日期：2026-09-08。研究目標是替目前 exact-erf GELU Hermite LUT 選擇有根據的容許誤差，而不是套用未經模型驗證的通用數字。

**結論：先指定下游模型容許的變化，再用實驗找通過的配置，最後用解析誤差界與合法輸入域核對數值主張。** 目前資料支持把約 `1e-3` 當作值得驗證的候選量級，尚不足以宣告它是全域保證或最大可接受門檻。ZKP 的安全參數也不能直接替 GELU 決定這個門檻。

本次讀取既有程式、報告與 JSON，重新計算報告中的比例及公式代入值；沒有重跑 GPT-2、沒有重新產生 proof（證明,供驗證者檢查的計算憑證），也不是完整 circuit audit（電路查核,逐項確認限制式足以表達預期計算）。

## 1. 先固定 exact value 與誤差的意思

本文固定

\[
f(x)=x\Phi(x)=\frac{x}{2}\left(1+\operatorname{erf}\frac{x}{\sqrt2}\right).
\]

令原始輸入為 \(x\)，量化後輸入為 \(\widehat x=q/A\)，實際整數輸出還原為實數後為 \(\widehat y\)。必須分清兩個 reference（比較基準,拿哪個正確答案來比）：

\[
E_{\rm raw}=|\widehat y-f(x)|,\qquad
E_{\rm quantized}=|\widehat y-f(\widehat x)|.
\]

前者包含輸入量化誤差；後者衡量給定已量化輸入後的函數計算。兩者都直接比較 exact-erf，不是與上一個 interval size 比較，也不是除以 \(|f(x)|\) 的百分比。若要改用百分比，\(f(0)=0\) 及接近零處的定義需另外處理。

原始 GPT-2 使用的 tanh GELU 與 exact-erf 是兩個不同函數。因此函數數值主張應始終以 exact-erf 為基準；若還要主張保留原始 GPT-2 行為，另列原始 tanh GPT-2、exact-erf GPT-2、Hermite GPT-2 三者的比較。既有腳本支援 `--baseline-activation erf`，並在此模式呼叫 `F.gelu(..., approximate="none")`。[評估參數](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/python_pipeline/formal/evaluate_gpt2_zk_gelu.py:48)、[reference_gelu](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/python_pipeline/formal/evaluate_gpt2_zk_gelu.py:183)。

既有純函數掃描得到 tanh 與 erf 的最大絕對差約 \(4.732355\times10^{-4}\)。它可提供量級參照，不能直接當作 Hermite 的容許誤差；兩種誤差也可能抵消，因此不是實際總誤差必然的下界。[既有函數比較結果](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/results/activation/erf_vs_tanh_gelu_error_summary.md:17)。

## 2. ZKP 證明的正確性與數值精度是兩項主張

Halo2 的證明系統處理滿足 constraint system（限制式系統,計算必須遵守的一組等式與條件）的資料。由此可知，證明通過本身不會自動給出「輸出離 exact-erf 小於多少」；這還需要建立被編碼計算與真實函數之間的數學誤差界。[Halo2 官方說明](https://zcash.github.io/halo2/design/proving-system/circuit-commitments.html)。

目前主版本的 Hermite gate（電路限制式,檢查指定運算關係）檢查

\[
\mathrm{output}\cdot S^4+\mathrm{remainder}=\mathrm{RHS}_{\rm Hermite}.
\]

而且程式確實把 **input 與 output 都綁定到公開 instance（公開輸入欄位,驗證者用來核對的值）**；不能把它描述成沒有公開輸出。[Hermite 限制式](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/rust_halo2/src/circuits/full_circuit.rs:211)、[公開 input/output 綁定](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/rust_halo2/src/circuits/full_circuit.rs:440)。

不過，從有限體等式提升為預期的有號整數運算，仍須完整核對範圍、餘數、編碼與所有相關限制式。本次只指出已讀程式實際寫了什麼，不據此宣告整個電路已完成健全性證明。

數值容許值 \(\varepsilon\) 的單位是 GELU 輸出值；soundness error（健全性錯誤機率,不成立的敘述仍被驗證者接受的機率）則是機率。兩者沒有自動換算公式。即使已正確證明某個近似計算被執行，其數值誤差仍取決於近似方法與參數。

## 3. 可以承諾的總誤差預算

對 exact-erf GELU，

\[
\sup_{x\in\mathbb R}|f^{(4)}(x)|=\frac4{\sqrt{2\pi}},\qquad
C_4=\frac1{96\sqrt{2\pi}}\approx0.00415564875418.
\]

若 \(\widehat x\) 位於正確插值區間內，\(h\) 是區間寬度，可以使用

\[
\boxed{E_{\rm raw}\le C_4h^4+L_f\delta_x+\delta_V+\frac h4\delta_D+E_{\rm eval}.}
\]

每一項的意思如下。

| 項目 | 量度的誤差 |
|---|---|
| \(C_4h^4\) | 使用精確端點值與導數時，cubic Hermite（分段三次插值,用兩端高度與斜率補出曲線）本身的誤差 |
| \(L_f\delta_x\) | 輸入量化：\(\delta_x\ge|\widehat x-x|\)，\(L_f\) 是輸入誤差最多被函數放大的倍率 |
| \(\delta_V\) | 表格端點值相對真實函數值的最大誤差 |
| \(h\delta_D/4\) | 表格內尚未乘上 \(h\) 的導數，其最大誤差對輸出的影響 |
| \(E_{\rm eval}\) | 實際求值與最後取整造成的誤差 |

若只比较 \(f(\widehat x)\)，移除 \(L_f\delta_x\)。此式來自 Hermite 基底與三角不等式；完整推導及前提已記錄於 [9/6 公式查核](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/docs/research/2026-09-06-hermite-floor-formula-audit.md:7)。

所有 \(\delta\) 都必須涵蓋指定域的最大誤差，包含產表時數值計算本身的誤差。表格外輸入、錯誤的區間位置、中間整數溢位、額外取整或輸出轉型，也不能默認已被此式涵蓋。[公式成立條件](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/docs/research/2026-09-06-hermite-floor-formula-audit.md:51)。

### 目前 A=2048、h=0.25 配置的條件式數值

目前原始碼常數為 \(A=2048\)、\(S=512\)、\(C=262144\)，因此 \(h=S/A=0.25\)、\(C=S^2\)。產表存的是 \(V=\operatorname{round}(Af)\)、\(D=\operatorname{round}(Cf')\)。帶餘數的整數求值函式最後向下取整，因此對還原實數的取整誤差可取 \(E_{\rm eval}=1/A\)，不能自動當成最近取整的 \(1/(2A)\)。[程式常數](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/rust_halo2/src/lib.rs:19)、[產表](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/python_pipeline/formal/gen_gelu_params.py:136)、[帶餘數求值](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/rust_halo2/src/hermite.rs:87)。

若輸入與表格確實符合相對真值的理想最近取整，並符合前述運算條件，則

\[
\delta_x=\delta_V=\frac1{2A},\quad \delta_D=\frac1{2C},\quad
L_f=\Phi(\sqrt2)+\sqrt2\phi(\sqrt2)\approx1.12890414518515.
\]

代入得到：

| 比較目標 | 條件式最大誤差上界 |
|---|---:|
| 理想 Hermite 相對 exact-erf | 0.0000162330029460 |
| 實作輸出相對 \(f(\widehat x)\) | 0.0007487740872356 |
| 實作輸出相對原始 \(f(x)\) | 0.0010243854508062 |

因此，**目前這個上界不能保證對原始 \(x\) 的誤差 ≤0.001**；但它也沒有證明實際最大誤差一定大於 0.001。上界可能保守，各項誤差可能抵消。要把聲明收緊，需要針對實際表格與合法域進一步核對，而不是把此上界稱為必然到不了的 error floor（誤差下限,無論怎麼調整都無法低於的誤差）。

這組數值不能與 `src/experiments/hermite_floor` 使用 \(A=262144\) 的實驗混用。另因目前求值式依賴 \(C=S^2\)，改 \(h\)、\(A\) 或 \(C\) 時必须一起核對尺度關係。[設定差異及代數條件](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/docs/research/2026-09-06-hermite-floor-formula-audit.md:65)。

### 半個 LSB 並不保證取整後整數相同

LSB（最低有效位單位,還原成實數後相鄰整數輸出的間距）若為 \(\Delta\)，即使 \(|\widehat y-y|<\Delta/2\)，兩值仍可能位於取整分界的兩側。例如 \(\Delta=1\)，\(y=0.4999\)、\(\widehat y=0.5001\)，差只有 0.0002，最近取整卻得到 0 與 1。

要保證整數相同，需要誤差小於真值距離相應取整分界的距離，且採相同取整規則；對任意接近分界的輸入，不存在固定正容許值可以單靠這個條件保證整數一致。此處為直接數學反例，不能用「小於半格」取代整數一致性驗證。

## 4. 現有模型結果能支持到哪裡

目前讀到的兩組 Hermite 完整評估使用同一設定：\(h=0.25\)、輸入 scale（縮放倍率,將實數放大後存成整數）2048、導數 scale 262144、12 層全部替換、exact-erf baseline（比較基準,用作對照的模型）。

| 既有資料 | WikiText-2 | LAMBADA 1000 |
|---|---:|---:|
| 評估段數 | 2185 | 1000 |
| token-weighted PPL，基準 → Hermite | 72.344783 → 72.314181 | 90.003613 → 89.922286 |
| 上列 PPL 相對變化 | −0.04230% | −0.09036% |
| mean KL | 0.0000129305 | 0.0000182888 |
| 最後位置 top-1 一致率 | 99.6796% | 99.9% |
| 所有已測樣本與層的最大 `local_max_abs` | 0.0009667873 | 0.0009666681 |

PPL（困惑度,衡量模型對真實文字有多難預測）越低通常代表此資料上的預測損失越小；KL（分布差異,衡量兩模型給各候選詞的機率分配改變多少）補充模型行為的漂移；top-1（最高機率選項,模型當下最可能選出的詞）一致率量度兩模型是否作出相同選擇。上述 PPL 略降是既有測試的觀測，不能據此主張一般情況下模型變好了。

數值來自 [WikiText-2 結果](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/results/gpt2_eval/gpt2_wikitext2_erf_baseline_full_eval.json:1) 與 [LAMBADA 結果](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/results/gpt2_eval/gpt2_lambada1000_erf_baseline_eval.json:1)。最大 `local_max_abs` 是本次從既有 `samples[*].gelu_layer_errors[*]` 聚合，**不是全域最大誤差，也不是新的模型執行**。這裡的 exact-erf 是有限精度 `F.gelu(..., approximate="none")` 的實作值；模型測量仍含浮點運算效應，不能等同相對數學真值的全域保證。

`local_*` 比較同一輸入上的 Hermite 與 exact-erf；`drift_*` 比較替換後模型與基準模型在該層的輸出，包含先前層改變造成的累积影響。單一函數的 \(\varepsilon\) 應使用前者或解析界，不能用後者替代。[兩類誤差的計算](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/python_pipeline/formal/evaluate_gpt2_zk_gelu.py:246)。

目前最後位置的一致率是每段最後一個位置的兩模型預測比較，不是 LAMBADA 答案正確率，也不是所有 token（文字單位,模型每次處理的一小段文字）的 top-1 一致率。[一致率計算](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/python_pipeline/formal/evaluate_gpt2_zk_gelu.py:307)。

### 既有 0.1% 門檻有聚合定義歧義

專案重現文件已列出「PPL 相對變化率 ≤0.1%」及「最後位置 top-1 一致率 ≥0.99」。這是專案的既有研究準則，不是已找到的通用業界或學界門檻。[既有判斷標準](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/EXPERIMENT_REPRODUCTION.md:103)。

但是文件後續引導讀者看 `mean_baseline_ppl`、`mean_patched_ppl`，未釘死所用聚合方式。腳本同時輸出：

\[
\mathrm{PPL}_{\rm token}=\exp\left(\frac{\sum_i n_i\,\mathrm{NLL}_i}{\sum_i n_i}\right),
\qquad
\mathrm{mean\_PPL}=\frac1m\sum_i\exp(\mathrm{NLL}_i),
\]

其中 \(n_i\) 是每段有效預測 token 數，NLL（負對數似然,模型對正確文字預測不準所付出的損失）先在每段取平均。兩式不相等。WikiText 的 `mean_PPL` 為 982.744780 → 980.245618，相對變化 −0.2543%；若要求絕對相對變化不超過 0.1%，它與 token-weighted 指標會得出不同結論。[文件欄位清單](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/EXPERIMENT_REPRODUCTION.md:185)、[聚合實作](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/python_pipeline/formal/evaluate_gpt2_zk_gelu.py:347)。

建議明確採用

\[
\left|\frac{\mathrm{PPL}_{H,\rm token}}{\mathrm{PPL}_{\rm erf,token}}-1\right|\le0.001,
\qquad \mathrm{last\_token\_top1\_match}\ge0.99.
\]

在這個明確定義下，上述兩組既有結果通過；不應倒推聲稱歷史文件原本就毫無歧義。若研究目標只限制品質退化，也可採不加絕對值的單側條件，但必須事先明說，且配合 KL 或一致率防止把行為大改誤稱為數值忠實。

官方 PPL 定義是平均 token NLL 的指數。對固定上下文模型，Hugging Face 建議 sliding window（滑動視窗,保留前文並逐段評估後面的文字）。目前腳本逐非空非標題行取樣、最多截64 token，應稱為專案內此評估協定下的 PPL，不能直接當作標準完整語料分數。[官方 PPL 文件](https://huggingface.co/docs/transformers/en/perplexity)、[文本取樣](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/python_pipeline/formal/evaluate_gpt2_zk_gelu.py:62)、[截斷設定](/Users/jerry/Desktop/THThesis/YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/python_pipeline/formal/evaluate_gpt2_zk_gelu.py:295)。

## 5. 能不能由模型要求數學反推 epsilon？

可以寫出充分條件，但需要下游對擾動的可靠放大倍率。以下是直接的數學推導，並非目前模型已完成的保證。

若第 \(\ell\) 層 GELU 輸出向量在最大分量範數下的誤差不超過 \(\varepsilon_\ell\)，且已在涵蓋所有相關輸入與擾動的域上證明其下游放大倍率為 \(C_\ell\)，則透過逐層替換的三角不等式可得

\[
\boxed{\|\widehat z-z\|_\infty\le\delta\le\sum_\ell C_\ell\varepsilon_\ell,}
\]

其中 logits（未正規化分數,模型為各候選詞打出的原始分數）為 \(z\)。\(C_\ell\) 必須對涉及的中間模型與擾動域都成立；從有限樣本估出的倍率只能用於選參，不能寫成 certified bound（經證明上界,對指定域內所有情況成立的限制）。

若基準模型的第一、第二高分差為 margin（領先差距,第一名比第二名多幾分）\(m\)，則 \(m>2\delta\) 保證該位置 top-1 不變。接近並列的位置可能需要很小的誤差才能保證相同，這說明 activation 最大誤差與選詞一致率之間沒有單一通用換算值。

對某個正確詞 \(y\)，\(\mathrm{NLL}(z,y)=\log\sum_j e^{z_j}-z_y\)。若每個 logit 都最多改變 \(\delta\)，兩项各最多改變 \(\delta\)，所以每個 token 的 NLL 改變最多 \(2\delta\)。在相同評估 token 與上下文規則下，

\[
e^{-2\delta}\le\frac{\mathrm{PPL}_H}{\mathrm{PPL}_{\rm erf}}\le e^{2\delta}.
\]

要保證 PPL 的絕對相對變化不超過 \(r>0\)，充分條件是

\[
\boxed{\delta\le\frac{\log(1+r)}2.}
\]

例如沿用 \(r=0.001\)，需要 \(\delta\le0.0004997501665\)。若每層採相同 \(\varepsilon\)，再要求 \(\varepsilon\le\log(1+r)/(2\sum_\ell C_\ell)\)。**目前未取得這些經證明的 \(C_\ell\)，因此還不能用這個式子替目前 GPT-2 算出有保證的 GELU epsilon。** 一般全模型放大界也可能很保守；實驗仍可用來判斷實際可用配置。

## 6. 建議的可執行研究流程

1. **先固定下游容忍度。** 使用 exact-erf 基準、相同模型權重與評估方式；可沿用已釐清的 token-weighted PPL 0.1% 與最後位置一致率99%，以 KL 與逐層誤差輔助解釋。這一步決定「可接受」是什麼，不先猜 epsilon。
2. **在 calibration set（選參資料,用來調整設定的資料）尋找通過的配置。** 若先分析理想 Hermite，可單獨掃描 interval size；實際現有求值式則可先固定输入 \(A\)，讓 \(h\) 與 \(S=Ah\)、\(C=S^2\) 依合法整數尺度一起調整，並分項觀察誤差，不能任意固定 \(A,C\) 而只改 \(h\)。每次記錄完整 \((A,C,h)\)、表格範圍、取整規則及 local 誤差。用現有 \(h=0.25,A=2048,C=262144\) 作為起點，因為已有模型結果可對照。
3. **對候選配置補上解析與域核對。** 檢查公式前提、實際端點與導數誤差、全部合法整數輸入或可證明的區間界，並明確區分原始 \(x\) 與量化 \(\widehat x\)。若主張涵蓋原始連續輸入，還須納入量化格內輸入差異；只掃整數格點不能直接宣稱已覆蓋所有原始輸入。
4. **在 held-out set（保留測試資料,選參期間不查看的資料）確認結果。** 先鎖定候選與判定標準，再做配對比較；可對相同樣本的差值重抽樣估計不確定範圍。既有已讀測試結果不再冒充全新的保留測試；若要推廣至其他資料分布，另準備適合的資料。
5. **從通過數值與模型要求的候選中選 cost（成本,例如表格大小與證明時間）最小者。** 記錄這個配置的 \(\varepsilon\) 保證或觀測範圍及來源，避免把「這組可用」寫成「所有誤差小於此值的模型都一定可用」。最粗的 \(h\) 不自動等於最低證明成本；\(S=Ah\) 也會改變相關範圍表，應按完整配置核對並實測。表格大小可先估算，實際證明成本須在後續實測；本次沒有新成本測量。

因此，當下合理的研究決策是：以既有配置為第一個候選，先釐清模型通過標準，再測量附近的配置。僅靠目前兩個資料集的有限樣本，不能得到唯一或最大的可接受 value error。

已做：查核程式、既有模型數據與官方定義，重算誤差上界及 PPL 變化。

是否成立：條件式數學界與既有結果能支持候選設計；模型通用門檻與完整電路健全性尚未由本次研究證明。

下一步：將 token-weighted PPL 的明確判定式與固定 exact-erf 基準納入下一輪選參實驗規格。
