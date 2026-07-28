# GPT-2／GELU 與 LLaMA-2／SiLU／SwiGLU 的 Hermite-LUT 公平比較研究計畫

> 狀態：研究設計已確認，新增實驗尚未執行
> 主要語言：繁體中文
> 名詞定義：[`CONTEXT.md`](../../CONTEXT.md)
> 既有 SiLU 結果：[`results/llama_silu_swiglu_eval/REPORT.zh-TW.md`](../../results/llama_silu_swiglu_eval/REPORT.zh-TW.md)

## 1. 研究目的

本研究要回答的主要問題是：

> YCRepo 在 GPT-2／exact-erf GELU 上使用的 Hermite-LUT 方法，移植到
> LLaMA-2／native SiLU／SwiGLU 後，是否仍能維持模型行為與 proof
> 可驗證性；局部 activation 誤差又會如何受到不同 MLP 架構影響？

主要研究主張限定為：

> Hermite-LUT 具有跨 activation 與跨模型架構的可遷移性；但局部
> approximation error 如何傳到 MLP output、logits 與 model-quality
> outcomes，受到模型架構與 activation distribution 的條件限制。

本研究不預設 SiLU 優於 GELU、SwiGLU 優於一般 MLP，也不預設
8,192 是最佳 budget。所有有利與不利結果都必須保留。

## 2. 為什麼現有結果還不能直接比較

目前 GPT-2 與 LLaMA-2 結果存在以下不對稱：

1. GPT-2 正式 Hermite model-level evaluation 只有 512 budget；LLaMA-2
   已有 512、8,192、32,768。
2. GPT-2 的正式 baseline 是 exact-erf GELU，不是 pretrained GPT-2
   原生的 tanh-approximate GELU。
3. GPT-2 舊 evaluator 的 KL 計算沒有與 LLaMA-2 一樣明確使用 FP64。
4. GPT-2 沒有使用相同定義輸出每層 post-MLP projection error。
5. GPT-2 與 LLaMA-2 的 tokenizer、層數、hidden size、參數量、MLP
   結構與 baseline logits scale 都不同。
6. GPT-2 activation proof 使用 196,608 個輸入；SiLU proof 使用
   176,128 個輸入，歷史 runtime 不能歸因於 activation identity。
7. GELU 歷史 domain 是 `[-64, 64]`；SiLU model evaluation domain 是
   `[-128, 128]`。相同 budget 並不代表相同 interval width。

因此：

- 可以比較每個模型「相對自己的 baseline 改變多少」。
- 不能直接以 baseline perplexity 判斷哪個模型較好。
- raw logits RMSE 只能作模型內診斷，不能用來作跨模型排名。
- 只有共享 domain、grid、scales 與 arithmetic 的 standalone
  activation 實驗，才能隔離 GELU／SiLU 函數本身。

## 3. 目前證據與研究動機

### 3.1 512-budget model-level 結果

以下數字使用各模型自己的 baseline。GPT-2 baseline 是 exact-erf GELU；
LLaMA-2 baseline 是 native SiLU／SwiGLU。

| Corpus | 模型 | relative ΔPPL | Top-1 agreement | mean KL | local activation RMSE | logits RMSE |
|---|---|---:|---:|---:|---:|---:|
| WikiText-2 | GPT-2/GELU | −0.042300% | 0.996796 | 1.293e−5 | 2.587e−4 | 1.739e−1 |
| WikiText-2 | LLaMA-2/SiLU | +0.009903% | 0.997254 | 1.684e−5 | 4.290e−4 | 1.337e−2 |
| LAMBADA-1000 | GPT-2/GELU | −0.090360% | 0.999000 | 1.829e−5 | 2.574e−4 | 1.130e−1 |
| LAMBADA-1000 | LLaMA-2/SiLU | −0.040973% | 0.995000 | 1.833e−5 | 4.282e−4 | 1.765e−2 |

初步可見：

- 四組都通過 model-quality non-degradation gate。
- SiLU 的 local RMSE 較大，但 LLaMA raw logits RMSE 較小；這不代表
  LLaMA 必然較穩定，因為兩個模型的 logits scale 不同。
- WikiText-2 上兩個模型的 ΔPPL 方向不同。
- LAMBADA 上兩個模型的 mean KL 幾乎相同，但 ΔPPL 幅度不同。

### 3.2 LLaMA-2 三個 budgets

| Budget | Wiki ΔPPL | Wiki Top-1 | Wiki local RMSE | Wiki logits RMSE | LAMBADA ΔPPL | LAMBADA Top-1 |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | +0.009903% | 0.997254 | 4.290e−4 | 1.337e−2 | −0.040973% | 0.995 |
| 8,192 | −0.00000993% | 1.000000 | 2.230e−6 | 7.622e−5 | −0.000201% | 1.000 |
| 32,768 | −0.00000799% | 1.000000 | 1.443e−7 | 1.145e−5 | −0.0000226% | 1.000 |

8,192 到 32,768 仍大幅降低 numerical error，但 model behavior 已接近
完全一致。是否在 GPT-2 也出現相同 diminishing returns，必須補跑
model-level budgets 才能確認。

### 3.3 SwiGLU 的 `0.45–0.47×` 現象

現有 LLaMA-2 結果中：

| Corpus／budget | product RMSE ÷ local SiLU RMSE |
|---|---:|
| WikiText-2／512 | 0.4467 |
| WikiText-2／8,192 | 0.4744 |
| WikiText-2／32,768 | 0.4706 |
| LAMBADA／512 | 0.4517 |
| LAMBADA／8,192 | 0.4811 |
| LAMBADA／32,768 | 0.4782 |

這代表真實 LLaMA-2 run 中，SiLU local error 經過與 up branch 的乘法
後，raw product RMSE 約剩 45% 至 48%。它不是「SwiGLU 比 GELU MLP
好 55%」的證據。

若 native 與 Hermite path 共用同一個 `up`：

```text
native_product  = exact_silu(gate) × up
patched_product = hermite_silu(gate) × up

product_error = local_silu_error × up
```

因此 ratio 取決於 Hermite error 發生位置所對應的 up-branch
distribution。這個可驗證關係是四組 MLP 與 up-branch 實驗的主要動機。

### 3.4 Corpus-dependent signed bias

512 budget 的 relative ΔPPL：

| 模型 | WikiText-2 | LAMBADA |
|---|---:|---:|
| GPT-2/GELU | −0.042300% | −0.090360% |
| LLaMA-2/SiLU | +0.009903% | −0.040973% |

LLaMA-2 WikiText-2 的 paired 95% CI 是
`[+0.005411%, +0.014404%]`；LAMBADA 是
`[−0.047434%, −0.034467%]`。方向在兩個 corpora 間翻轉，且兩個 CI
都未跨過零。這支持進一步研究 corpus activation distribution 與
signed approximation bias 的交互作用，但負 ΔPPL 不得寫成模型改善。

### 3.5 歷史 proof 成本

| 歷史 proof | Input count | Total prover | Proof | Proof size |
|---|---:|---:|---:|---:|
| GPT-2/GELU 32,768 | 196,608 | 18.025 s | 11.633 s | 11,680 bytes |
| LLaMA/SiLU 32,768 | 176,128 | 16.374 s | 10.390 s | 11,680 bytes |

input count 與 public instance size 不同，因此 runtime 不能歸因於
activation identity。相同 proof size 則支持「circuit cost 可能主要由
shape、budget 與 layout 決定」這個待驗證假設。

## 4. 研究問題與可被推翻的假設

### RQ1：跨模型可遷移性

Hermite-LUT 在 GPT-2／GELU 與 LLaMA-2／SiLU／SwiGLU 上，能否於三個
corpora、三個 budgets 維持 model-quality non-degradation gate？

- H1：每個 model × corpus × budget arm 都能完成並產生可稽核結果。
- H1a：是否通過 gate 是研究結果，不是實驗完成條件。
- 反例：任何 arm 的 `relative ΔPPL > +0.1%` 或 Top-1 `< 0.99`。

### RQ2：函數本身的近似難度

在共享 `[-128, 128]` domain、相同 grid、budget、fixed-point scales
與 circuit arithmetic 下，GELU 與 SiLU 的 Hermite error profile 是否
不同？

- 報告 total、interpolation 與 fixed-point/rounding error。
- 不以原生 model activation distribution 回答此問題。

### RQ3：架構條件式誤差傳播

activation identity、gating 與兩者交互作用，如何改變 local error 到
MLP output 的 normalized propagation gain？

- 四組為 GELU MLP、SiLU MLP、GEGLU、SwiGLU。
- 結果必須同時在 parameter-matched 與 width-matched 設計報告。
- 不設 10% 或其他任意 mechanism pass/fail threshold。

### RQ4：SwiGLU `0.45–0.47×` 的條件

LLaMA-2 的 product/local ratio 是否可由 error-weighted up-branch
distribution 解釋？它在 layers、corpora、budgets 與受控 up scales
之間是否保持相同方向？

### RQ5：Corpus-conditioned signed bias

ΔNLL／ΔPPL 的方向是否與 corpus、sample difficulty、sequence length、
activation error sign／magnitude 或特定 layers 有關？

### RQ6：Budget transferability

512、8,192、32,768 的 quality-versus-cost frontier 是否在 GPT-2 與
LLaMA-2 呈現相似形狀？8,192 的 diminishing returns 是否可跨模型
重現？

### RQ7：Activation identity 與 proof cost

固定 proof shape、input、domain、scales、budget 與 layout 後，只改
GELU／SiLU LUT 與 witness，proving cost 是否仍有可重現差異？

## 5. 固定研究邊界

### 5.1 納入範圍

- GPT-2 native tanh-GELU sensitivity arm。
- GPT-2 exact-erf baseline 與 Hermite 512／8,192／32,768。
- LLaMA-2 native SiLU／SwiGLU baseline 與 Hermite
  512／8,192／32,768。
- WikiText-2、LAMBADA-1000、PTB-1000。
- GPT-2 12 層與 LLaMA-2 32 層的 aligned layerwise trace。
- 四組 controlled MLP block。
- Controlled GELU／SiLU activation grid。
- Matched standalone activation proof-cost benchmark。
- 現有 GPT-2 ZKTorch-style SF8 結果作背景表格。

### 5.2 不納入範圍

- ZKTorch-style SiLU 實作。
- 在 pretrained GPT-2 內直接換成 SwiGLU。
- 在 pretrained LLaMA-2 內直接換成 GELU MLP。
- 重新訓練四個大型語言模型。
- SwiGLU、MLP、attention 或 full-model proof。
- 宣稱 SiLU、GELU、SwiGLU 或任何 budget 普遍優越。
- 直接以不同 tokenizer 的 baseline PPL 作模型排名。

## 6. 實驗矩陣

### E0：歷史結果正規化與 provenance audit

目的：把現有 GPT-2 與 LLaMA-2 結果轉成同一命名與 metric schema，
同時保留原始 artifacts。

必要工作：

1. 記錄 checkpoint、tokenizer、revision、precision、corpus manifest、
   max length、domain、budget、scales、LUT hash 與 evaluator commit。
2. 將 GPT-2 歷史 exact-erf baseline 明確標記，不稱為 native GPT-2。
3. 標記舊 GPT-2 KL 的 precision，禁止與新 FP64 KL 作極小量級的直接
   比值結論。
4. 舊資料可重算的 aggregate 應由 per-sample records 重算；缺少必要
   tensors 的 metric 必須透過新 run 取得。

### E1：Controlled Activation-Function Comparison

| 變數 | 固定設定 |
|---|---|
| Functions | exact-erf GELU、SiLU |
| Domain | `[-128, 128]` |
| Budgets | 512、8,192、32,768 |
| Grid | 相同 deterministic FP64 grid，至少 1,048,576 點，另包含 interval knots |
| Arithmetic | circuit-faithful input quantization、LUT、integer cubic identity、quotient、output scale |
| Output | error distribution、error-by-x、signed error、runtime、artifact hash |

每個 function／budget 分解：

1. `exact activation → floating Hermite`：interpolation error。
2. `floating Hermite → circuit-faithful Hermite`：fixed-point／rounding error。
3. `exact activation → circuit-faithful Hermite`：total error。

主要 metrics：

- mean／median／max absolute error
- RMSE
- P95／P99／P99.9
- signed mean error
- relative L2
- 最大誤差位置與 domain bins

此實驗可以作受控函數結論，但不能作 model-quality 結論。

### E2：GPT-2 Baseline Sensitivity

同一 GPT-2 checkpoint、inputs 與 precision 下比較：

```text
native tanh-approximate GELU
            ↓ activation-replacement drift
exact-erf GELU
```

輸出與 Hermite arms 使用相同的 NLL、PPL、Top-1、Top-10、FP64 KL、
relative L2、cosine 與 layerwise schema。此 arm 只界定 baseline
replacement drift，不併入 Hermite approximation effect。

### E3：Matched Full-Model Evaluation

#### GPT-2 arms

1. Native tanh-GELU sensitivity baseline。
2. Exact-erf GELU primary baseline。
3. Hermite GELU 512。
4. Hermite GELU 8,192。
5. Hermite GELU 32,768。

#### LLaMA-2 arms

1. Native SiLU／SwiGLU primary baseline。
2. Hermite SiLU／SwiGLU 512。
3. Hermite SiLU／SwiGLU 8,192。
4. Hermite SiLU／SwiGLU 32,768。

#### Corpora

| Corpus | Source texts | 用途 |
|---|---:|---|
| WikiText-2 | 2,185 filtered test samples | 與 YCRepo 完整對齊 |
| LAMBADA | 固定 1,000 samples | 語言模型與 last-word task |
| PTB-1000 | 固定 1,000 test texts | 新聞 domain 的 signed-bias 驗證 |

共同規則：

- Source text manifests 對兩個模型相同。
- tokenizer-specific token 與 label counts 分別報告。
- max sequence length 維持 64。
- model execution 維持 FP32。
- 所有 Hermite arms patch 每一層。
- 不允許 clamping、exact-activation fallback 或 sample deletion。
- KL 以 FP64 log-softmax 計算。
- resume artifacts 必須驗證 model、tokenizer、manifest、config、LUT、
  metric schema 與 code identity。

PTB-1000 manifest：

1. 固定 dataset revision 與 test split。
2. 移除空白文字。
3. 以固定 seed `20260728` 選取 1,000 筆，再依原始 index 排序。
4. 保存原始 index、text hash、manifest hash 與 dataset provenance。

### E4：Aligned Layerwise MLP Output Trace

#### GPT-2 每層 boundary

1. `gelu_local`：相同 preactivation 上 exact-erf 與 Hermite 的差異。
2. `gelu_accumulated`：patched hidden state 到此層後累積的 activation drift。
3. `mlp_output`：經 `c_proj` 後、加入 residual 前的 MLP output drift。
4. `block_output`：加入 residual 後的選配診斷，不取代 `mlp_output`。
5. `logits`：全部 12 層後的 final output drift。

#### LLaMA-2 每層 boundary

1. `silu_local`
2. `silu_accumulated`
3. `swiglu_product`
4. `mlp_output`
5. `block_output`（選配）
6. `logits`

每個可比較 boundary 報告：

- raw RMSE、mean／max absolute error、P95／P99／P99.9
- relative L2
- cosine similarity／distance
- reference RMS
- normalized propagation gain
- per-layer count 與 aggregation method

raw RMSE 只在同模型、同 boundary 解讀。跨模型機制比較使用 relative
L2、cosine 與 normalized propagation gain。

### E5：Factorial `2 × 2` MLP Propagation Experiment

四組：

| Gating | GELU | SiLU |
|---|---|---|
| 無 | GELU MLP | SiLU MLP |
| 有 | GEGLU | SwiGLU |

公式：

```text
ungated: y = W_down(f(W_act x))
gated:   y = W_down(f(W_gate x) × W_up x)
```

#### 主要 parameter-matched 設計

| 項目 | Ungated | Gated |
|---|---:|---:|
| `d_model` | 768 | 768 |
| intermediate width | 3,072 | 2,048 |
| 主要 matrix parameter count | 約 4.72M | 約 4.72M |

#### Width-matched sensitivity 設計

| 項目 | Ungated | Gated |
|---|---:|---:|
| `d_model` | 768 | 768 |
| intermediate width | 3,072 | 3,072 |
| 主要 matrix parameter count | 約 4.72M | 約 7.08M |

共同設定：

- 30 個預先列出的 paired random seeds。
- 每個 seed 至少 512 個 `d_model=768` synthetic inputs。
- 主輸入為標準化 Gaussian；`0.5×` 與 `2×` input scale 作 sensitivity。
- variance-preserving weight initialization。
- 同一 architecture 內 GELU／SiLU arms 共用完全相同 weights。
- budgets 為 512、8,192、32,768。
- exact 與 Hermite paths 使用相同 inputs、weights 與 accumulation order。
- 不使用任意 10% mechanism gate。

主要 seed-level contrasts：

1. Activation effect：SiLU − GELU，分別在 ungated／gated 內計算。
2. Gating effect：gated − ungated，分別在 GELU／SiLU 內計算。
3. Interaction：
   `(SwiGLU − SiLU MLP) − (GEGLU − GELU MLP)`。
4. Matching sensitivity：上述方向是否在兩種 matching design 一致。

報告 exact effect size、paired 95% CI、全部 seed values 與兩種 matching
結果，不設 mechanism pass/fail threshold。

### E6：Up-Branch Sensitivity Analysis

#### 真實 LLaMA-2

每層、corpus、budget 記錄：

- up-branch RMS、absolute percentiles 與 sign distribution
- `product RMSE / local SiLU RMSE`
- error-weighted up magnitude
- `|local error|` 與 `|up|` 的 binned relationship
- 大 local-error positions 所對應的 up distribution

驗證 identity：

```text
product_error == local_silu_error × shared_up
```

若數值不一致，應視為 instrumentation 或 boundary 定義錯誤。

#### 受控 sweep

使用 up scale：

```text
0.25×、0.5×、1×、2×、4×
```

另比較：

1. 原始 paired gate／up。
2. 將 up 位置 shuffle，破壞 error-location 關係。
3. 將大 `|up|` 對齊大 `|local error|`。
4. 將小 `|up|` 對齊大 `|local error|`。

目的不是證明 gating 永遠抑制誤差，而是找出 attenuation／amplification
成立的條件。

### E7：Corpus-Conditioned Signed-Bias Analysis

每個 model／corpus／budget 計算：

- per-sample ΔNLL distribution
- mean、median、trimmed mean
- 正 ΔNLL、負 ΔNLL 與近零樣本比例
- paired bootstrap relative ΔPPL 95% CI
- ΔNLL 與 sequence length、baseline NLL 的 Spearman correlation
- ΔNLL 與 local signed error、local absolute error 的關係
- layerwise signed／absolute drift 與 corpus 的關係
- 512、8,192、32,768 間方向是否一致

預先定義的主要 corpus interaction 是：

```text
WikiText-2 vs LAMBADA vs PTB-1000
```

探索性 layer／token 分析必須明確標示 exploratory；不得從大量相關性中
只挑有利項目。若需要多重比較，使用 FDR correction 並同時保存未調整
effect sizes。

### E8：Matched Activation Proof-Cost Benchmark

GELU 與 SiLU 固定：

- 同一個 input tensor 與 hash
- 同一 input count
- domain `[-128, 128]`
- 同一 fixed-point scales
- budgets 512／8,192／32,768
- packed4、相同 `k`
- 相同 Halo2 circuit code 與 build
- 相同機器與 runtime environment

只改：

- activation-specific LUT values
- activation-specific witness／expected outputs

測量：

- LUT／witness generation
- key generation
- proof generation
- verification
- total prover time
- peak RSS
- params、VK、proof、public instances 與 LUT size

Runtime protocol：

1. 記錄一個 cold run。
2. 每組另跑五個 warm repetitions。
3. 報告全部 values、median 與 IQR，不只報最佳值。
4. GELU／SiLU 交錯執行，降低系統溫度或背景負載的順序偏差。

### E9：Budget Transferability／Pareto Analysis

每個 model／corpus／budget 整合：

- absolute relative ΔPPL
- Top-1／Top-10／FP64 KL
- local、MLP output、logits relative L2
- controlled activation error
- prover／verification time
- peak memory
- LUT、public instances、proof artifact sizes

報告：

1. Model-stability 優先：通過 gate 的最小 budget。
2. Numerical-fidelity 優先：誤差最低的 budget。
3. Proof／storage 優先：成本較低且品質符合需求的 budget。
4. Pareto non-dominated budgets。
5. 512→8,192 與 8,192→32,768 的 marginal improvement。

除非兩個模型與三個 corpora 都支持相同方向，否則不得稱某 budget 為
cross-model sweet spot。

## 7. Metric 階層與判讀方式

### 7.1 主要 model-quality outcomes

- token-weighted NLL
- relative ΔPPL
- paired bootstrap 95% CI
- LAMBADA standard last-word exact-match accuracy

NLL 與 PPL 是同一品質訊號的兩種表示，不當作兩份獨立證據。

### 7.2 Model-behavior stability

- last-token Top-1 agreement
- all-position Top-10 overlap
- FP64 KL divergence

Top-1 agreement 表示 baseline 與 patched model 是否選同一答案，不代表
答案正確；LAMBADA accuracy 補足 task correctness。

### 7.3 Cross-model propagation diagnostics

- relative L2
- cosine similarity／distance
- normalized propagation gain

`RMSE / reference RMS` 與 relative L2 在同一元素集合下數學等價，因此
不重複報告 normalized RMSE。

### 7.4 Within-model diagnostics

- raw RMSE
- mean／max absolute error
- P95／P99／P99.9
- reference／candidate RMS

不得以 GPT-2 與 LLaMA-2 的 raw logits RMSE 直接排名。

### 7.5 正式 gate

唯一使用的 model-quality non-degradation pass/fail gate：

```text
relative ΔPPL ≤ +0.1%
last-token Top-1 agreement ≥ 0.99
```

Confidence intervals、relative L2、cosine、propagation gain 與 factorial
contrasts 都作完整連續數值報告，不新增任意百分比 gate。
負 ΔPPL 通過 PPL gate，但不據此宣稱 approximation 改善 pretrained
model。

## 8. 統計與重現性

### Full-model

- sample 是 paired unit；baseline 與 Hermite 必須使用同一 source text。
- relative ΔPPL 使用 2,000 次 paired nonparametric bootstrap。
- 固定 bootstrap seed 並保存 per-sample records。
- 所有 aggregate 從 per-sample records 重算，不維護另一條獨立統計路徑。

### Factorial MLP

- random seed 是 paired unit。
- 固定 30 seeds，完整保存 seed list、weights provenance 與 seed-level
  metrics。
- 以 seed-level paired bootstrap 產生 95% CI。
- 同時報告 parameter-matched 與 width-matched，不合併掩蓋差異。

### Runtime

- 保存硬體、OS、Python、PyTorch、Rust toolchain、build mode 與 process
  environment。
- 報告所有 repetitions，不只最佳時間。
- full-model 與 proof runtime 不跨不同硬體作直接比值結論。

## 9. 實作品質與驗證要求

### Unit／property tests

1. relative L2、cosine、RMSE、percentiles 與 FP64 KL 的手算小例。
2. `normalized RMSE == relative L2` 的等價測試。
3. exact arm 對自己必須得到零 error、Top-1 1、KL 0。
4. scalar witness 與 batched circuit-faithful evaluator parity。
5. `product_error == local_error × shared_up`。
6. seed、manifest、resume 與 artifact hash determinism。
7. 無 clamping、fallback、NaN、Infinity 或 out-of-domain values。
8. aggregation 必須對 count／reference norm 作正確加權。

### Integration tests

1. 小模型／少量 samples 跑完整 GPT-2 與 LLaMA result schema。
2. GPT-2 每層確實產生 post-MLP projection boundary。
3. 三個 corpora 使用預期 manifest identity。
4. 三個 budgets 的 LUT、config、witness identity 不可混用。
5. proof 必須由 production verifier 獨立驗證。

### Research integrity checks

- 實驗完成與結果是否有利分開判定。
- gate failure 不得刪除或重跑到通過為止。
- exploratory 分析與 predeclared primary analysis 分開標示。
- 所有 charts 必須可由 machine-readable results 重建。

## 10. 預期 artifacts

建議結果根目錄：

```text
results/gpt2_gelu_vs_llama_silu_swiglu/
├── protocol.json
├── provenance.json
├── manifests/
│   └── ptb_test_1000_manifest.json
├── controlled_activation/
│   ├── summary.json
│   ├── comparison.csv
│   └── error_by_x.csv
├── full_model/
│   ├── gpt2/
│   │   ├── wikitext2/
│   │   ├── lambada1000/
│   │   └── ptb1000/
│   └── llama2_7b/
│       ├── wikitext2/
│       ├── lambada1000/
│       └── ptb1000/
├── layerwise/
│   ├── gpt2_layerwise.csv
│   └── llama_layerwise.csv
├── factorial_mlp/
│   ├── seeds.json
│   ├── seed_results.jsonl
│   └── summary.json
├── up_branch/
│   ├── layerwise.csv
│   └── controlled_sweep.csv
├── proof_cost/
│   ├── repetitions.jsonl
│   └── summary.json
├── budget_frontier.csv
├── charts/
├── summary.json
└── REPORT.zh-TW.md
```

必要 charts：

1. GELU／SiLU controlled error-by-x。
2. 兩個模型各 arms 的 relative ΔPPL 與 CI。
3. GPT-2／LLaMA layerwise relative L2 heatmap。
4. 四組 MLP factorial interaction plot。
5. up scale 對 product/local ratio。
6. corpus per-sample ΔNLL distribution。
7. quality-versus-proof-cost Pareto plot。

## 11. 實作順序

1. **Freeze protocol**
   將本文件轉成 machine-readable protocol、固定 metric schema 與
   manifests。
2. **Unify metrics**
   把 GPT-2 evaluator 升級到 FP64 KL、relative L2、cosine、bootstrap
   與一致 aggregate。
3. **Add GPT-2 layer boundary**
   補 post-MLP projection output trace 與測試。
4. **Build controlled activation comparison**
   先確認 GELU／SiLU 函數比較沒有 domain／scale confounder。
5. **Build factorial MLP／up sweep**
   先以少量 seeds 作工程 smoke，再執行固定 30 seeds。
6. **Create PTB-1000 manifest**
   固定 revision、indices 與 hashes。
7. **Run GPT-2 matrix**
   exact-erf baseline、native sensitivity、三 budgets、三 corpora。
8. **Complete LLaMA matrix**
   重用 artifacts 只限 schema 與 identity 完全相容；缺少 up／new metrics
   時執行必要的新 run。
9. **Run matched proof benchmark**
   同 shape 交錯執行 GELU／SiLU repetitions。
10. **Aggregate and interpret**
    signed bias、factorial contrasts、layerwise propagation、Pareto frontier。
11. **Generate final report**
    由 machine-readable artifacts 生成繁體中文報告與 charts。

## 12. 不同結果應如何解讀

### 四組實驗重現 attenuation

若 GEGLU 與 SwiGLU 在兩種 matching design、多數 seeds 與多個 up scales
都呈現較低 propagation gain，可支持「gating 在這些受控條件下產生
穩定 attenuation」。

### 只有真實 LLaMA 呈現 attenuation

若受控 GEGLU／SwiGLU 不穩定或經常放大 error，則 `0.45–0.47×` 應解讀
為 LLaMA-2 特定 up distribution 與 weights 的現象，不是一般 gating
性質。

### GPT-2 與 LLaMA budgets 都快速飽和

可支持 Hermite model-level stability 對極高 activation precision 呈現
diminishing returns，但仍依用途分開推薦 budget。

### GPT-2 不呈現相同 budget frontier

表示 sweet spot 受到 activation domain、模型架構或 distribution
限制，不得宣稱 8,192 可普遍遷移。

### PTB 的 signed direction 不同

若第三個 corpus 產生新的方向或幅度，可加強 corpus-conditioned bias
假設；若 PTB 與 LAMBADA 同方向，則 WikiText-2 可能是特殊 domain。

### Matched proof cost 幾乎相同

支持 circuit cost 主要由 shape、budget、layout 與 public instances
決定；activation identity 主要改變 LUT／witness values。

### Matched proof cost 穩定不同

不得立即歸因於函數複雜度；先檢查 witness magnitude、serialization、
table loading、constraint occupancy、OS noise 與 measurement protocol。

## 13. 最終報告固定結構

`REPORT.zh-TW.md` 必須依序包含：

1. 一頁結論摘要。
2. Existing evidence 與本次新增證據的分界。
3. 公平性控制與仍無法控制的 confounders。
4. Controlled GELU／SiLU function results。
5. GPT-2 baseline sensitivity。
6. 三 corpora × 三 budgets model-level results。
7. GPT-2／LLaMA aligned layerwise propagation。
8. 四組 MLP 與 up-branch mechanism results。
9. Corpus-conditioned signed bias。
10. Matched proof cost。
11. Budget Pareto frontier。
12. 通過／失敗 arms 與不利結果。
13. 結論限制與下一步研究。
14. 完整 provenance、hashes 與重建指令。

## 14. 可在論文中使用與不可使用的敘述

### 若結果支持，可使用

- Hermite-LUT 在本研究的 GPT-2／GELU 與 LLaMA-2／SiLU／SwiGLU
  checkpoints 中維持 YCRepo model-stability criteria。
- 在共享數值設定下，GELU 與 SiLU 呈現不同的 approximation error
  profile。
- LLaMA-2 的 SwiGLU product/local ratio 可由 error-weighted up-branch
  distribution 解釋。
- 在本研究的受控 MLP blocks 中，gating 對 propagation gain 的方向
  在指定條件下可重現或不可重現。
- Hermite model-level effect 的 signed direction 依 corpus 改變。

### 不可使用

- SiLU 一定比 GELU 好。
- SwiGLU 天生比一般 MLP 更能抑制任何誤差。
- LLaMA raw logits RMSE 較小，所以 LLaMA 架構更穩定。
- 負 ΔPPL 證明 Hermite 改善 pretrained model。
- 8,192 永遠是最佳 budget。
- 本研究已證明完整 SwiGLU 或 LLaMA inference。
- GPT-2 ZKTorch-style 結果可代表 SiLU 的方法比較。

## 15. 完成定義

本研究在以下條件全部成立時視為完成：

1. 所有預定 arms 都成功或留下可稽核的失敗 artifact。
2. 三 corpora manifests、三 budgets 與兩個 checkpoints provenance 完整。
3. GPT-2 與 LLaMA-2 使用一致 metric definitions。
4. GPT-2 每層 MLP output trace 已補齊。
5. Controlled activation、factorial MLP、up sensitivity 與 proof benchmark
   都產生 machine-readable results。
6. 所有 aggregate 可由 per-sample／per-seed／per-run records 重建。
7. 最終繁體中文報告明確區分 observation、controlled evidence、
   hypothesis 與 limitation。
8. 結果是否有利不影響 completion 判定。
