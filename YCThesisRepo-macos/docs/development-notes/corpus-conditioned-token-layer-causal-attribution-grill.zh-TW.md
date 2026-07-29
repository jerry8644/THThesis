# Corpus-conditioned token/layer causal attribution 壓力測試

## 要解釋的既有觀察

在同一個 Hermite-LUT budget 512 下，完整 formal evidence 顯示：

| Corpus | GPT-2／exact-erf GELU | LLaMA-2／SiLU／SwiGLU |
|---|---:|---:|
| WikiText-2 | −0.108636% | +0.009903% |
| LAMBADA-1000 | −0.240693% | −0.040973% |
| PTB-1000 | −0.139443% | +0.063083% |

這六格是 Population Direction Anchors。它們回答「方向是什麼」，尚未回答
「哪個 token、哪一層造成這個方向」。

## 文件與程式交叉檢查

### 現有 signed-bias analysis 是否已經是因果研究？

不是。現有分析計算 per-sample ΔNLL、bootstrap、corpus interactions，以及
ΔNLL 對 signed／absolute activation error、sequence length、baseline
difficulty 的 Spearman correlation。budget 512 的 activation-error
correlation 約落在 −0.088 到 +0.080，顯示單一 error magnitude 不能解釋
方向；但相關性弱也不能證明 activation error 沒有因果作用。

### 現有 layerwise drift 能否指出「哪一層造成 ΔPPL」？

不能。`gelu_local`、`silu_local`、`swiglu_product`、`mlp_output` 與 logits
drift 是 boundary distance。它們沒有把某一層切回 exact activation，因此
不能解讀成該層對 token loss 的因果效果。

### 為什麼不能只做每層單獨 Hermite ablation？

單層效果是在「其他層皆 exact」的上下文測得。多層誤差會互相改變後續 layer
input，32 個單層效果通常不會加總成 all-layer ΔNLL；這會留下「attribution
總和和要解釋的現象不相等」的缺口。

### 為什麼不是 exact Shapley value？

12 層 GPT-2 與 32 層 LLaMA-2 的所有 layer subsets 分別有 4,096 與約
43 億種，乘上三個 corpora、samples 與 token losses 後不可行。研究採兩條
預先固定的 telescoping paths，並明示它是 bidirectional ordered
attribution，不冒充 exact Shapley。

## 已採納的研究決策

1. **研究範圍固定為 budget 512。** 這是符號差異最大、也是六格皆通過
   non-degradation gate 的最小 budget。
2. **outcome 固定為 teacher-forced next-token NLL。** relative ΔPPL 是
   token-weighted ΔNLL 的單調轉換；先解釋 token NLL 才不會把非線性 aggregate
   當成局部機制。
3. **intervention 只切換 activation evaluator。** GPT-2 保持 exact-erf
   GELU 架構，LLaMA-2 保持 native SiLU／SwiGLU；checkpoint、tokenizer、
   text、token order、precision 與 64-token cap 不變。
4. **每個 sample 跑兩條 layer 路徑。** forward path 依 0→L−1 加入
   Hermite；reverse path 依 L−1→0 加入 Hermite。每一步保存 per-token NLL。
5. **主要 attribution 是兩條 path increment 的平均。** 每個 token 的 layer
   attribution 必須在數值容差內加總回 all-layer ΔNLL；兩條路徑的差異另報為
   interaction/order sensitivity。
6. **Population Direction Anchor 與 Causal Attribution Cohort 分開。**
   完整 corpus 結果沿用已接受的 formal evidence；昂貴的 intervention matrix
   在 deterministic cohort 執行，不把 cohort 假裝成 full-corpus estimator。
7. **cohort 同時保留方向 driver、counter-driver 與近零樣本。** 由既有
   per-sample signed records 按 token-weighted contribution 選取固定 strata，
   用於回答機制與 cancellation，而不是重新估計 population ΔPPL。
8. **token 報告至少包含 position、token id、可顯示 token、baseline NLL、
   all-layer ΔNLL、主要 layer contributions。** 跨模型 tokenization 不直接
   對齊；只在各模型內解釋，再比較 layer-region 與符號結構。
9. **因果主張限制在 intervention。** corpus 本身沒有被隨機化；因此可說
   「在固定 corpus inputs 上，哪些 layer interventions 造成 loss 改變」，
   不可說「某個語料特徵普遍造成所有模型的 ΔPPL」。
10. **negative ΔPPL 仍只表示方向。** 即使找到負向 causal contributions，
    也不宣稱 Hermite 改善 pretrained model。

## 預先接受的 public test seams

1. **Attribution record analyzer：**輸入兩條 ordered path 的 per-token losses，
   輸出 forward、reverse、平均 attribution 與 completeness residual。
2. **Cohort selector：**輸入完整 per-sample signed records，輸出 deterministic
   driver／counter-driver／near-zero sample identities。
3. **Study summarizer：**輸入 provenance-bound causal records，輸出
   model × corpus 的 layer/token signed contributions、cancellation、
   interaction diagnostics 與 Population Direction Anchor 對照。
4. **CLI resume contract：**已完成 sample 的 identity 不變即可續跑；model、
   manifest、LUT、protocol 或 implementation identity 改變時 fail closed。

依使用者「不用經過同意、都同意建議」的指示，上述推薦 seams 與研究決策視為
已核准，後續直接轉成 spec 與 tickets。
