# Corpus-conditioned token/layer causal attribution study

## 一頁結論

本研究固定 Hermite-LUT budget 512、checkpoint、tokenizer、corpus input 與 FP32 numerical path，只把指定 transformer layers 的 exact activation evaluator 切換成 circuit-faithful Hermite evaluator。每個 next-token NLL 以 input→output 與 output→input 兩條 telescoping intervention paths 分解；主要結果是兩路平均的 **Bidirectional Ordered Layer Attribution**，不是 exact Shapley。

6 個 mechanistic cohort 的 signed direction 全部重現既有完整語料 Population Direction Anchor。在這個 outcome-stratified cohort 中，結果支持的機制不是「某 corpus 的 activation error 比較大」，而是：**activation-dependent signed approximation error 經過 architecture-conditioned MLP path 後，與 corpus-specific token loss sensitivity 交互作用；正負 token effects 大量抵銷，少數 layer/token signed mass 決定最後方向。**

在被選出的 LLaMA-2 examples 中，符號差異主要集中在 early layers：LAMBADA 的 early contribution 為負；WikiText-2 與 PTB 為正。被選出的 GPT-2 examples 雖然 layer pattern 不相同，但 middle/late 或跨區域的負向 mass 最終都大於正向 mass。

負 ΔPPL 只表示 directional bias，**不是 pretrained model 改善**。

## Population Direction Anchors 與 causal cohort

| Model／Corpus | Anchor N | Anchor device | Full-corpus relative ΔPPL | Cohort mean ΔNLL | Cohort direction | Direction match |
|---|---:|---|---:|---:|:---:|:---:|
| gpt2|lambada1000 | 1000 | cpu | -0.240693% | -1.920082e-03 | negative | yes |
| gpt2|ptb1000 | 1000 | cpu | -0.139443% | -1.541197e-03 | negative | yes |
| gpt2|wikitext2 | 2179 | cpu | -0.108636% | -2.651356e-04 | negative | yes |
| llama2|lambada1000 | 1000 | mps | -0.040973% | -6.332505e-04 | negative | yes |
| llama2|ptb1000 | 1000 | cpu | +0.063083% | +6.278434e-03 | positive | yes |
| llama2|wikitext2 | 2185 | mps | +0.009903% | +3.992376e-04 | positive | yes |

每個 model × corpus cell 固定選取 2 個 direction drivers、2 個 counter-drivers 與 2 個 near-zero controls。這是 purposive Causal Attribution Cohort，只用於 mechanism diagnosis，不替代 full-corpus estimator。

### Population-level identification boundary

Full-corpus 符號由各 cell 的完整 evaluation Population Direction Anchor 確立；layer attribution 則只在依 outcome strata 挑選的 6 個 examples 上執行。因此下列 layer/token 結果是可重現各方向的局部因果機制例證，**不能估計 full-corpus layer shares，也不能單獨證明 early layers 決定 population aggregate**。要識別後者仍需 outcome-independent representative sampling 或 full-corpus interventions。

### Cohort coverage 與 population signed mass

| Model／Corpus | Direction candidates／mass | Counter candidates／mass | Strict near-zero／mass | Control selection pool／mass／basis |
|---|---:|---:|---:|---:|
| gpt2|lambada1000 | 851／-1.646139e+02 | 149／+1.283057e+01 | 0／+0.000000e+00 | 996／-1.510583e+02／absolute delta-NLL ranking fallback |
| gpt2|ptb1000 | 636／-5.509411e+01 | 364／+2.013920e+01 | 0／+0.000000e+00 | 996／-3.464551e+01／absolute delta-NLL ranking fallback |
| gpt2|wikitext2 | 1503／-1.739908e+02 | 676／+5.039239e+01 | 0／+0.000000e+00 | 2175／-1.235122e+02／absolute delta-NLL ranking fallback |
| llama2|lambada1000 | 661／-3.886590e+01 | 339／+1.304823e+01 | 0／+0.000000e+00 | 996／-2.557882e+01／absolute delta-NLL ranking fallback |
| llama2|ptb1000 | 603／+3.065080e+01 | 397／-1.360037e+01 | 0／+0.000000e+00 | 996／+1.589515e+01／absolute delta-NLL ranking fallback |
| llama2|wikitext2 | 1177／+4.973828e+01 | 1007／-3.818283e+01 | 1／+0.000000e+00 | 2181／+1.140464e+01／absolute delta-NLL ranking fallback |

## Layer-region causal decomposition

| Model／Corpus | Early | Middle | Late | Cancellation | 正 ΔNLL tokens | 負 ΔNLL tokens |
|---|---:|---:|---:|---:|---:|---:|
| gpt2|lambada1000 | -8.772499e-04 | -1.271972e-03 | +2.291396e-04 | 86.5% | 47.1% | 52.9% |
| gpt2|ptb1000 | -6.616746e-04 | -5.306139e-04 | -3.489089e-04 | 90.5% | 43.8% | 56.2% |
| gpt2|wikitext2 | +1.943601e-03 | -1.057236e-03 | -1.151500e-03 | 98.3% | 41.8% | 58.2% |
| llama2|lambada1000 | -7.468473e-04 | +1.956948e-04 | -8.209804e-05 | 90.7% | 48.7% | 51.3% |
| llama2|ptb1000 | +5.406094e-03 | -7.905692e-06 | +8.802452e-04 | 70.3% | 51.1% | 48.9% |
| llama2|wikitext2 | +6.425778e-04 | -3.121105e-04 | +6.877028e-05 | 93.3% | 53.2% | 46.8% |

Cancellation 定義為 `1 − |net signed mass| / absolute signed mass`。高 cancellation 表示 aggregate sign 是兩側大幅抵銷後的餘額，不代表大多數 tokens 都往同一方向。

## 直接回答研究問題

### 為什麼 LLaMA-2／SiLU／SwiGLU 的 LAMBADA 為負？

在 purposive cohort 中，LAMBADA 的 early／middle／late contributions 分別為 `-7.468473e-04`、`+1.956948e-04`、`-8.209804e-05`。early negative mass 壓過 middle 的正向抵銷；其中 layer 1 的 mean contribution 是 `-5.324057e-04`。因此 cohort 的負方向是早期 SiLU/SwiGLU perturbations 對這批 token losses 的淨結果，不是 local activation RMSE 本身的符號；這不識別 full-corpus 的 layer share。

### 為什麼 LLaMA-2 的 WikiText-2 與 PTB 為正？

在 purposive cohort 中，WikiText-2 的 early contribution 為 `+6.425778e-04`，大於 middle 的負向抵銷；layers 2 與 0 是主要正向 layers。PTB 更集中：early contribution 為 `+5.406094e-03`，layer 0 單層 mean contribution 為 `+6.069277e-03`，幾乎決定 cohort 的正向 signed mass。這是 token-specific loss sensitivity 經 early SwiGLU path 放大的局部例證，不是 population-wide layer estimator。

### 為什麼 GPT-2／GELU 三個 corpora 都為負？

GPT-2 的 selected examples 不是三個 corpus 都由同一層造成。LAMBADA 的 early 與 middle 都為負、late 略正；PTB 三個 regions 都為負；WikiText-2 的 early 為正，但 middle 與 late 的負向總和反超。共同點是 exact-erf GELU→Hermite perturbation 經各自 token-loss responses 後，負向 layer mass 最終都略占上風。這說明『GPT-2 都負』是三個 cancellation outcomes 的共同終點，不是一個 corpus-independent constant bias；full-corpus 貢獻比例仍未由這個 cohort 識別。

### GPT-2 與 LLaMA-2 為何會不同？

GPT-2 的 GELU error 經一般 MLP projection 傳播；LLaMA-2 的 SiLU error 先與 corpus-conditioned up branch 逐元素相乘，再經 down projection。相同量級的 local error 因而會取得不同符號與 gain。先前 activation-error／ΔNLL Spearman 接近零，只否定單一 magnitude explanation；本次 layer intervention 則在 selected examples 中把差異定位到 early SwiGLU layers 與特定 next-token losses。

## Top layer effects 與 order interaction

| Model／Corpus | Layer | Mean contribution | Mean forward/reverse disagreement |
|---|---:|---:|---:|
| gpt2|lambada1000 | 4 | -9.094701e-04 | 2.263684e-03 |
| gpt2|lambada1000 | 0 | -5.383992e-04 | 2.615979e-03 |
| gpt2|lambada1000 | 2 | -3.924316e-04 | 2.372441e-03 |
| gpt2|ptb1000 | 11 | +7.971959e-04 | 7.475579e-04 |
| gpt2|ptb1000 | 0 | -7.804221e-04 | 3.414754e-03 |
| gpt2|ptb1000 | 9 | -6.384604e-04 | 1.165435e-03 |
| gpt2|wikitext2 | 3 | +1.321549e-03 | 2.596210e-03 |
| gpt2|wikitext2 | 4 | -7.539169e-04 | 2.676572e-03 |
| gpt2|wikitext2 | 9 | -6.862731e-04 | 1.268911e-03 |
| llama2|lambada1000 | 1 | -5.324057e-04 | 1.910981e-03 |
| llama2|lambada1000 | 0 | +3.751865e-04 | 1.925214e-03 |
| llama2|lambada1000 | 4 | -1.871379e-04 | 1.310380e-03 |
| llama2|ptb1000 | 0 | +6.069277e-03 | 3.153644e-03 |
| llama2|ptb1000 | 1 | -5.482062e-04 | 2.571205e-03 |
| llama2|ptb1000 | 31 | +3.576778e-04 | 4.016730e-04 |
| llama2|wikitext2 | 2 | +3.977357e-04 | 1.820902e-03 |
| llama2|wikitext2 | 0 | +3.795936e-04 | 2.424793e-03 |
| llama2|wikitext2 | 4 | -2.419214e-04 | 1.578619e-03 |

多個 layers 的 forward/reverse disagreement 大於其平均 contribution，表示 layer interactions 很強。endpoint causal effect 與 telescoping completeness 是精確的；分配到單一 layer 的數值則依 intervention order 而變，因此只報兩路平均並保留 disagreement，不作 order-free layer claim。

## 最大 token effects（cohort 內）

| Model／Corpus | Token | ΔNLL | Top layer |
|---|---|---:|---:|
| gpt2|lambada1000 | `iley` | -1.807885e-01 | 2 |
| gpt2|lambada1000 | `Ġmeasure` | +7.482910e-02 | 5 |
| gpt2|lambada1000 | `Ġ&#96;&#96;` | -7.429814e-02 | 3 |
| gpt2|ptb1000 | `Ġ<` | -1.165540e-01 | 5 |
| gpt2|ptb1000 | `>` | -1.071436e-01 | 0 |
| gpt2|ptb1000 | `umbled` | +8.886337e-02 | 4 |
| gpt2|wikitext2 | `Ġdefeated` | +1.621580e-01 | 3 |
| gpt2|wikitext2 | `Ġbased` | +1.515703e-01 | 2 |
| gpt2|wikitext2 | `@` | +1.439524e-01 | 3 |
| llama2|lambada1000 | `▁?` | -1.613331e-01 | 0 |
| llama2|lambada1000 | `▁all` | +7.307911e-02 | 0 |
| llama2|lambada1000 | `▁sister` | -6.354904e-02 | 1 |
| llama2|ptb1000 | `▁to` | +8.948607e-01 | 0 |
| llama2|ptb1000 | `▁` | +7.809746e-01 | 0 |
| llama2|ptb1000 | `▁writer` | -3.216105e-01 | 0 |
| llama2|wikitext2 | `▁Ver` | +1.208200e-01 | 2 |
| llama2|wikitext2 | `▁ag` | -6.922650e-02 | 0 |
| llama2|wikitext2 | `▁inf` | +4.835463e-02 | 0 |

這些 token 是 purposive driver/counter-driver cohort 中的例子，不可解讀為 vocabulary-wide lexical effects。

## Validity checks

| Model／Corpus | Max attribution residual | Max source ΔNLL mismatch |
|---|---:|---:|
| gpt2|lambada1000 | 0.000e+00 | 3.657e-07 |
| gpt2|ptb1000 | 0.000e+00 | 6.016e-07 |
| gpt2|wikitext2 | 0.000e+00 | 7.629e-07 |
| llama2|lambada1000 | 0.000e+00 | 4.498e-07 |
| llama2|ptb1000 | 0.000e+00 | 1.734e-06 |
| llama2|wikitext2 | 0.000e+00 | 6.081e-07 |

- attribution residual 驗證每個 token 的 layers 加總精確回到 all-layer endpoint。
- source mismatch 驗證 causal runner 的 all-layer endpoint 重現 cohort selection 所依據的 formal signed record。
- Population anchors 的既有 device 是混合的：GPT-2 全為 CPU；LLaMA WikiText-2／LAMBADA 為 MPS、PTB 為 CPU。本研究逐 cell 匹配 source device。LLaMA 的 WikiText-2 與 LAMBADA 同為 MPS 卻方向相反，因此 device 不是該 corpus sign flip 的充分解釋。

## 限制

- cohort 每格只有 drivers、counter-drivers、near-zero controls；它支持 mechanism diagnosis，不估計 full-corpus layer shares。
- Bidirectional Ordered attribution 只平均兩個 layer orders，不是 exact Shapley。
- corpus、model、tokenizer、activation 與 architecture 並未做完全 factorial randomization；跨模型結論仍是 architecture-conditioned。
- 本研究沒有 source-token、attention-head、neuron 或 vocabulary-wide interventions。
- negative ΔPPL 不代表 approximation 改善 pretrained model。

## 重建

```bash
.venv/bin/python -m python_pipeline.formal.run_causal_attribution_study --workers 8
.venv/bin/python -m python_pipeline.formal.run_causal_attribution_study --analyze-only --workers 8
.venv/bin/python -m python_pipeline.formal.write_causal_attribution_report
```

- records：36
- recorded execution seconds：400.786
- protocol SHA-256：`2fcd935b92c34154b1cb4dda9c3e76c8e0e3df30e78ed039369f66322f438177`
- run identity SHA-256：`96283c5741ddb7844c0aafc3a5a4cb7011f30edce360a3d23535865c68f69627`
