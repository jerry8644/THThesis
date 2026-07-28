# GPT-2/GELU 與 LLaMA-2/SiLU/SwiGLU Hermite 公平對照報告

## 1. 一頁結論摘要

- 最小通過六個 model/corpus cells non-degradation gate 的 budget 是
  `512`；最高 numerical fidelity 是 `32768`。
- 受控函數比較中三個 budget 的 GELU total RMSE 都低於 SiLU，但這不等於
  GPT-2 架構優於 LLaMA/SwiGLU。
- 三語料真實 up trace 的 pooled product/local RMS ratio 是
  `0.445304`；4× up 會變成
  `1.78122`，所以不是
  SwiGLU 固定折扣。
- proof 成本主要隨 budget 增長；同 budget 的 GELU/SiLU 差距較小。

## 2. Existing evidence 與本次新增證據的分界

既有證據包括 YCRepo 的 GPT-2/exact-erf GELU 評估，以及本專案先前保存的
LLaMA-2/SiLU/SwiGLU 三-budget production records。本次新增：共享 metric
重算、GPT-2 三-budget與 native tanh sensitivity layerwise trace、PTB-1000、
四組 factorial、三語料真實 up-branch conditional distributions、
corpus signed-bias、matched proof benchmark 與 joined budget frontier。
完整模型 forward 與 standalone activation proof 仍是兩個不同邊界。

## 3. 公平性控制與仍無法控制的 confounders

- 兩模型使用相同 source-text manifests、FP32、64-token cap 與三個 budget，
  並各自只和自己的 native/reference baseline 比。
- controlled function 與 proof benchmark 固定 domain、input、scale 與 layout。
- checkpoint、tokenizer、層數、參數量、native MLP architecture 與 operating
  distribution 仍不同；因此跨模型不能用 raw RMSE 作因果排名。

## 4. Controlled GELU／SiLU function results

| Budget | GELU total RMSE | SiLU total RMSE | GELU/SiLU |
| --- | --- | --- | --- |
| 512 | 0.000232832 | 0.000286497 | 0.8127 |
| 8192 | 6.959e-07 | 1.13249e-06 | 0.6145 |
| 32768 | 3.99378e-08 | 1.01989e-07 | 0.3916 |

## 5. GPT-2 baseline sensitivity

| Corpus | 相對 PPL | Top-1 | FP64 KL | local rel-L2 | MLP rel-L2 | logits rel-L2 |
| --- | --- | --- | --- | --- | --- | --- |
| wikitext2 | -0.00651723% | 0.999541 | 2.73302e-06 | 0.000787292 | 0.000754136 | 0.00067874 |
| lambada1000 | 0.00389427% | 0.999000 | 3.13393e-06 | 0.000787255 | 0.00080189 | 0.000419544 |
| ptb1000 | 0.0171706% | 0.999000 | 3.43595e-06 | 0.00073902 | 0.00054819 | 0.00112611 |

此表以 exact-erf GELU 為 reference、native tanh-GELU 為 candidate；local、
MLP 與 logits 欄皆使用和 Hermite arms 相同的 relative-L2 schema，完整
per-layer 結果在 `model_evaluation/summary.json`。

## 6. 三 corpora × 三 budgets model-level results

| 模型 | Corpus | Budget | 樣本 (eval/source) | 相對 PPL | 相對 PPL 95% CI | Top-1 | FP64 KL | LAMBADA exact | MLP/local gain | logits/local gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gpt2 | lambada1000 | 512 | 1000/1000 | -0.240693% | [-0.255989%, -0.224924%] | 0.994000 | 0.000128978 | 0.184000 | 1.30678 | 0.82459 |
| gpt2 | lambada1000 | 8192 | 1000/1000 | -0.000854547% | [-0.000915366%, -0.000792198%] | 1.000000 | 2.35103e-09 | 0.184000 | 1.2937 | 0.900988 |
| gpt2 | lambada1000 | 32768 | 1000/1000 | -4.89609e-05% | [-6.17078e-05%, -3.50997e-05%] | 1.000000 | 1.30736e-10 | 0.184000 | 1.64233 | 1.02209 |
| gpt2 | ptb1000 | 512 | 1000/1000 | -0.139443% | [-0.161836%, -0.116939%] | 0.990000 | 0.000111093 | — | 1.02292 | 2.97748 |
| gpt2 | ptb1000 | 8192 | 1000/1000 | -0.000215682% | [-0.000309465%, -0.000121545%] | 1.000000 | 2.03687e-09 | — | 1.04162 | 3.12191 |
| gpt2 | ptb1000 | 32768 | 1000/1000 | -8.16239e-06% | [-2.79548e-05%, 1.22827e-05%] | 1.000000 | 1.20585e-10 | — | 1.24545 | 2.72576 |
| gpt2 | wikitext2 | 512 | 2179/2185 | -0.108636% | [-0.117856%, -0.0987125%] | 0.994034 | 8.99699e-05 | — | 1.15623 | 1.30374 |
| gpt2 | wikitext2 | 8192 | 2179/2185 | -0.000411224% | [-0.000449373%, -0.000370768%] | 1.000000 | 1.75152e-09 | — | 1.17088 | 1.44234 |
| gpt2 | wikitext2 | 32768 | 2179/2185 | -3.20079e-05% | [-4.11724e-05%, -2.32051e-05%] | 1.000000 | 1.14413e-10 | — | 1.52283 | 1.59279 |
| llama2 | lambada1000 | 512 | 1000/1000 | -0.0409727% | [-0.0474337%, -0.0344669%] | 0.995000 | 1.83305e-05 | 0.460000 | 2.22515 | 2.67548 |
| llama2 | lambada1000 | 8192 | 1000/1000 | -0.000201116% | [-0.000235691%, -0.000166444%] | 1.000000 | 5.24895e-10 | 0.460000 | 2.28271 | 2.53731 |
| llama2 | lambada1000 | 32768 | 1000/1000 | -2.25979e-05% | [-3.0179e-05%, -1.53075e-05%] | 1.000000 | 3.59858e-11 | 0.460000 | 4.59273 | 5.41195 |
| llama2 | ptb1000 | 512 | 1000/1000 | 0.0630832% | [0.0452076%, 0.0814937%] | 0.997000 | 0.000101837 | — | 1.65957 | 3.36564 |
| llama2 | ptb1000 | 8192 | 1000/1000 | 0.000313464% | [0.000233108%, 0.000398531%] | 1.000000 | 2.22803e-09 | — | 1.61799 | 2.96447 |
| llama2 | ptb1000 | 32768 | 1000/1000 | 2.54953e-05% | [1.35181e-05%, 3.77868e-05%] | 1.000000 | 4.20226e-11 | — | 2.74313 | 5.22956 |
| llama2 | wikitext2 | 512 | 2185/2185 | 0.00990284% | [0.00541128%, 0.0144037%] | 0.997254 | 1.68371e-05 | — | 1.63158 | 1.97556 |
| llama2 | wikitext2 | 8192 | 2185/2185 | -9.92828e-06% | [-3.32877e-05%, 1.452e-05%] | 1.000000 | 5.13774e-10 | — | 1.88122 | 2.16767 |
| llama2 | wikitext2 | 32768 | 2185/2185 | -7.98815e-06% | [-1.36665e-05%, -2.58462e-06%] | 1.000000 | 3.66741e-11 | — | 3.87052 | 5.03224 |

Model-Quality Non-Degradation Gate 使用單邊判定
`relative ΔPPL ≤ +0.1%` 且 `Top-1 ≥ 0.99`：

| Budget | GPT-2 | LLaMA-2 | 全部 cells |
| --- | --- | --- | --- |
| 512 | 3/3 | 3/3 | 6/6 |
| 8192 | 3/3 | 3/3 | 6/6 |
| 32768 | 3/3 | 3/3 | 6/6 |

負 ΔPPL 代表 PPL 下降，因此可以通過 non-degradation gate；但本研究不把
負值直接宣稱為模型品質改善。最小全數通過 budget 為 `512`。

## 7. GPT-2／LLaMA aligned layerwise propagation

兩模型依 normalized depth 對齊；完整 `relative_l2`、cosine、reference RMS、
count 與 propagation gain 在 `bundle/data/aligned_layerwise.csv`，圖在
`bundle/charts/layerwise_relative_l2_heatmap.svg`。

## 8. 四組 MLP 與 up-branch mechanism results

factorial interaction 的完整 paired-seed effect/CI 在
`bundle/data/factorial_effects.csv`。真實 up trace 覆蓋
lambada1000 8 筆、ptb1000 8 筆、wikitext2 8 筆，每個 corpus、budget、layer 都保存 up RMS、absolute
percentiles、sign、product/local ratio、`|error|`/`|up|` bins 與 top-10%
large-error-position distribution。

## 9. Corpus-conditioned signed bias

| 模型 / Corpus / Budget | mean ΔNLL | median ΔNLL | positive fraction | near-zero fraction | token-weighted bootstrap relative ΔPPL | 95% CI | signed act. N |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gpt2|lambada1000|32768 | -4.90016e-07 | -4.84406e-07 | 0.3660 | 0.4020 | -4.89807e-07 | [-6.2048e-07, -3.53425e-07] | 1000 |
| gpt2|lambada1000|512 | -0.00241042 | -0.00233072 | 0.1490 | 0.0000 | -0.00240554 | [-0.00255883, -0.00225623] | 1000 |
| gpt2|lambada1000|8192 | -8.54732e-06 | -8.71931e-06 | 0.1870 | 0.0670 | -8.54709e-06 | [-9.1503e-06, -7.96086e-06] | 1000 |
| gpt2|ptb1000|32768 | -3.02218e-08 | 0 | 0.4580 | 0.2380 | -8.37349e-08 | [-2.78204e-07, 1.04441e-07] | 1000 |
| gpt2|ptb1000|512 | -0.00142772 | -0.00119898 | 0.3640 | 0.0000 | -0.00138985 | [-0.00160573, -0.00117994] | 1000 |
| gpt2|ptb1000|8192 | -2.28514e-06 | -2.31816e-06 | 0.4280 | 0.0510 | -2.13989e-06 | [-3.05985e-06, -1.27759e-06] | 1000 |
| gpt2|wikitext2|32768 | -5.66243e-07 | -4.84406e-07 | 0.4016 | 0.3782 | -3.19648e-07 | [-4.05838e-07, -2.28533e-07] | 2179 |
| gpt2|wikitext2|512 | -0.00119713 | -0.00112721 | 0.3102 | 0.0000 | -0.00108636 | [-0.00117825, -0.000996626] | 2179 |
| gpt2|wikitext2|8192 | -4.65137e-06 | -4.35965e-06 | 0.3291 | 0.0776 | -4.11023e-06 | [-4.49695e-06, -3.71711e-06] | 2179 |
| llama2|lambada1000|32768 | -2.25979e-07 | -2.42203e-07 | 0.3930 | 0.6560 | -2.26218e-07 | [-2.98652e-07, -1.55246e-07] | 1000 |
| llama2|lambada1000|512 | -0.000409816 | -0.000374809 | 0.3390 | 0.0000 | -0.000410306 | [-0.000473305, -0.000344628] | 1000 |
| llama2|lambada1000|8192 | -2.0112e-06 | -1.69542e-06 | 0.3380 | 0.2040 | -2.01125e-06 | [-2.35037e-06, -1.67838e-06] | 1000 |
| llama2|ptb1000|32768 | 3.04869e-07 | 0 | 0.4930 | 0.4380 | 2.55569e-07 | [1.33047e-07, 3.78337e-07] | 1000 |
| llama2|ptb1000|512 | 0.000820502 | 0.000394271 | 0.6030 | 0.0000 | 0.000632164 | [0.000457499, 0.000835745] | 1000 |
| llama2|ptb1000|8192 | 3.89811e-06 | 2.21188e-06 | 0.6030 | 0.1000 | 3.13928e-06 | [2.32774e-06, 4.03866e-06] | 1000 |
| llama2|wikitext2|32768 | -6.31632e-08 | 0 | 0.4279 | 0.6183 | -7.99523e-08 | [-1.33312e-07, -2.96733e-08] | 2185 |
| llama2|wikitext2|512 | 0.000137418 | 7.60517e-05 | 0.5387 | 0.0005 | 9.81607e-05 | [5.64565e-05, 0.000141541] | 2185 |
| llama2|wikitext2|8192 | -1.21017e-07 | -2.42203e-07 | 0.4805 | 0.1684 | -1.0357e-07 | [-3.39346e-07, 1.40621e-07] | 2185 |

表中的 ΔPPL 是 `exp(candidate NLL - baseline NLL) - 1` 的 paired、
token-weighted relative change。sequence length、baseline NLL、signed 與
absolute activation error 的關係使用 Spearman rank correlation。
near-zero 定義、三個 budget 的方向一致性、預先宣告的三語料 interaction
與 exploratory layerwise signed/absolute drift 都保存在
`signed_bias/summary.json`；逐層與 corpus-interaction CSV 分別是
`bundle/data/signed_layerwise.csv` 和
`bundle/data/signed_corpus_interactions.csv`。探索性逐層結果保存全部 effect
sizes、不做顯著性篩選，因此沒有從大量比較中挑選有利結果。

## 10. Matched proof cost

| Activation | Budget | warm prove median (s) | IQR (s) | warm verify median (s) |
| --- | --- | --- | --- | --- |
| gelu_erf | 512 | 0.585 | 0.028 | 0.009 |
| silu | 512 | 0.577 | 0.041 | 0.007 |
| gelu_erf | 8192 | 2.432 | 0.022 | 0.007 |
| silu | 8192 | 2.477 | 0.012 | 0.007 |
| gelu_erf | 32768 | 7.443 | 0.032 | 0.007 |
| silu | 32768 | 7.481 | 0.016 | 0.007 |

每組一筆 cold、五筆 warm；`proof_cost/summary.json` 保存所有 values、
median、Q1、Q3、IQR、RSS 與 exact proof artifact hashes。

## 11. Budget Pareto frontier

Pareto non-dominated budgets：`512、8192、32768`。joined dimensions 包含
absolute relative ΔPPL、Top-1/Top-10/KL、local/MLP/logits relative-L2、
controlled RMSE、prove/verify/total time、RSS，以及 LUT、params、VK、
proof、public-instances sizes。machine-readable 表在
`budget_frontier/summary.json`。

## 12. 通過／失敗 arms 與不利結果

未通過 gate 的 cells：沒有。execution/proof failures 另在下方
inventory；負 ΔPPL、方向相反或 CI 跨零都原樣保留。

## 13. 結論限制與下一步研究

本研究不能證明 SiLU 必然優於 GELU、SwiGLU 必然抑制誤差、負 ΔPPL 是模型
改善，或 standalone activation proof 等同完整模型 proof。下一步應擴大
up-trace sample coverage、在更多 checkpoints 重複、並對 exploratory
layer/token correlations 做預註冊與 FDR correction。

## 14. 完整 provenance、hashes 與重建指令

protocol SHA-256：`76e421eadc01c98a17b618728f1af82f87fc3a0b4eee37c4dbf21355ece36605`。環境、Git 狀態與 dependency-closed source
hashes 在 `provenance.json`，stage/output/raw hashes 在 `stage_status.json`
與 `bundle/data/raw_artifact_index.json`。重建單一 stage：

```bash
.venv/bin/python python_pipeline/formal/run_matched_hermite_study.py   --protocol experiments/matched_gpt2_llama_hermite/protocol.json   --output-dir results/matched_gpt2_llama_hermite   --stage <stage-name>
```

## 詳細結果與補充判讀

## 執行範圍

本 bundle 的 protocol SHA-256 為 `76e421eadc01c98a17b618728f1af82f87fc3a0b4eee37c4dbf21355ece36605`。模型層資料類型為
`production`；若此值是 `fixture`，模型品質數字只驗證 pipeline，
不可當成正式 GPT-2/LLaMA-2 結論。受控函數、factorial、up-branch 與
proof-cost 也各自標示來源，不能混成單一因果結論。

## 目前結果

- 受控 GELU/SiLU 比較使用相同 `[-128, 128]`、相同三個 budget 與相同
  circuit-faithful fixed-point 規則；完整數字在
  `controlled_activation/summary.json`。
- up-branch 的觀察 product/local RMS ratio 是 `0.445304`。
  這個比例由
  lambada1000 8 筆、ptb1000 8 筆、wikitext2 8 筆、所有 LLaMA MLP 層實際擷取的 local error 與 up tensor
  算出；
  scale sweep
  顯示它可隨 up 大小線性縮放，因此不是「SwiGLU 固定會抑制誤差」。
- 通過 model-quality non-degradation gate 的最小 budget：
  `512`。
- 最高數值精度選項仍是 `32768`；成本敏感選項與
  最高精度選項分開報告，不宣稱存在所有用途通用的 winner。

## 先看結論

1. **若目標是這六個 model/corpus cells 全部通過 model-quality
   non-degradation gate，最小 budget 是 512。**
   依 `relative ΔPPL ≤ +0.1%`
   且 Top-1 agreement `≥ 0.99` 判定，未通過的 cells 是：
   沒有。負 ΔPPL 仍只代表相對 reference 的 NLL 方向，不能稱為
   模型被「改善」。
2. **受控函數條件下，GELU 的 total RMSE 在三個 budget 都較低。**
   GELU/SiLU RMSE ratio 依序為
   `0.8127`、
   `0.6145`、
   `0.3916`。
   這只隔離函數與 fixed-point Hermite，不等於 GPT-2 架構比
   LLaMA/SwiGLU 穩。
3. **真實 LLaMA up tensor 的 observed product/local ratio 是
   `0.4453`，但它不是 SwiGLU 的固定折扣。** shuffle 後為
   `0.4537`，
   magnitude-aligned 為
   `1.3758`，
   anti-aligned 為
   `0.0277`，
   而 4× up scale 會變成
   `1.7812`（大於 1，
   代表放大）。
4. **factorial 的 activation × gating interaction point estimate 會隨
   數值 regime 改變符號，但不代表每個 budget 都有穩健的非零 effect。**
   parameter-matched、1× input 時，512 的 mean interaction 是
   `7.3355e-07`，
   95% CI 是
   `[-5.947280655992779e-07, 2.0329450516926465e-06]`；
   8192 是
   `6.07134e-09`，
   95% CI 是
   `[2.9961790016248557e-10, 1.2315442295164734e-08]`；
   32768 是
   `-4.47726e-09`，
   95% CI 是
   `[-5.053009549604516e-09, -3.91228594915365e-09]`。
   所以「SwiGLU 一定抑制 Hermite 誤差」不符合這個受控實驗。
5. **proof cost 主要由 budget 決定，不是 activation 名稱。** SiLU 相對
   GELU 的 warm prove median 差異在
   512/8192/32768 分別為
   `-1.368%`、
   `1.850%`、
   `0.511%`；相較之下，
   8192→32768 的較慢 activation warm prove median
   增加為
   `3.020×`，
   peak RSS median 從
   `0.552 GB` 增至
   `1.828 GB`。

## 值得進一步研究的觀察

- **corpus direction：** LLaMA-2 budget 512 在 LAMBADA 的
  相對 PPL 是 `-0.0409727%`，PTB 是
  `0.0630832%`，兩者在本次結果中
  **方向相反**。是否有 paired CI 跨零可直接由上表判讀；
  這只支持追查 token/activation 分布，仍只能稱為
  corpus-conditioned observation。
- **更小 local error 不保證更小 downstream gain：** 32768 的 local
  approximation 更準，但 LLaMA 的 logits/local gain 可到
  `5.4120`。
  這表示分母變小時 normalized gain 會上升，不能只看 gain 就說絕對
  logits error 變差。
- **GELU/SiLU ranking 依 metric 改變：** controlled absolute RMSE 偏向
  GELU；factorial 512 的 parameter-matched relative L2 則是 SiLU MLP
  `0.000697389`
  小於 GELU MLP
  `0.000915656`。
  這正是 absolute function error、reference normalization 與 operating
  distribution 必須分開的例子。
- **fixed-point 誤差主導 total error：** budget 512 的 floating Hermite
  interpolation RMSE 其實是 GELU
  `1.1259e-05`
  大於 SiLU
  `3.69931e-06`，
  但加入 circuit-faithful quantization 後，total RMSE ranking 反而是 GELU
  較低。這表示後續若要優化，優先改善 scale/rounding 可能比只增加 cubic
  interpolation 精度更有效。

### 受控 activation 誤差

| Budget | GELU total RMSE | SiLU total RMSE | GELU/SiLU |
| --- | --- | --- | --- |
| 512 | 0.000232832 | 0.000286497 | 0.8127 |
| 8192 | 6.959e-07 | 1.13249e-06 | 0.6145 |
| 32768 | 3.99378e-08 | 1.01989e-07 | 0.3916 |

這張表隔離 activation function 與 fixed-point Hermite 本身。它不能直接
推論 pretrained GPT-2 或 LLaMA-2 哪個模型較穩定。

### 完整模型（各自對自己的 baseline）

| 模型 | Corpus | Budget | 樣本 (eval/source) | 相對 PPL | 相對 PPL 95% CI | Top-1 | FP64 KL | LAMBADA exact | MLP/local gain | logits/local gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gpt2 | lambada1000 | 512 | 1000/1000 | -0.240693% | [-0.255989%, -0.224924%] | 0.994000 | 0.000128978 | 0.184000 | 1.30678 | 0.82459 |
| gpt2 | lambada1000 | 8192 | 1000/1000 | -0.000854547% | [-0.000915366%, -0.000792198%] | 1.000000 | 2.35103e-09 | 0.184000 | 1.2937 | 0.900988 |
| gpt2 | lambada1000 | 32768 | 1000/1000 | -4.89609e-05% | [-6.17078e-05%, -3.50997e-05%] | 1.000000 | 1.30736e-10 | 0.184000 | 1.64233 | 1.02209 |
| gpt2 | ptb1000 | 512 | 1000/1000 | -0.139443% | [-0.161836%, -0.116939%] | 0.990000 | 0.000111093 | — | 1.02292 | 2.97748 |
| gpt2 | ptb1000 | 8192 | 1000/1000 | -0.000215682% | [-0.000309465%, -0.000121545%] | 1.000000 | 2.03687e-09 | — | 1.04162 | 3.12191 |
| gpt2 | ptb1000 | 32768 | 1000/1000 | -8.16239e-06% | [-2.79548e-05%, 1.22827e-05%] | 1.000000 | 1.20585e-10 | — | 1.24545 | 2.72576 |
| gpt2 | wikitext2 | 512 | 2179/2185 | -0.108636% | [-0.117856%, -0.0987125%] | 0.994034 | 8.99699e-05 | — | 1.15623 | 1.30374 |
| gpt2 | wikitext2 | 8192 | 2179/2185 | -0.000411224% | [-0.000449373%, -0.000370768%] | 1.000000 | 1.75152e-09 | — | 1.17088 | 1.44234 |
| gpt2 | wikitext2 | 32768 | 2179/2185 | -3.20079e-05% | [-4.11724e-05%, -2.32051e-05%] | 1.000000 | 1.14413e-10 | — | 1.52283 | 1.59279 |
| llama2 | lambada1000 | 512 | 1000/1000 | -0.0409727% | [-0.0474337%, -0.0344669%] | 0.995000 | 1.83305e-05 | 0.460000 | 2.22515 | 2.67548 |
| llama2 | lambada1000 | 8192 | 1000/1000 | -0.000201116% | [-0.000235691%, -0.000166444%] | 1.000000 | 5.24895e-10 | 0.460000 | 2.28271 | 2.53731 |
| llama2 | lambada1000 | 32768 | 1000/1000 | -2.25979e-05% | [-3.0179e-05%, -1.53075e-05%] | 1.000000 | 3.59858e-11 | 0.460000 | 4.59273 | 5.41195 |
| llama2 | ptb1000 | 512 | 1000/1000 | 0.0630832% | [0.0452076%, 0.0814937%] | 0.997000 | 0.000101837 | — | 1.65957 | 3.36564 |
| llama2 | ptb1000 | 8192 | 1000/1000 | 0.000313464% | [0.000233108%, 0.000398531%] | 1.000000 | 2.22803e-09 | — | 1.61799 | 2.96447 |
| llama2 | ptb1000 | 32768 | 1000/1000 | 2.54953e-05% | [1.35181e-05%, 3.77868e-05%] | 1.000000 | 4.20226e-11 | — | 2.74313 | 5.22956 |
| llama2 | wikitext2 | 512 | 2185/2185 | 0.00990284% | [0.00541128%, 0.0144037%] | 0.997254 | 1.68371e-05 | — | 1.63158 | 1.97556 |
| llama2 | wikitext2 | 8192 | 2185/2185 | -9.92828e-06% | [-3.32877e-05%, 1.452e-05%] | 1.000000 | 5.13774e-10 | — | 1.88122 | 2.16767 |
| llama2 | wikitext2 | 32768 | 2185/2185 | -7.98815e-06% | [-1.36665e-05%, -2.58462e-06%] | 1.000000 | 3.66741e-11 | — | 3.87052 | 5.03224 |

GPT-2 與 LLaMA-2 的 PPL 不互相比大小；表中只比較各自 baseline 被 Hermite
替換後的相對變化。raw logits RMSE 也不拿來做跨模型排名。

### GPT-2 原生 tanh-GELU sensitivity

| Corpus | 相對 PPL | Top-1 | FP64 KL | local rel-L2 | MLP rel-L2 | logits rel-L2 |
| --- | --- | --- | --- | --- | --- | --- |
| wikitext2 | -0.00651723% | 0.999541 | 2.73302e-06 | 0.000787292 | 0.000754136 | 0.00067874 |
| lambada1000 | 0.00389427% | 0.999000 | 3.13393e-06 | 0.000787255 | 0.00080189 | 0.000419544 |
| ptb1000 | 0.0171706% | 0.999000 | 3.43595e-06 | 0.00073902 | 0.00054819 | 0.00112611 |

這一組回答「exact-erf 歷史 Hermite reference 與 GPT-2 原生 tanh 公式本身
差多少」，不併入 Hermite approximation error。

### matched proof cost

| Activation | Budget | warm prove median (s) | IQR (s) | warm verify median (s) |
| --- | --- | --- | --- | --- |
| gelu_erf | 512 | 0.585 | 0.028 | 0.009 |
| silu | 512 | 0.577 | 0.041 | 0.007 |
| gelu_erf | 8192 | 2.432 | 0.022 | 0.007 |
| silu | 8192 | 2.477 | 0.012 | 0.007 |
| gelu_erf | 32768 | 7.443 | 0.032 | 0.007 |
| silu | 32768 | 7.481 | 0.016 | 0.007 |

只有 `measurement_mode=production` 才能進入 production bundle；每一筆都
必須通過 independent verifier。

### 四組 factorial 與 signed bias

四組 factorial 的 activation × gating interaction mean effect 範圍是
`-4.47726e-09` 到 `1.94751e-06`。
完整 paired-seed intervals 在 `factorial_mlp/summary.json`。這裡報 effect
size 與區間，不用 10% 當機制成立門檻。

| 模型 / Corpus / Budget | mean ΔNLL | median ΔNLL | positive fraction | near-zero fraction | token-weighted bootstrap relative ΔPPL | 95% CI | signed act. N |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gpt2|lambada1000|32768 | -4.90016e-07 | -4.84406e-07 | 0.3660 | 0.4020 | -4.89807e-07 | [-6.2048e-07, -3.53425e-07] | 1000 |
| gpt2|lambada1000|512 | -0.00241042 | -0.00233072 | 0.1490 | 0.0000 | -0.00240554 | [-0.00255883, -0.00225623] | 1000 |
| gpt2|lambada1000|8192 | -8.54732e-06 | -8.71931e-06 | 0.1870 | 0.0670 | -8.54709e-06 | [-9.1503e-06, -7.96086e-06] | 1000 |
| gpt2|ptb1000|32768 | -3.02218e-08 | 0 | 0.4580 | 0.2380 | -8.37349e-08 | [-2.78204e-07, 1.04441e-07] | 1000 |
| gpt2|ptb1000|512 | -0.00142772 | -0.00119898 | 0.3640 | 0.0000 | -0.00138985 | [-0.00160573, -0.00117994] | 1000 |
| gpt2|ptb1000|8192 | -2.28514e-06 | -2.31816e-06 | 0.4280 | 0.0510 | -2.13989e-06 | [-3.05985e-06, -1.27759e-06] | 1000 |
| gpt2|wikitext2|32768 | -5.66243e-07 | -4.84406e-07 | 0.4016 | 0.3782 | -3.19648e-07 | [-4.05838e-07, -2.28533e-07] | 2179 |
| gpt2|wikitext2|512 | -0.00119713 | -0.00112721 | 0.3102 | 0.0000 | -0.00108636 | [-0.00117825, -0.000996626] | 2179 |
| gpt2|wikitext2|8192 | -4.65137e-06 | -4.35965e-06 | 0.3291 | 0.0776 | -4.11023e-06 | [-4.49695e-06, -3.71711e-06] | 2179 |
| llama2|lambada1000|32768 | -2.25979e-07 | -2.42203e-07 | 0.3930 | 0.6560 | -2.26218e-07 | [-2.98652e-07, -1.55246e-07] | 1000 |
| llama2|lambada1000|512 | -0.000409816 | -0.000374809 | 0.3390 | 0.0000 | -0.000410306 | [-0.000473305, -0.000344628] | 1000 |
| llama2|lambada1000|8192 | -2.0112e-06 | -1.69542e-06 | 0.3380 | 0.2040 | -2.01125e-06 | [-2.35037e-06, -1.67838e-06] | 1000 |
| llama2|ptb1000|32768 | 3.04869e-07 | 0 | 0.4930 | 0.4380 | 2.55569e-07 | [1.33047e-07, 3.78337e-07] | 1000 |
| llama2|ptb1000|512 | 0.000820502 | 0.000394271 | 0.6030 | 0.0000 | 0.000632164 | [0.000457499, 0.000835745] | 1000 |
| llama2|ptb1000|8192 | 3.89811e-06 | 2.21188e-06 | 0.6030 | 0.1000 | 3.13928e-06 | [2.32774e-06, 4.03866e-06] | 1000 |
| llama2|wikitext2|32768 | -6.31632e-08 | 0 | 0.4279 | 0.6183 | -7.99523e-08 | [-1.33312e-07, -2.96733e-08] | 2185 |
| llama2|wikitext2|512 | 0.000137418 | 7.60517e-05 | 0.5387 | 0.0005 | 9.81607e-05 | [5.64565e-05, 0.000141541] | 2185 |
| llama2|wikitext2|8192 | -1.21017e-07 | -2.42203e-07 | 0.4805 | 0.1684 | -1.0357e-07 | [-3.39346e-07, 1.40621e-07] | 2185 |

ΔNLL 的正負都保留；負值不能被寫成「Hermite 改善 pretrained model」。
LLaMA 的 full-model v2 records 原本沒有 signed activation error；本 study
另跑一個與相同 manifest、model revision、config/LUT hashes 綁定的 capture，
每個 sample、每層依 protocol 固定取
256 個 activation positions，
補上 signed 與
absolute local error。這是 deterministic sampled estimator，不冒充全部
activation elements 的 exact mean。

### 對齊的 layerwise propagation

GPT-2 的 12 層與 LLaMA-2 的 32 層以 `normalized_depth = layer/(L-1)`
對齊；每一列保留 boundary、count、RMSE、reference RMS、relative L2 與
cosine。原始表在 `bundle/data/aligned_layerwise.csv`，heatmap 在
`bundle/charts/layerwise_relative_l2_heatmap.svg`。層數與 tensor scale 不同，因此
只用 normalized metrics 解讀跨模型 propagation，不用 raw RMSE 排名。

### Budget frontier / Pareto 讀法

`bundle/data/budget_frontier.csv` 同時列 model gate、worst relative PPL、
minimum Top-1、maximum propagation gain、controlled RMSE、warm proof time、
peak RSS 與 proof bytes。最小全數穩定 budget 是
512；最高 budget 32768 提供最高數值 fidelity，
但成本由實測 proof time 與 RSS 欄位判讀。這些是用途條件式選擇，不是
單一 winner。

## Fairness 與 confounders

- 兩個 pretrained model 都保留原生 MLP architecture；沒有把 GPT-2 改成
  SwiGLU，也沒有把 LLaMA 改成 GELU MLP。
- 兩個 model 使用相同 source-text manifests，但 tokenizer 與有效
  next-token label count 各自保留；PPL 只和自己的 baseline 比。
- WikiText-2 manifest 有
  2185 筆；GPT-2
  tokenizer 下有 6 筆不足兩個
  token，故 GPT-2 model-quality 聚合使用 2179 筆並
  明列 skipped count。沒有把 skipped rows 補成零誤差。
- controlled activation 與 proof benchmark 才真正固定 domain、budget、
  fixed-point scales 與 input tensor；完整模型比較仍同時含 checkpoint、
  tokenizer、architecture 與 operating-distribution 差異。
- GPT-2 exact-erf 是歷史 Hermite reference；native tanh-GELU 是獨立
  sensitivity，不混入 approximation error。

## Arm failure inventory

- execution/proof failure：0；36 筆 proof 全部通過
  independent verifier。
- stability-gate failure：沒有；結果原樣保留。
- 最小全數通過既有 gate 的 budget：512。
- product identity：真實 trace 的 max residual 與 relative RMS 都在明列的
  FP32 tolerance 內；不是硬編碼 `passed=true`。

## Artifact 與重建方式

- `bundle/data/error_by_x.csv`：controlled signed/localized error。
- `bundle/data/aligned_layerwise.csv`：兩模型的對齊 layer boundaries。
- `bundle/data/proof_repetitions.csv`：所有 cold/warm repetition。
- `bundle/data/factorial_effects.csv`、`signed_bias.csv`、
  `signed_layerwise.csv`、`signed_corpus_interactions.csv`、
  `budget_frontier.csv`：統計與 Pareto 的 machine-readable source。
- 七類必要 SVG 都在 `bundle/charts/`，每張在 `bundle/summary.json` 指向 source。
- raw record 與外部 LLaMA artifact 的 SHA-256 都納入 stage resume identity；
  `provenance.json` 保存環境、Git 與 source hashes。
- `bundle/raw/` 以 relative symlinks 收納 GPT-2、LLaMA 與 signed-capture
  raw records；不複製數百 MB 檔案，也不產生第二份可能漂移的真實來源。

重跑單一 stage：

```bash
.venv/bin/python python_pipeline/formal/run_matched_hermite_study.py   --protocol experiments/matched_gpt2_llama_hermite/protocol.json   --output-dir results/matched_gpt2_llama_hermite   --stage <stage-name>
```

## 如何讀 code 與資料

1. `protocol.json`：整個實驗不能偷偷改動的設定。
2. `stage_status.json`：每一階段是否完成及耗時。
3. 各 stage 的 `summary.json`：圖表與報告的 machine-readable 真實來源。
4. `bundle/charts/*.source.csv`：每張圖對應的原始表。
5. 本報告：只做解釋，不是另外一份手填數據。

## 可主張與不可主張

受控函數實驗可以比較 GELU 與 SiLU 在相同數值條件下的 Hermite 誤差。
factorial 實驗可以描述本 protocol 的 activation、gating 與 interaction
effect。完整 pretrained 模型結果只能稱為 checkpoint、corpus 與
instrumentation 條件下的觀察；不能據此宣稱 SwiGLU 永遠優於 GELU MLP。
