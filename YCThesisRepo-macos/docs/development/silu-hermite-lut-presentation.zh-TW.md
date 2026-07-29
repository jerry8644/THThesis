# GELU vs SiLU／SwiGLU：Hermite-LUT 移植後的實驗觀察

> 用途：向老師報告 GELU 與 SiLU／SwiGLU 的差異，以及這些差異帶出的後續研究問題。每個 `##` 代表一頁投影片。

## 第 1 頁｜這次要回答的問題

### Hermite-LUT 換到另一種 activation 與 MLP 後，效果還成立嗎？

我們比較兩條路徑：

```text
GPT-2：GELU → 一般 MLP
LLaMA-2：SiLU → SwiGLU
```

目前的答案是：

- Hermite-LUT 在 SiLU／SwiGLU 上仍能維持模型品質
- 但 approximation error、量化影響與誤差傳遞方式都和 GELU 不完全相同
- 因此「可以移植」不等於「兩邊的行為完全一樣」

## 第 2 頁｜為什麼選擇 SiLU？

### 用 SiLU 檢查 Hermite-LUT 是否真的具有通用性

- SiLU 是 LLaMA 等模型使用的重要 activation，實際上具有應用價值
- 它通常放在 SwiGLU 裡，不只函數和 GELU 不同，MLP 結構也不同
- 如果 Hermite-LUT 在這條路徑仍然有效，才能支持它不是只對 GELU 有效

**選擇 SiLU 的目的：**同時測試跨 activation 與跨 MLP architecture 的 transferability。

## 第 3 頁｜為什麼可行？預期會發生什麼？

### Proof 架構能沿用，但數值行為需要重新驗證

**為什麼可行**

- SiLU 和 GELU 都是平滑函數，可以取得函數值與導數來建立 Hermite-LUT
- circuit 沒有寫死 GELU 公式，而是讀取 LUT 的端點值與斜率
- 因此更換 SiLU LUT、輸入範圍與模型資料後，核心 proof 架構可以共用

**移植前的預期**

| 改變 | 預期狀況 |
|---|---|
| GELU → SiLU | approximation error 與 fixed-point sensitivity 可能不同 |
| GPT-2 → LLaMA | 真實輸入分布與適合的 LUT domain 會改變 |
| 一般 MLP → SwiGLU | local error 可能被 up branch 抑制或放大 |
| Activation → 完整模型 | activation error 小，不代表模型影響一定小 |

## 第 4 頁｜怎麼讓 GELU 與 SiLU 的比較有意義？

### 分成「函數差異」與「完整模型差異」

**受控函數比較**

- GELU 與 SiLU 使用相同 `[-128,128]`、budget、fixed-point scale 與 Hermite 計算
- 用來隔離 activation function 與量化後的差異

**完整模型比較**

- GPT-2／GELU 與 LLaMA-2／SiLU／SwiGLU 各自和自己的 native baseline 比
- 觀察 Hermite replacement 前後的相對變化

> 兩個模型的 raw PPL 與 raw logits error 不直接互相比大小。

## 第 5 頁｜觀察一：相同資源下，SiLU 的 total RMSE 較高

### Controlled activation total RMSE

| Budget | GELU | SiLU | GELU／SiLU |
|---:|---:|---:|---:|
| 512 | 2.33×10⁻⁴ | 2.86×10⁻⁴ | 0.813× |
| 8192 | 6.96×10⁻⁷ | 1.13×10⁻⁶ | 0.615× |
| 32768 | 3.99×10⁻⁸ | 1.02×10⁻⁷ | 0.392× |

- 三個 budget 下，SiLU 的 circuit-faithful total RMSE 都高於 GELU
- budget 越大，兩者的相對差距反而越明顯
- Hermite-LUT 能移植，但 SiLU 不一定和 GELU 一樣容易近似

**值得追問：**差距來自函數形狀，還是 fixed-point 設定？

> 完整數據：附錄 5（對應本頁）。

## 第 6 頁｜觀察二：加入 fixed-point 後，誤差排名反轉

### Budget 512 的例子

| 計算階段 | GELU RMSE | SiLU RMSE | 較低者 |
|---|---:|---:|---|
| 浮點 Hermite interpolation | 1.13×10⁻⁵ | 3.70×10⁻⁶ | SiLU |
| Circuit-faithful total error | 2.33×10⁻⁴ | 2.86×10⁻⁴ | GELU |

只看 cubic interpolation 時，SiLU 的誤差較低；加入 circuit 使用的量化與 rounding 後，結果反而變成 GELU 較低。

**實驗解讀：**目前看到的 GELU／SiLU 差距，可能主要受 fixed-point scale 與 rounding 影響，不宜只歸因於 activation function。

**下一步假設：**針對 SiLU 個別調整 scale／rounding，可能比單純增加 budget 更有效。

> 完整數據：附錄 6（對應本頁）。

## 第 7 頁｜觀察三：換一種誤差指標，排名也會改變

### 「誰比較好」取決於我們測量什麼

| 實驗 | GELU | SiLU | 結果 |
|---|---:|---:|---|
| Controlled total RMSE，budget 512 | 2.33×10⁻⁴ | 2.86×10⁻⁴ | GELU 較低 |
| Parameter-matched MLP relative L2，budget 512 | 9.16×10⁻⁴ | 6.97×10⁻⁴ | SiLU 較低 |

這兩個結果並不矛盾：

- absolute RMSE 看函數輸出的絕對差
- relative L2 會受到 reference magnitude 與實際 operating distribution 影響
- MLP 指標還包含後續結構的傳遞效果

**值得追問：**哪一種指標最能預測最後的模型品質？

> 完整數據：附錄 7（對應本頁）。

## 第 8 頁｜觀察四：兩條模型路徑都通過品質門檻

### Model-Quality Non-Degradation Gate

```text
relative ΔPPL ≤ +0.1%
Top-1 agreement ≥ 0.99
```

| Budget | GPT-2／GELU | LLaMA-2／SiLU／SwiGLU |
|---:|:---:|:---:|
| 512 | 3／3 corpora 通過 | 3／3 corpora 通過 |
| 8192 | 3／3 corpora 通過 | 3／3 corpora 通過 |
| 32768 | 3／3 corpora 通過 | 3／3 corpora 通過 |

**最小全數通過 budget：512。**

**實驗解讀：**在目前兩個模型與三個 corpora 的範圍內，SiLU／SwiGLU 沒有破壞 Hermite-LUT 的 model-level non-degradation 結果。

> 負的 ΔPPL 只代表變化方向，不解讀成 Hermite-LUT 改善了 pretrained model。

> 完整數據：附錄 8（對應本頁）。

## 第 9 頁｜觀察五：SiLU／SwiGLU 的 ΔPPL 方向會隨 corpus 改變

### Budget 512 的 relative ΔPPL

| Corpus | GPT-2／GELU | LLaMA-2／SiLU／SwiGLU |
|---|---:|---:|
| WikiText-2 | −0.1086% | +0.0099% |
| LAMBADA-1000 | −0.2407% | −0.0410% |
| PTB-1000 | −0.1394% | +0.0631% |

- GPT-2／GELU 在三個 corpora 上方向一致
- LLaMA-2／SiLU／SwiGLU 在 LAMBADA 為負，在 WikiText-2 與 PTB 為正
- 六格都通過 non-degradation gate，但誤差對資料的反應不相同
- Activation error 與 ΔNLL 的 Spearman 只約落在 `−0.088` 到 `+0.080`

**這是觀察，不是因果結論：**模型、tokenizer、架構與 activation 同時不同。

**值得追問：**除了 activation error 大小，哪些 token、layer 或資料分布會決定 ΔPPL 方向？

> 完整數據：附錄 9（對應本頁）。

## 第 10 頁｜觀察六：SiLU／SwiGLU 路徑的 normalized propagation 較大

### Local error 傳到 MLP 與 logits 的比例

| 模型路徑 | MLP／local gain 範圍 | Logits／local gain 範圍 |
|---|---:|---:|
| GPT-2／GELU | 1.02×–1.64× | 0.82×–3.12× |
| LLaMA-2／SiLU／SwiGLU | 1.62×–4.59× | 1.98×–5.41× |

- 本次資料中，LLaMA 路徑的 normalized gain 範圍較高
- 這可能和 SwiGLU、projection scale、layer structure 或分母大小有關
- budget 32768 的 local error 更小，但 logits／local gain 仍可到 `5.41×`

**注意：**gain 變大不代表 absolute logits error 變差；local error 變小也會讓比例上升。

**值得追問：**高 gain 集中在哪些 layers、tokens 與 up-branch 狀態？

> 完整數據：附錄 10（對應本頁）。

## 第 11 頁｜觀察七：三個 corpus 都看到縮小，但比例不是常數

### SiLU local error 進入 SwiGLU 後

```text
SwiGLU product error
= SiLU local error × up-branch value
```

| Corpus | Product RMSE／local RMSE |
|---|---:|
| LAMBADA-1000 | 0.462× |
| PTB-1000 | 0.427× |
| WikiText-2 | 0.447× |
| 三語料 pooled | 0.445× |

三個 corpus 各擷取 8 筆真實 trace；觀察值落在 `0.427×–0.462×`，pooled
結果約為 `0.445×`。

**但這只是 observed behavior：**它反映目前資料中 up values 的大小與對齊方式，不是 SwiGLU 固有的 55% 誤差折扣。

> 完整數據：附錄 11（對應本頁）。

## 第 12 頁｜觀察八：改變 up branch，SwiGLU 可抑制也可放大

### Product／local RMSE sensitivity

| Up-branch condition | Ratio |
|---|---:|
| 三語料 pooled trace | 0.445× |
| Shuffle | 0.454× |
| 誤差對齊大 up values | 1.376× |
| 誤差對齊小 up values | 0.028× |
| Up branch 放大 4 倍 | 1.781× |

- 同一批 local error，只改變 up branch，就能從強烈抑制變成放大
- SwiGLU 的效果同時取決於 up-value scale 與 error alignment

**研究方向：**除了量 activation error，也要量每層的 up distribution，以及大誤差是否剛好對齊大 up values。

> 完整數據：附錄 12（對應本頁）。

## 第 13 頁｜觀察九：Activation × gating interaction 不是固定方向

### Parameter-matched、1× input 的 factorial observation

| Budget | Mean interaction | 95% CI | 目前讀法 |
|---:|---:|---:|---|
| 512 | +7.34×10⁻⁷ | 跨過 0 | 無法確認非零 effect |
| 8192 | +6.07×10⁻⁹ | 大於 0 | 很小的正向 effect |
| 32768 | −4.48×10⁻⁹ | 小於 0 | 很小的反向 effect |

- interaction point estimate 會隨 numerical regime 改變符號
- 跨兩種 matching designs × 三種 input scales：
  - 512：2／6 為正、4／6 跨過 0
  - 8192：1／6 為正、5／6 跨過 0
  - 32768：5／6 為負、1／6 跨過 0
- 因此不能建立「SwiGLU 一定抑制」或「一定放大」的通則

**值得追問：**這個 sign change 是穩定機制，還是 scale、seed 與 normalization 造成的數值現象？

> 完整數據：附錄 13（對應本頁）。

## 第 14 頁｜觀察十：Standalone activation proof 沒有主要 overhead

### Matched standalone activation proving time

| Budget | GELU | SiLU | SiLU 相對差異 |
|---:|---:|---:|---:|
| 512 | 0.585 s | 0.577 s | −1.37% |
| 8192 | 2.432 s | 2.477 s | +1.85% |
| 32768 | 7.443 s | 7.481 s | +0.51% |

- 同 budget 下，GELU／SiLU 差異只有約 `0.5%–1.9%`，方向也不固定
- 相較之下，budget 8192 → 32768 讓較慢一側的時間變成 `3.02×`
- peak memory 也從約 `0.55 GB` 增至 `1.83 GB`

**比較結論：**activation identity 只有小幅成本差異，budget 才是目前主要的 proof-cost 變因。

> 這裡只證明 standalone activation；不包含 SwiGLU multiplication、MLP 或 full-model proof。

> 完整數據：附錄 14（對應本頁）。

## 第 15 頁｜觀察十一：三種 budget 都有合理用途

### 全部通過 gate，不代表成本與 fidelity 相同

| Budget | 最大 \|ΔPPL\| | 較慢的 warm prove | Peak RSS | 適合的讀法 |
|---:|---:|---:|---:|---|
| 512 | 0.2407% | 0.585 s | 0.55 GB | 最小穩定、成本敏感 |
| 8192 | 0.000855% | 2.477 s | 0.55 GB | 中間成本、漂移已接近零 |
| 32768 | 0.000049% | 7.481 s | 1.83 GB | 最高 numerical fidelity |

- 三個 budget 都是 Pareto non-dominated
- 512 已讓六個 model／corpus cells 全部通過
- 增加 budget 的主要價值是降低 numerical drift，不是讓 gate 從失敗變通過

**決策方式：**依成本與 fidelity 需求選擇，不宣稱存在 universal winner。

> 完整數據：附錄 15（對應本頁）。

## 第 16 頁｜把目前觀察放在一起

### 可移植的部分，和需要重新研究的部分

| 面向 | 目前觀察 |
|---|---|
| Model quality | GELU 與 SiLU／SwiGLU 的三種 budget 都通過 gate |
| Controlled error | 相同 fixed-point 條件下，SiLU total RMSE 較高 |
| Quantization | 浮點與 fixed-point 的 GELU／SiLU 排名會反轉 |
| Metric | Absolute function RMSE 與 MLP relative L2 的排名不同 |
| Error propagation | SwiGLU 會依 up scale 與 alignment 抑制或放大 |
| Proof cost | GELU／SiLU 差異小，主要由 budget 決定 |
| Budget choice | 三種 budget 都通過，但對應不同成本與 fidelity |

**整體判斷：**Hermite-LUT 的 transferability 得到支持，但最佳 numerical design 與誤差傳遞模型不能直接從 GELU 搬到 SiLU／SwiGLU。

## 第 17 頁｜下一步研究：會議上需要決定什麼？

### 建議優先討論的五個問題

1. **SiLU-specific quantization：**是否先搜尋更合適的 scale／rounding，再增加 LUT budget？

2. **Corpus-conditioned behavior：**是否追蹤不同 corpus 的 token、layer 與 activation distribution，解釋 signed ΔPPL 方向？

3. **SwiGLU error alignment：**是否做 layer-wise 分析，找出 local error 與大 up values 對齊的位置？

4. **Metric-to-quality prediction：**Absolute RMSE、relative L2、KL 與 Top-1，哪個最能預測模型退化？

5. **Transferability boundary：**下一個 activation／gated architecture 要選哪一個，才能驗證這不是 GELU 與 SiLU 的特例？

## 第 18 頁｜這次可以帶走的結論

### 移植成功，但新的研究問題比「能不能跑」更重要

- Hermite-LUT 在 SiLU／SwiGLU 上仍通過目前的模型品質門檻
- GELU 與 SiLU 的差異會被 fixed-point 設計與評估指標放大或反轉
- SwiGLU 的誤差傳遞不是固定方向，而是由資料與 up branch 共同決定
- proof cost 對 activation 不敏感，三種 budget 則提供不同成本／fidelity 選擇

**下一階段核心：**找出哪些 activation-specific 與 architecture-specific 因素，真正決定 Hermite-LUT 的誤差與模型影響。

## 附錄 5｜第 5 頁的完整數據

> 對應主頁：第 5 頁。這裡列出每個 budget 的 interpolation、fixed-point 與 total RMSE，主頁只呈現 total RMSE。

| Budget | GELU interpolation | GELU fixed-point | GELU total | SiLU interpolation | SiLU fixed-point | SiLU total |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1.125898×10⁻⁵ | 2.321678×10⁻⁴ | 2.328325×10⁻⁴ | 3.699307×10⁻⁶ | 2.864272×10⁻⁴ | 2.864969×10⁻⁴ |
| 8192 | 1.741023×10⁻¹⁰ | 6.958946×10⁻⁷ | 6.959004×10⁻⁷ | 5.677885×10⁻¹¹ | 1.132491×10⁻⁶ | 1.132493×10⁻⁶ |
| 32768 | 6.723567×10⁻¹³ | 3.993776×10⁻⁸ | 3.993777×10⁻⁸ | 2.192664×10⁻¹³ | 1.019891×10⁻⁷ | 1.019891×10⁻⁷ |

資料來源：`results/matched_gpt2_llama_hermite/controlled_activation/summary.json`

## 附錄 6｜第 6 頁的完整數據

> 對應主頁：第 6 頁。主頁用 budget 512 說明排名反轉；此處補齊三個 budget。

| Budget | GELU interpolation | SiLU interpolation | 浮點較低者 | GELU total | SiLU total | Total 較低者 |
|---:|---:|---:|:---:|---:|---:|:---:|
| 512 | 1.125898×10⁻⁵ | 3.699307×10⁻⁶ | SiLU | 2.328325×10⁻⁴ | 2.864969×10⁻⁴ | GELU |
| 8192 | 1.741023×10⁻¹⁰ | 5.677885×10⁻¹¹ | SiLU | 6.959004×10⁻⁷ | 1.132493×10⁻⁶ | GELU |
| 32768 | 6.723567×10⁻¹³ | 2.192664×10⁻¹³ | SiLU | 3.993777×10⁻⁸ | 1.019891×10⁻⁷ | GELU |

三個 budget 都出現相同反轉：interpolation 是 SiLU 較低，加入 fixed-point 後則是 GELU total RMSE 較低。

資料來源：`results/matched_gpt2_llama_hermite/controlled_activation/summary.json`

## 附錄 7｜第 7 頁的完整數據

> 對應主頁：第 7 頁。比較相同三個 budget 下，controlled absolute RMSE 與 parameter-matched、1× input MLP relative L2 的排名。

| Budget | Controlled GELU total RMSE | Controlled SiLU total RMSE | RMSE 較低者 | GELU MLP relative L2 | SiLU MLP relative L2 | Relative L2 較低者 |
|---:|---:|---:|:---:|---:|---:|:---:|
| 512 | 2.328325×10⁻⁴ | 2.864969×10⁻⁴ | GELU | 9.156563×10⁻⁴ | 6.973888×10⁻⁴ | SiLU |
| 8192 | 6.959004×10⁻⁷ | 1.132493×10⁻⁶ | GELU | 3.825033×10⁻⁶ | 4.357899×10⁻⁶ | GELU |
| 32768 | 3.993777×10⁻⁸ | 1.019891×10⁻⁷ | GELU | 6.449704×10⁻⁷ | 6.707003×10⁻⁷ | GELU |

只有 budget 512 出現跨 metric 的 GELU／SiLU 排名反轉；8192 與 32768 的兩種指標都由 GELU 較低。

資料來源：
`results/matched_gpt2_llama_hermite/controlled_activation/summary.json`、
`results/matched_gpt2_llama_hermite/factorial_mlp/summary.json`

## 附錄 8｜第 8 頁的完整數據

> 對應主頁：第 8 頁。以下 18 格是 2 個模型 × 3 個 corpus × 3 個 budget；沒有再對 corpus 或 budget 取平均。

| 模型 | Corpus | Budget | Relative ΔPPL | Top-1 agreement | Gate |
|---|---|---:|---:|---:|:---:|
| GPT-2／GELU | WikiText-2 | 512 | −0.108636% | 0.994034 | 通過 |
| GPT-2／GELU | WikiText-2 | 8192 | −0.000411% | 1.000000 | 通過 |
| GPT-2／GELU | WikiText-2 | 32768 | −0.000032% | 1.000000 | 通過 |
| GPT-2／GELU | LAMBADA-1000 | 512 | −0.240693% | 0.994000 | 通過 |
| GPT-2／GELU | LAMBADA-1000 | 8192 | −0.000855% | 1.000000 | 通過 |
| GPT-2／GELU | LAMBADA-1000 | 32768 | −0.000049% | 1.000000 | 通過 |
| GPT-2／GELU | PTB-1000 | 512 | −0.139443% | 0.990000 | 通過 |
| GPT-2／GELU | PTB-1000 | 8192 | −0.000216% | 1.000000 | 通過 |
| GPT-2／GELU | PTB-1000 | 32768 | −0.000008% | 1.000000 | 通過 |
| LLaMA-2／SiLU／SwiGLU | WikiText-2 | 512 | +0.009903% | 0.997254 | 通過 |
| LLaMA-2／SiLU／SwiGLU | WikiText-2 | 8192 | −0.000010% | 1.000000 | 通過 |
| LLaMA-2／SiLU／SwiGLU | WikiText-2 | 32768 | −0.000008% | 1.000000 | 通過 |
| LLaMA-2／SiLU／SwiGLU | LAMBADA-1000 | 512 | −0.040973% | 0.995000 | 通過 |
| LLaMA-2／SiLU／SwiGLU | LAMBADA-1000 | 8192 | −0.000201% | 1.000000 | 通過 |
| LLaMA-2／SiLU／SwiGLU | LAMBADA-1000 | 32768 | −0.000023% | 1.000000 | 通過 |
| LLaMA-2／SiLU／SwiGLU | PTB-1000 | 512 | +0.063083% | 0.997000 | 通過 |
| LLaMA-2／SiLU／SwiGLU | PTB-1000 | 8192 | +0.000313% | 1.000000 | 通過 |
| LLaMA-2／SiLU／SwiGLU | PTB-1000 | 32768 | +0.000025% | 1.000000 | 通過 |

Gate 定義：`relative ΔPPL ≤ +0.1%` 且 `Top-1 agreement ≥ 0.99`。負 ΔPPL 不解讀為模型改善。

資料來源：`results/matched_gpt2_llama_hermite/model_evaluation/summary.json`

## 附錄 9｜第 9 頁的完整數據

> 對應主頁：第 9 頁。ΔPPL 與 95% CI 來自 paired bootstrap；兩個 Spearman 欄分別使用 absolute 與 signed activation error。

| 模型 | Corpus | Budget | Bootstrap ΔPPL（95% CI） | 方向 | ρ(abs) | ρ(signed) |
|---|---|---:|---:|:---:|---:|---:|
| GPT-2 | LAMBADA | 512 | −0.240554% [−0.255883%, −0.225623%] | 負 | +0.0699 | −0.0726 |
| GPT-2 | LAMBADA | 8192 | −0.000855% [−0.000915%, −0.000796%] | 負 | −0.0392 | +0.0785 |
| GPT-2 | LAMBADA | 32768 | −0.000049% [−0.000062%, −0.000035%] | 負 | −0.0095 | +0.0443 |
| GPT-2 | PTB | 512 | −0.138985% [−0.160573%, −0.117994%] | 負 | +0.0082 | −0.0140 |
| GPT-2 | PTB | 8192 | −0.000214% [−0.000306%, −0.000128%] | 負 | −0.0192 | +0.0070 |
| GPT-2 | PTB | 32768 | −0.000008% [−0.000028%, +0.000010%] | 不確定 | +0.0213 | −0.0094 |
| GPT-2 | WikiText-2 | 512 | −0.108636% [−0.117825%, −0.099663%] | 負 | −0.0356 | +0.0366 |
| GPT-2 | WikiText-2 | 8192 | −0.000411% [−0.000450%, −0.000372%] | 負 | +0.0354 | −0.0552 |
| GPT-2 | WikiText-2 | 32768 | −0.000032% [−0.000041%, −0.000023%] | 負 | +0.0512 | −0.0454 |
| LLaMA-2 | LAMBADA | 512 | −0.041031% [−0.047331%, −0.034463%] | 負 | −0.0301 | +0.0362 |
| LLaMA-2 | LAMBADA | 8192 | −0.000201% [−0.000235%, −0.000168%] | 負 | +0.0382 | −0.0517 |
| LLaMA-2 | LAMBADA | 32768 | −0.000023% [−0.000030%, −0.000016%] | 負 | +0.0018 | −0.0197 |
| LLaMA-2 | PTB | 512 | +0.063216% [+0.045750%, +0.083575%] | 正 | +0.0802 | −0.0876 |
| LLaMA-2 | PTB | 8192 | +0.000314% [+0.000233%, +0.000404%] | 正 | −0.0382 | +0.0381 |
| LLaMA-2 | PTB | 32768 | +0.000026% [+0.000013%, +0.000038%] | 正 | −0.0319 | +0.0286 |
| LLaMA-2 | WikiText-2 | 512 | +0.009816% [+0.005646%, +0.014154%] | 正 | +0.0328 | −0.0375 |
| LLaMA-2 | WikiText-2 | 8192 | −0.000010% [−0.000034%, +0.000014%] | 不確定 | +0.0200 | −0.0337 |
| LLaMA-2 | WikiText-2 | 32768 | −0.000008% [−0.000013%, −0.000003%] | 負 | −0.0306 | +0.0257 |

資料來源：`results/matched_gpt2_llama_hermite/signed_bias/summary.json`

## 附錄 10｜第 10 頁的完整數據

> 對應主頁：第 10 頁。主頁顯示各模型路徑的範圍；此處展開全部 model × corpus × budget。

| 模型 | Corpus | Budget | Local relative L2 | MLP／local gain | Logits／local gain |
|---|---|---:|---:|---:|---:|
| GPT-2 | WikiText-2 | 512 | 3.002881×10⁻³ | 1.1562× | 1.3037× |
| GPT-2 | WikiText-2 | 8192 | 1.074346×10⁻⁵ | 1.1709× | 1.4423× |
| GPT-2 | WikiText-2 | 32768 | 7.718615×10⁻⁷ | 1.5228× | 1.5928× |
| GPT-2 | LAMBADA | 512 | 3.054702×10⁻³ | 1.3068× | 0.8246× |
| GPT-2 | LAMBADA | 8192 | 1.101540×10⁻⁵ | 1.2937× | 0.9010× |
| GPT-2 | LAMBADA | 32768 | 7.874379×10⁻⁷ | 1.6423× | 1.0221× |
| GPT-2 | PTB | 512 | 2.885583×10⁻³ | 1.0229× | 2.9775× |
| GPT-2 | PTB | 8192 | 1.044300×10⁻⁵ | 1.0416× | 3.1219× |
| GPT-2 | PTB | 32768 | 7.457791×10⁻⁷ | 1.2455× | 2.7258× |
| LLaMA-2 | WikiText-2 | 512 | 1.655796×10⁻³ | 1.6316× | 1.9756× |
| LLaMA-2 | WikiText-2 | 8192 | 8.605179×10⁻⁶ | 1.8812× | 2.1677× |
| LLaMA-2 | WikiText-2 | 32768 | 5.566985×10⁻⁷ | 3.8705× | 5.0322× |
| LLaMA-2 | LAMBADA | 512 | 1.567794×10⁻³ | 2.2251× | 2.6755× |
| LLaMA-2 | LAMBADA | 8192 | 8.159732×10⁻⁶ | 2.2827× | 2.5373× |
| LLaMA-2 | LAMBADA | 32768 | 5.284106×10⁻⁷ | 4.5927× | 5.4120× |
| LLaMA-2 | PTB | 512 | 1.697229×10⁻³ | 1.6596× | 3.3656× |
| LLaMA-2 | PTB | 8192 | 8.627728×10⁻⁶ | 1.6180× | 2.9645× |
| LLaMA-2 | PTB | 32768 | 5.577640×10⁻⁷ | 2.7431× | 5.2296× |

資料來源：`results/matched_gpt2_llama_hermite/model_evaluation/summary.json`

## 附錄 11｜第 11 頁的完整數據

> 對應主頁：第 11 頁。主頁的 corpus ratio 同時整合三個 budget；以下先展開 3 corpora × 3 budgets，再列出主頁使用的聚合值。

### 各 corpus × budget

| Corpus | Budget | Error count | Local RMSE | Product RMSE | Product／local |
|---|---:|---:|---:|---:|---:|
| LAMBADA-1000 | 512 | 524,288 | 4.272163×10⁻⁴ | 1.973208×10⁻⁴ | 0.461876× |
| LAMBADA-1000 | 8192 | 524,288 | 2.228888×10⁻⁶ | 1.088234×10⁻⁶ | 0.488241× |
| LAMBADA-1000 | 32768 | 524,288 | 1.438656×10⁻⁷ | 6.870924×10⁻⁸ | 0.477593× |
| PTB-1000 | 512 | 524,288 | 4.340560×10⁻⁴ | 1.853570×10⁻⁴ | 0.427035× |
| PTB-1000 | 8192 | 524,288 | 2.214164×10⁻⁶ | 1.017173×10⁻⁶ | 0.459394× |
| PTB-1000 | 32768 | 524,288 | 1.430223×10⁻⁷ | 6.558997×10⁻⁸ | 0.458600× |
| WikiText-2 | 512 | 524,288 | 4.292573×10⁻⁴ | 1.918249×10⁻⁴ | 0.446876× |
| WikiText-2 | 8192 | 524,288 | 2.224172×10⁻⁶ | 1.050474×10⁻⁶ | 0.472299× |
| WikiText-2 | 32768 | 524,288 | 1.435670×10⁻⁷ | 6.746740×10⁻⁸ | 0.469937× |

### 主頁使用的跨 budget／跨 corpus 聚合

| 聚合範圍 | Error count | Local RMSE | Product RMSE | Product／local |
|---|---:|---:|---:|---:|
| LAMBADA，三 budgets pooled | 1,572,864 | 2.466568×10⁻⁴ | 1.139250×10⁻⁴ | 0.461876× |
| PTB，三 budgets pooled | 1,572,864 | 2.506056×10⁻⁴ | 1.070175×10⁻⁴ | 0.427036× |
| WikiText-2，三 budgets pooled | 1,572,864 | 2.478352×10⁻⁴ | 1.107518×10⁻⁴ | 0.446877× |
| 三 corpora × 三 budgets pooled | 4,718,592 | 2.483714×10⁻⁴ | 1.106008×10⁻⁴ | 0.445304× |

每個 corpus／budget cell 使用 8 samples × 32 layers × 2,048 values。所有 pooled 值都是合併 tensor 後重算，不是 ratio 的算術平均。

資料來源：`results/matched_gpt2_llama_hermite/up_branch/summary.json`

## 附錄 12｜第 12 頁的完整數據

> 對應主頁：第 12 頁。主頁只挑代表性 pooled conditions；此處先展開 3 corpora × 3 budgets 的 8 種 intervention。

### 各 corpus × budget 的 Product／local RMSE ratio

| Corpus／Budget | Scale .25× | Scale .5× | Observed | Scale 2× | Scale 4× | Shuffle | Aligned | Anti-aligned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LAMBADA／512 | 0.115469 | 0.230938 | 0.461876 | 0.923751 | 1.847503 | 0.471581 | 0.977970 | 0.113309 |
| LAMBADA／8192 | 0.122060 | 0.244120 | 0.488241 | 0.976482 | 1.952964 | 0.456934 | 0.946082 | 0.120203 |
| LAMBADA／32768 | 0.119398 | 0.238797 | 0.477593 | 0.955186 | 1.910373 | 0.460515 | 1.212024 | 0.121352 |
| PTB／512 | 0.106759 | 0.213517 | 0.427035 | 0.854069 | 1.708139 | 0.442239 | 0.912379 | 0.106857 |
| PTB／8192 | 0.114848 | 0.229697 | 0.459394 | 0.918787 | 1.837575 | 0.441463 | 0.896324 | 0.112780 |
| PTB／32768 | 0.114650 | 0.229300 | 0.458600 | 0.917199 | 1.834398 | 0.441369 | 1.074232 | 0.113951 |
| WikiText-2／512 | 0.111719 | 0.223438 | 0.446876 | 0.893752 | 1.787505 | 0.450223 | 0.909981 | 0.110234 |
| WikiText-2／8192 | 0.118075 | 0.236149 | 0.472299 | 0.944598 | 1.889195 | 0.442847 | 0.897697 | 0.116936 |
| WikiText-2／32768 | 0.117484 | 0.234968 | 0.469937 | 0.939873 | 1.879746 | 0.448947 | 1.029864 | 0.118230 |

### 主頁使用的跨 budget／跨 corpus 聚合

| Up-branch condition | LAMBADA | PTB | WikiText-2 | Pooled |
|---|---:|---:|---:|---:|
| Scale 0.25× | 0.115469× | 0.106759× | 0.111719× | 0.111326× |
| Scale 0.5× | 0.230938× | 0.213518× | 0.223438× | 0.222652× |
| Scale 1×（observed） | 0.461876× | 0.427036× | 0.446877× | 0.445304× |
| Scale 2× | 0.923753× | 0.854071× | 0.893754× | 0.890608× |
| Scale 4× | 1.847506× | 1.708142× | 1.787508× | 1.781216× |
| Shuffle | 0.471200× | 0.446804× | 0.447298× | 0.453691× |
| Magnitude aligned | 1.442364× | 1.344723× | 1.334970× | 1.375817× |
| Magnitude anti-aligned | 0.028951× | 0.026561× | 0.027786× | 0.027733× |

這些 intervention 都直接在對應 tensor 上重算。跨 budget／corpus 的 aligned 與 anti-aligned 允許在合併後的整體排序中重新配對，因此不會等於上方 9 格結果的算術平均。

資料來源：`results/matched_gpt2_llama_hermite/up_branch/summary.json` 與其中列出的 real-trace NPZ。

## 附錄 13｜第 13 頁的完整數據

> 對應主頁：第 13 頁。共 3 budgets × 2 matching designs × 3 input scales；每格使用 30 個 paired seeds。

| Budget | Matching design | Input scale | Mean interaction | Paired-bootstrap 95% CI |
|---:|---|---:|---:|---:|
| 512 | Parameter-matched | 0.5× | +1.947506×10⁻⁶ | [−3.475259×10⁻⁷, +4.220714×10⁻⁶] |
| 512 | Parameter-matched | 1× | +7.335500×10⁻⁷ | [−5.947281×10⁻⁷, +2.032945×10⁻⁶] |
| 512 | Parameter-matched | 2× | +7.516869×10⁻⁷ | [+2.008567×10⁻⁷, +1.309946×10⁻⁶] |
| 512 | Width-matched | 0.5× | +1.597819×10⁻⁶ | [−7.336345×10⁻⁷, +3.922087×10⁻⁶] |
| 512 | Width-matched | 1× | +7.826602×10⁻⁷ | [−4.957038×10⁻⁷, +2.010147×10⁻⁶] |
| 512 | Width-matched | 2× | +6.699803×10⁻⁷ | [+1.774538×10⁻⁷, +1.152799×10⁻⁶] |
| 8192 | Parameter-matched | 0.5× | −2.765355×10⁻⁹ | [−1.221091×10⁻⁸, +6.672787×10⁻⁹] |
| 8192 | Parameter-matched | 1× | +6.071341×10⁻⁹ | [+2.996179×10⁻¹⁰, +1.231544×10⁻⁸] |
| 8192 | Parameter-matched | 2× | +8.879611×10⁻¹⁰ | [−1.935408×10⁻⁹, +3.883556×10⁻⁹] |
| 8192 | Width-matched | 0.5× | −1.146104×10⁻⁹ | [−1.001359×10⁻⁸, +7.577797×10⁻⁹] |
| 8192 | Width-matched | 1× | +2.785017×10⁻⁹ | [−2.150736×10⁻⁹, +8.409170×10⁻⁹] |
| 8192 | Width-matched | 2× | +8.020492×10⁻¹⁰ | [−1.852980×10⁻⁹, +3.489624×10⁻⁹] |
| 32768 | Parameter-matched | 0.5× | −3.037964×10⁻⁹ | [−3.985391×10⁻⁹, −2.077570×10⁻⁹] |
| 32768 | Parameter-matched | 1× | −4.477265×10⁻⁹ | [−5.053010×10⁻⁹, −3.912286×10⁻⁹] |
| 32768 | Parameter-matched | 2× | −1.440317×10⁻⁹ | [−1.839379×10⁻⁹, −1.021175×10⁻⁹] |
| 32768 | Width-matched | 0.5× | −7.360508×10⁻¹⁰ | [−1.743630×10⁻⁹, +2.336687×10⁻¹⁰] |
| 32768 | Width-matched | 1× | −2.868596×10⁻⁹ | [−3.417884×10⁻⁹, −2.329695×10⁻⁹] |
| 32768 | Width-matched | 2× | −5.924196×10⁻¹⁰ | [−1.004418×10⁻⁹, −1.360467×10⁻¹⁰] |

資料來源：`results/matched_gpt2_llama_hermite/factorial_mlp/summary.json`

## 附錄 14｜第 14 頁的完整數據

> 對應主頁：第 14 頁。主頁使用 5 次 warm proving 的 median；此處保留每次測量、IQR、verify median 與 peak RSS。

| Activation | Budget | Warm prove 5 runs（s） | Median（s） | IQR（s） | Verify median（s） | Peak RSS（bytes） |
|---|---:|---|---:|---:|---:|---:|
| GELU | 512 | 0.557, 0.585, 0.561, 0.597, 0.589 | 0.585 | 0.028 | 0.009 | 551,272,448 |
| SiLU | 512 | 0.577, 0.564, 0.561, 0.608, 0.605 | 0.577 | 0.041 | 0.007 | 550,486,016 |
| GELU | 8192 | 2.405, 2.504, 2.451, 2.432, 2.429 | 2.432 | 0.022 | 0.007 | 552,337,408 |
| SiLU | 8192 | 2.477, 2.463, 2.468, 2.480, 2.495 | 2.477 | 0.012 | 0.007 | 535,511,040 |
| GELU | 32768 | 7.436, 7.387, 7.487, 7.468, 7.443 | 7.443 | 0.032 | 0.007 | 1,795,932,160 |
| SiLU | 32768 | 7.533, 7.418, 7.467, 7.481, 7.483 | 7.481 | 0.016 | 0.007 | 1,828,093,952 |

每組另有 1 次 cold run，因此共 36 次 proof measurements；36／36 verifier checks 通過。

資料來源：`results/matched_gpt2_llama_hermite/proof_cost/summary.json`

## 附錄 15｜第 15 頁的完整數據

> 對應主頁：第 15 頁。主頁使用跨 6 個 model／corpus cells 的最大漂移，以及 GELU／SiLU 中較慢 proving time 與較高 RSS。

### 各 model／corpus cell 的「relative ΔPPL／Top-1」

| 模型／Corpus | 512 | 8192 | 32768 |
|---|---:|---:|---:|
| GPT-2／WikiText-2 | −0.108636%／0.994034 | −0.000411%／1.000000 | −0.000032%／1.000000 |
| GPT-2／LAMBADA-1000 | −0.240693%／0.994000 | −0.000855%／1.000000 | −0.000049%／1.000000 |
| GPT-2／PTB-1000 | −0.139443%／0.990000 | −0.000216%／1.000000 | −0.000008%／1.000000 |
| LLaMA-2／WikiText-2 | +0.009903%／0.997254 | −0.000010%／1.000000 | −0.000008%／1.000000 |
| LLaMA-2／LAMBADA-1000 | −0.040973%／0.995000 | −0.000201%／1.000000 | −0.000023%／1.000000 |
| LLaMA-2／PTB-1000 | +0.063083%／0.997000 | +0.000313%／1.000000 | +0.000025%／1.000000 |

### Model quality 與 controlled fidelity

| Budget | 通過 cells | 最大 \|ΔPPL\| | 最大正向 ΔPPL | 最低 Top-1 | GELU total RMSE | SiLU total RMSE | Pareto |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 512 | 6／6 | 0.240693% | 0.063083% | 0.990000 | 2.328325×10⁻⁴ | 2.864969×10⁻⁴ | Non-dominated |
| 8192 | 6／6 | 0.000855% | 0.000313% | 1.000000 | 6.959004×10⁻⁷ | 1.132493×10⁻⁶ | Non-dominated |
| 32768 | 6／6 | 0.000049% | 0.000025% | 1.000000 | 3.993777×10⁻⁸ | 1.019891×10⁻⁷ | Non-dominated |

### Proof cost 與 LUT storage

| Budget | GELU／SiLU warm prove（s） | GELU／SiLU peak RSS（bytes） | GELU／SiLU LUT（bytes） |
|---:|---:|---:|---:|
| 512 | 0.585／0.577 | 551,272,448／550,486,016 | 53,652／53,820 |
| 8192 | 2.432／2.477 | 552,337,408／535,511,040 | 930,864／936,966 |
| 32768 | 7.443／7.481 | 1,795,932,160／1,828,093,952 | 3,919,485／3,953,043 |

資料來源：`results/matched_gpt2_llama_hermite/budget_frontier/summary.json`

所有附錄使用同一 protocol：
`76e421eadc01c98a17b618728f1af82f87fc3a0b4eee37c4dbf21355ece36605`
