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

## 第 6 頁｜觀察二：加入 fixed-point 後，誤差排名反轉

### Budget 512 的例子

| 計算階段 | GELU RMSE | SiLU RMSE | 較低者 |
|---|---:|---:|---|
| 浮點 Hermite interpolation | 1.13×10⁻⁵ | 3.70×10⁻⁶ | SiLU |
| Circuit-faithful total error | 2.33×10⁻⁴ | 2.86×10⁻⁴ | GELU |

只看 cubic interpolation 時，SiLU 的誤差較低；加入 circuit 使用的量化與 rounding 後，結果反而變成 GELU 較低。

**實驗解讀：**目前看到的 GELU／SiLU 差距，可能主要受 fixed-point scale 與 rounding 影響，不宜只歸因於 activation function。

**下一步假設：**針對 SiLU 個別調整 scale／rounding，可能比單純增加 budget 更有效。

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

**這是觀察，不是因果結論：**模型、tokenizer、架構與 activation 同時不同。

**值得追問：**哪些 token 或 activation pattern 讓 LLaMA 的變化方向隨 corpus 改變？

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

## 第 11 頁｜觀察七：真實 SwiGLU trace 中，local error 被縮小

### SiLU local error 進入 SwiGLU 後

```text
SwiGLU product error
= SiLU local error × up-branch value
```

在目前擷取的真實 LLaMA trace 中：

```text
product RMSE／local RMSE = 0.427×
```

也就是說，這批資料上的 product error 約為 local error 的 42.7%。

**但這只是 observed behavior：**它反映目前資料中 up values 的大小與對齊方式，不是 SwiGLU 固有的誤差折扣。

## 第 12 頁｜觀察八：改變 up branch，SwiGLU 可抑制也可放大

### Product／local RMSE sensitivity

| Up-branch condition | Ratio |
|---|---:|
| 真實 LLaMA trace | 0.427× |
| Shuffle | 0.447× |
| 誤差對齊大 up values | 1.345× |
| 誤差對齊小 up values | 0.027× |
| Up branch 放大 4 倍 | 1.708× |

- 同一批 local error，只改變 up branch，就能從強烈抑制變成放大
- SwiGLU 的效果同時取決於 up-value scale 與 error alignment

**研究方向：**除了量 activation error，也要量每層的 up distribution，以及大誤差是否剛好對齊大 up values。

## 第 13 頁｜觀察九：Activation × gating interaction 不是固定方向

### Parameter-matched、1× input 的 factorial observation

| Budget | Mean interaction | 95% CI | 目前讀法 |
|---:|---:|---:|---|
| 512 | +7.34×10⁻⁷ | 跨過 0 | 無法確認非零 effect |
| 8192 | +6.07×10⁻⁹ | 大於 0 | 很小的正向 effect |
| 32768 | −4.48×10⁻⁹ | 小於 0 | 很小的反向 effect |

- interaction point estimate 會隨 numerical regime 改變符號
- effect size 很小，而且 budget 512 的區間跨過 0
- 因此不能建立「SwiGLU 一定抑制」或「一定放大」的通則

**值得追問：**這個 sign change 是穩定機制，還是 scale、seed 與 normalization 造成的數值現象？

## 第 14 頁｜觀察十：移植到 SiLU 沒有帶來主要 proof overhead

### Matched production proving time

| Budget | GELU | SiLU | SiLU 相對差異 |
|---:|---:|---:|---:|
| 512 | 0.615 s | 0.651 s | +5.85% |
| 8192 | 2.819 s | 2.918 s | +3.51% |
| 32768 | 8.244 s | 8.687 s | +5.37% |

- 同 budget 下，SiLU 比 GELU 慢約 `3.5%–5.9%`
- 相較之下，budget 8192 → 32768 讓較慢一側的時間變成 `2.98×`
- peak memory 也從約 `0.55 GB` 增至 `1.81 GB`

**比較結論：**activation identity 只有小幅成本差異，budget 才是目前主要的 proof-cost 變因。

## 第 15 頁｜把目前觀察放在一起

### 可移植的部分，和需要重新研究的部分

| 面向 | 目前觀察 |
|---|---|
| Model quality | GELU 與 SiLU／SwiGLU 的三種 budget 都通過 gate |
| Controlled error | 相同 fixed-point 條件下，SiLU total RMSE 較高 |
| Quantization | 浮點與 fixed-point 的 GELU／SiLU 排名會反轉 |
| Metric | Absolute function RMSE 與 MLP relative L2 的排名不同 |
| Error propagation | SwiGLU 會依 up scale 與 alignment 抑制或放大 |
| Proof cost | GELU／SiLU 差異小，主要由 budget 決定 |

**整體判斷：**Hermite-LUT 的 transferability 得到支持，但最佳 numerical design 與誤差傳遞模型不能直接從 GELU 搬到 SiLU／SwiGLU。

## 第 16 頁｜下一步研究：會議上需要決定什麼？

### 建議優先討論的五個問題

1. **SiLU-specific quantization：**是否先搜尋更合適的 scale／rounding，再增加 LUT budget？

2. **Corpus-conditioned behavior：**是否追蹤不同 corpus 的 token、layer 與 activation distribution，解釋 signed ΔPPL 方向？

3. **SwiGLU error alignment：**是否做 layer-wise 分析，找出 local error 與大 up values 對齊的位置？

4. **Metric-to-quality prediction：**Absolute RMSE、relative L2、KL 與 Top-1，哪個最能預測模型退化？

5. **Transferability boundary：**下一個 activation／gated architecture 要選哪一個，才能驗證這不是 GELU 與 SiLU 的特例？

## 第 17 頁｜這次可以帶走的結論

### 移植成功，但新的研究問題比「能不能跑」更重要

- Hermite-LUT 在 SiLU／SwiGLU 上仍通過目前的模型品質門檻
- GELU 與 SiLU 的差異會被 fixed-point 設計與評估指標放大或反轉
- SwiGLU 的誤差傳遞不是固定方向，而是由資料與 up branch 共同決定
- proof cost 對 activation 不敏感，但精度設計不能直接照搬 GELU

**下一階段核心：**找出哪些 activation-specific 與 architecture-specific 因素，真正決定 Hermite-LUT 的誤差與模型影響。

## 附錄 A｜各模型的 ΔPPL／Top-1

### 每格為「relative ΔPPL／Top-1」

| 模型／Corpus | 512 | 8192 | 32768 |
|---|---:|---:|---:|
| GPT-2／WikiText-2 | −0.108636%／0.994034 | −0.000411%／1.000000 | −0.000032%／1.000000 |
| GPT-2／LAMBADA-1000 | −0.240693%／0.994000 | −0.000855%／1.000000 | −0.000049%／1.000000 |
| GPT-2／PTB-1000 | −0.139443%／0.990000 | −0.000216%／1.000000 | −0.000008%／1.000000 |
| LLaMA-2／WikiText-2 | +0.009903%／0.997254 | −0.000010%／1.000000 | −0.000008%／1.000000 |
| LLaMA-2／LAMBADA-1000 | −0.040973%／0.995000 | −0.000201%／1.000000 | −0.000023%／1.000000 |
| LLaMA-2／PTB-1000 | +0.063083%／0.997000 | +0.000313%／1.000000 | +0.000025%／1.000000 |

> 所有 cells 都依 signed non-degradation gate 通過；負 ΔPPL 不解讀為模型改善。

## 附錄 B｜Factorial interaction 的完整區間

| Budget | Mean interaction | 95% CI |
|---:|---:|---:|
| 512 | +7.3355×10⁻⁷ | [−5.9473×10⁻⁷, +2.0329×10⁻⁶] |
| 8192 | +6.0713×10⁻⁹ | [+2.9962×10⁻¹⁰, +1.2315×10⁻⁸] |
| 32768 | −4.4773×10⁻⁹ | [−5.0530×10⁻⁹, −3.9123×10⁻⁹] |

這些結果只描述目前 protocol 下的 interaction effect，不代表所有模型、資料與 numerical setting 都會出現相同方向。
