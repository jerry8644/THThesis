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
| GELU → SiLU | approximation error 與 fixed-point（circuit 把小數轉成整數計算的方式）可能不同 |
| GPT-2 → LLaMA | 真實輸入分布與適合的 LUT domain 會改變 |
| 一般 MLP → SwiGLU | local error 可能被 up branch（和 SiLU output 相乘的另一條訊號）縮小或放大 |
| Activation → 完整模型 | activation error 小，不代表模型影響一定小 |

## 第 4 頁｜我們不是一次做完所有比較，而是沿著疑問往下追

### 實驗路線：先找差異，再追原因，最後判斷品質與成本

```text
相同 LUT 資源下比較 GELU／SiLU
→ 拆開函數近似與 circuit rounding
→ 放進受控 MLP，再放回各自的 pretrained model
→ 追蹤 SwiGLU 為什麼會縮小或放大 error
→ 比較 proof cost，綜合選擇 budget
```

- **前兩步使用相同條件**，隔離 GELU／SiLU 的 numerical difference
- **完整模型各自比較自己的 exact baseline**，避免直接排名 GPT-2 與 LLaMA 的 raw PPL
- 每個實驗都用前一個實驗留下的疑問，決定下一步要測什麼

## 第 5 頁｜第一個差異：相同 LUT 資源下，SiLU 的誤差較大

**為什麼做：**先不碰 GPT-2 或 LLaMA，確認 Hermite-LUT 換成 SiLU 後，在相同資源下是否仍有不同表現。

**怎麼測：**GELU 與 SiLU 使用相同 `[-128,128]`、測試點、三種 budget 與 circuit 整數化設定。RMSE 可先理解成「approximation output 平均差多少」。

| Budget | GELU total RMSE | SiLU total RMSE |
|---:|---:|---:|
| 512 | 2.33×10⁻⁴ | 2.86×10⁻⁴ |
| 8192 | 6.96×10⁻⁷ | 1.13×10⁻⁶ |
| 32768 | 3.99×10⁻⁸ | 1.02×10⁻⁷ |

**得到的答案：**Hermite-LUT 可以近似 SiLU，但三種 budget 下，SiLU 的 circuit 最終誤差都比較大。

**下一個疑問：**這代表 SiLU 函數比較難近似，還是 circuit 的整數化與 rounding 造成差距？

> 完整數據：附錄 5（對應本頁）。

## 第 6 頁｜差距不只來自函數：circuit rounding 讓排名反轉

**為什麼做：**第 5 頁的 total error 混合了「Hermite 函數近似」與「circuit 整數運算」，所以還不能把差距歸因於 SiLU 本身。

**怎麼測：**使用同一批輸入，先看純浮點 cubic interpolation，再加入 circuit 真正使用的 fixed-point（整數化、除法與 rounding）。

| Budget 512 | GELU RMSE | SiLU RMSE | 較低者 |
|---|---:|---:|---|
| 只看浮點函數近似 | 1.13×10⁻⁵ | 3.70×10⁻⁶ | SiLU |
| 加入 circuit 整數運算 | 2.33×10⁻⁴ | 2.86×10⁻⁴ | GELU |

**得到的答案：**只看函數近似時是 SiLU 較低；加入 circuit 運算後卻變成 GELU 較低，而且三種 budget 都有相同反轉。

**下一個疑問：**這種函數層的誤差排名，放進 MLP 後還會保留嗎？

> 完整數據：附錄 6（對應本頁）。

## 第 7 頁｜放進 MLP 後，函數層的排名不一定保留

**為什麼做：**Activation output 不會直接成為模型答案，它還會經過 MLP。第 6 頁的 function RMSE 不一定能代表後續 block output。

**怎麼測：**把 GELU 與 SiLU 放進相同 input scale、matched dimensions 與相同 weight treatment 的受控 MLP，重複 30 個 seeds。Relative L2 是「相對於原輸出尺度的整體誤差」。

| Budget 512 | GELU | SiLU | 較低者 |
|---|---:|---:|---|
| 函數層 total RMSE | 2.33×10⁻⁴ | 2.86×10⁻⁴ | GELU |
| MLP output relative L2 | 9.16×10⁻⁴ | 6.97×10⁻⁴ | SiLU |

**得到的答案：**Budget 512 在函數層是 GELU 較低，到了 MLP output 卻是 SiLU 較低；單一 local metric 不能直接預測 block effect。

**下一個疑問：**既然 local 與 MLP 指標可能給出不同排名，真正放回 pretrained model 後，品質會不會退化？

> 完整數據：附錄 7（對應本頁）。

## 第 8 頁｜放回 pretrained model 後，兩條路徑都沒有超過退化門檻

**為什麼做：**前面只量到函數與 MLP error；最後仍要確認 Hermite replacement 會不會改壞模型輸出。

**怎麼測：**以 GPT-2 的 exact GELU path 與 LLaMA-2 的 Native SwiGLU Baseline（原模型）為起點，建立只更換 activation 的 Hermite-LUT Patched Model，並做 All-Layer Hermite Intervention（每一層都換）。三個 corpora、三種 budgets，都和各自 baseline 成對比較。

```text
Model-Quality Non-Degradation Gate（模型品質不退化門檻）
相對 PPL 增加不超過 0.1%
而且 Top-1 agreement 至少 0.99
```

Top-1 agreement 是「兩條路徑預測的第一名 token 相同的比例」。

| Budget | GPT-2／GELU | LLaMA-2／SiLU／SwiGLU |
|---:|:---:|:---:|
| 512 | 3／3 corpora 通過 | 3／3 corpora 通過 |
| 8192 | 3／3 corpora 通過 | 3／3 corpora 通過 |
| 32768 | 3／3 corpora 通過 | 3／3 corpora 通過 |

**得到的答案：**最小的 budget 512 已讓 18 個 model／corpus／budget cells 全部通過；目前證據支持 Hermite-LUT 可以移植到 SiLU／SwiGLU。

**下一個疑問：**全部通過只代表「沒有明顯退化」，不同 corpus 的變化方向也會一樣嗎？

> 負的 ΔPPL 只代表變化方向，不解讀成 Hermite-LUT 改善了 pretrained model。完整數據見附錄 8。

## 第 9 頁｜都通過不代表反應相同：LLaMA 的 ΔPPL 會隨 corpus 變號

**為什麼做：**第 8 頁只回答有沒有超過門檻；我們還想知道同一個 approximation 在不同資料上是否呈現一致方向。

**怎麼測：**逐一保留 model × corpus × budget 的 paired ΔPPL，並用 bootstrap（重複抽樣）檢查方向；另外測 activation error 與 token loss change 的順序關聯。

| Budget 512 | GPT-2／GELU | LLaMA-2／SiLU／SwiGLU |
|---|---:|---:|
| WikiText-2 | −0.1086% | +0.0099% |
| LAMBADA-1000 | −0.2407% | −0.0410% |
| PTB-1000 | −0.1394% | +0.0631% |

**得到的答案：**LLaMA 在三個 corpus 出現不同方向；而 activation error 與 loss change 的關聯只有約 `−0.088` 到 `+0.080`，接近沒有穩定關係。

**下一個疑問：**如果 activation error 大小不足以解釋 model behavior，error 在模型內部是怎麼被傳遞的？

> 這是 corpus-conditioned observation，不是 activation 的因果結論。完整數據見附錄 9。

## 第 10 頁｜要解釋模型反應，必須看 error 在模型裡怎麼傳

**為什麼做：**第 9 頁顯示 local activation error 無法單獨解釋 ΔPPL，所以改看 error 經過 MLP 後如何到達 logits。

**怎麼測：**在同一次 model evaluation 中量三個位置：activation output、MLP output、final logits（模型最後的預測分數）。Normalized propagation gain 是「下游相對誤差 ÷ local 相對誤差」，表示 error 傳到下游後的相對倍率。

| 模型路徑 | MLP／local gain | Logits／local gain |
|---|---:|---:|
| GPT-2／GELU | 1.02×–1.64× | 0.82×–3.12× |
| LLaMA-2／SiLU／SwiGLU | 1.62×–4.59× | 1.98×–5.41× |

**得到的答案：**這批資料中，LLaMA／SwiGLU 路徑的相對倍率較高；這只告訴我們兩條 model paths 的傳遞結果不同，原因仍可能包含 model、tokenizer、SwiGLU、projection scale、layer structure 或分母大小。

**下一個疑問：**SwiGLU 和一般 GELU MLP 最直接的結構差異，是 SiLU output 還要乘上 up branch；這個乘法扮演什麼角色？

> 這是路徑比較，不是 architecture 的因果結論；Normalized Propagation Gain 高也不代表 absolute logits error 較差。完整數據見附錄 10。

## 第 11 頁｜SwiGLU 的乘法，在目前真實 traces 中會先縮小 SiLU error

**為什麼做：**第 10 頁指出 architecture 可能影響 propagation；SwiGLU 新增的 up branch 是最直接、可以單獨驗證的機制。

**怎麼測：**使用 Gated Error-Scaling Identity（gating 的誤差乘法關係）。Exact 與 Hermite 路徑共用同一個 up value，因此逐元素：

```text
SwiGLU product error
= SiLU local error × up-branch value
```

我們擷取三個 corpora、三種 budgets、每個 corpus 8 samples × 32 layers 的真實 LLaMA traces。

| Corpus（三 budgets pooled） | Product-to-local RMSE |
|---|---:|
| LAMBADA-1000 | 0.462× |
| PTB-1000 | 0.427× |
| WikiText-2 | 0.447× |
| 三語料 pooled | 0.445× |

**得到的答案：**目前 traces 中，SwiGLU Product Error 的整體 RMSE 約為 SiLU Local Error RMSE 的 `44.5%`；但三個 corpus 比例不同，這還不是固定機制。

**下一個疑問：**如果主動改變 up values，同一批 local error 仍然一定會被縮小嗎？

> 完整 corpus × budget 數據：附錄 11。

## 第 12 頁｜只改 up branch，同一批 error 就能從縮小變成放大

**為什麼做：**第 11 頁只看到真實資料中的結果，還不能判斷 `0.445×` 是 SwiGLU 的固定折扣，還是目前 up distribution 造成的。

**怎麼測：**固定 local error 不變，只改 up values：調整大小、打亂位置，或讓大 error 對齊大／小 up values。

| Up-branch condition | Product-to-local RMSE |
|---|---:|
| 真實 pooled trace | 0.445× |
| 打亂 up values | 0.454× |
| 大 error 對齊大 up values | 1.376× |
| 大 error 對齊小 up values | 0.028× |
| 所有 up values 放大 4 倍 | 1.781× |

**得到的答案：**SwiGLU Product Error 的整體 RMSE 可以小於，也可以大於 SiLU Local Error RMSE；關鍵是 up-value 的大小，以及大 error 是否對齊大 up values。

**下一個疑問：**這個結論來自 LLaMA traces；換成完全受控的 MLP 組合後，gating effect 的方向仍然不固定嗎？

> 完整 intervention × corpus × budget 數據：附錄 12。

## 第 13 頁｜受控四種 MLP 也找不到固定的 gating 方向

**為什麼做：**第 12 頁驗證了 up branch 的作用，但仍來自一個 pretrained model；我們需要把 activation 與 gating 分開控制。

**怎麼測：**做 factorial experiment（用四種受控組合拆開 activation 與 gating effect），比較：

```text
GELU MLP        SiLU MLP
GEGLU           SwiGLU
```

再跨兩種 matching 方法、三種 input scales、三種 budgets 與 30 個 paired seeds。Interaction 可理解成「加入 gating 後，SiLU 的額外變化是否和 GELU 不同」。

| Parameter-matched、1× input | Interaction | 95% CI（不確定範圍） |
|---:|---:|---:|
| Budget 512 | +7.34×10⁻⁷ | 跨過 0 |
| Budget 8192 | +6.07×10⁻⁹ | 大於 0 |
| Budget 32768 | −4.48×10⁻⁹ | 小於 0 |

**得到的答案：**Interaction 會隨 budget、input scale 與 matching design 改變方向，因此不能建立「gating 一定抑制」或「一定放大」的通則。

**下一個問題線：**品質與 mechanism 已確認；接下來要回答實務問題——移植到 SiLU 會不會讓 proof 更昂貴？

> 18 組完整 interaction 與信賴區間：附錄 13。

## 第 14 頁｜品質確認後的實務問題：SiLU proof 會不會更貴？

**為什麼做：**Hermite-LUT 能移植且品質通過，還要確認更換 activation 是否額外增加 proving cost。

**怎麼測：**GELU 與 SiLU 使用相同 input、`[-128,128]`、fixed-point scales、budgets、packed4 layout、circuit size 與 runtime protocol；只更換 activation-specific LUT 與 witness。每組排除首次啟動後量 5 次，取中位數。

| Budget | GELU | SiLU | SiLU 相對差異 |
|---:|---:|---:|---:|
| 512 | 0.585 s | 0.577 s | −1.37% |
| 8192 | 2.432 s | 2.477 s | +1.85% |
| 32768 | 7.443 s | 7.481 s | +0.51% |

**得到的答案：**同 budget 的 GELU／SiLU 差異只有約 `0.5%–1.9%`，方向也不固定；相較之下，budget 才是 proving time 與 memory 的主要來源。

**下一個疑問：**既然三種 budget 都通過品質門檻，但成本不同，實際上該怎麼選？

> 這裡只比較 standalone activation proof，不包含 SwiGLU、MLP 或 full-model proof。完整數據見附錄 14。

## 第 15 頁｜三種 budget 都能用，選擇取決於成本與 fidelity

**為什麼做：**第 8 頁顯示三種 budget 全部通過；第 14 頁又顯示成本主要由 budget 決定，所以最後要把品質、誤差與成本放在一起。

**怎麼測：**每個 budget 使用六個 model／corpus cells 中最大的 `|ΔPPL|`，再搭配較慢的 GELU／SiLU proving time 與較高 memory。

| Budget | 最大 \|ΔPPL\| | 較慢的 proving time | 最高記憶體 | 適合的情境 |
|---:|---:|---:|---:|---|
| 512 | 0.2407% | 0.585 s | 0.55 GB | 成本敏感、已通過 gate |
| 8192 | 0.000855% | 2.477 s | 0.55 GB | 中間成本、漂移接近零 |
| 32768 | 0.000049% | 7.481 s | 1.83 GB | 追求最接近 exact 的數值結果 |

**得到的答案：**沒有一個 budget 能同時在成本與精度上完全取代另外兩個。增加 budget 的價值是降低 numerical drift，不是把結果從失敗變成通過。

**決策：**依研究需求選擇，不宣稱存在所有情境都最好的 universal winner。

> 各 model／corpus 數據與完整成本：附錄 15。

## 第 16 頁｜這條實驗鏈回答了五個層次的疑問

| 我們原本不知道什麼 | 實驗給出的答案 |
|---|---|
| Hermite-LUT 能否換到 SiLU？ | 能；三種 budget 的 model-quality cells 全部通過 |
| GELU／SiLU 誤差差在哪裡？ | Fixed-point design 會放大甚至反轉函數層排名 |
| Local error 能否直接預測模型？ | 不能；MLP output、model path 與 corpus 呈現不同結果 |
| SwiGLU 是否固定抑制 error？ | 不是；up scale 與 error alignment 可造成縮小或放大 |
| 移植是否增加 proof cost？ | Matched standalone activation proof 的 activation 差異小，主要成本來自 budget |

**整體判斷：**Hermite-LUT 的 transferability 得到支持，但 numerical design 與 error propagation 不能直接從 GELU 原樣搬到 SiLU／SwiGLU。

## 第 17 頁｜現在值得往下追的，是前面仍未解開的三個問題

1. **Numerical design：**SiLU total error 主要受 fixed-point 影響；是否先調整 scale／rounding，再增加 LUT budget？

2. **Corpus direction：**Activation error 大小無法解釋 ΔPPL 正負；哪些 tokens、layers 與資料分布真正決定方向？

3. **SwiGLU mechanism：**Pooled intervention 已證明 up branch 可縮小或放大；真實模型中哪些 layers 會讓大 error 對齊大 up values？

後續再用新的 activation／gated architecture，檢查目前結論是否超出 GELU 與 SiLU 這兩個案例。

## 第 18 頁｜這次的結論不是「SiLU 也能跑」，而是移植邊界已經更清楚

- **品質：**Hermite-LUT 換到 SiLU／SwiGLU 後，仍通過目前的 non-degradation gate
- **差異來源：**GELU／SiLU 的結果會隨 fixed-point design、downstream path 與 corpus 改變
- **新機制：**SwiGLU 的 up branch 不是固定折扣，而是依 scale 與 alignment 決定縮小或放大
- **成本：**Matched standalone activation proof 中沒有主要 activation overhead；這個結論不包含 SwiGLU、MLP 或 full-model proof

**下一階段核心：**從「方法能否移植」進一步找出「哪些 numerical 與 architecture 條件決定移植後的表現」。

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
