# SiLU Hermite-LUT 最終成果簡報壓力測試

## 簡報要回答的核心問題

Hermite-LUT 從 GPT-2／GELU 移植到 LLaMA-2／SiLU／SwiGLU 後，是否仍能：

1. 維持模型品質不退化；
2. 解釋新的誤差傳遞機制；
3. 保持相近的 standalone activation proof 成本。

主張是「transferability 得到目前證據支持」，不是 SiLU 優於 GELU，也不是
SwiGLU 一定抑制誤差。

## 對簡報論述的壓力測試

### 如果只說所有 budget 都通過，老師會追問什麼？

- 512、8,192、32,768 在 GPT-2 與 LLaMA-2 都是 3/3 corpora 通過。
- 這只代表三種 budget 都符合 non-degradation gate，不代表三者成本與精度
  相同。
- 簡報需要另外說明：512 是最小穩定選項、32,768 是最高 fidelity 選項，
  8,192 則是中間的成本／精度折衷；三者都是 Pareto non-dominated。

### 如果只報 proof 秒數，秒數代表什麼？

- 單一秒數沒有比較基準，不能顯示 Hermite-LUT 移植到 SiLU 的效果。
- 每個 budget 必須同時呈現 matched GELU 與 SiLU warm prove median。
- 最終數據顯示同 budget 的 activation 差異很小；budget 增加才是主要成本
  來源。

### `0.427×` 能不能代表 SwiGLU 的固定誤差折扣？

不能。`0.427×` 只來自 PTB trace。最終三語料結果是：

- LAMBADA：`0.4619×`
- PTB：`0.4270×`
- WikiText-2：`0.4469×`
- pooled：`0.4453×`

而且 pooled trace 在 4× up scale 時會變成 `1.7812×`，證明它可由抑制轉為
放大。簡報必須把「觀察到的比例」與「固定機制」分開。

### negative ΔPPL 能不能說模型變好了？

不能。non-degradation gate 是單邊判定：

```text
relative ΔPPL ≤ +0.1%
Top-1 agreement ≥ 0.99
```

負 ΔPPL 可以通過，但只保留變化方向，不宣稱 approximation 改善 pretrained
model。

### normalized propagation gain 大，能不能說模型誤差更大？

不能。當 local error 變得很小，分母縮小也會讓 gain 上升。簡報只能說本次
LLaMA／SwiGLU 路徑的 normalized gain 較高，不能直接推論 absolute logits
error 較差。

### activation error 能不能單獨解釋 corpus 的 ΔPPL 方向？

目前不能。18 個 model × corpus × budget groups 中：

- absolute activation error 與 ΔNLL 的 Spearman 約為 `−0.039` 到 `+0.080`
- signed activation error 與 ΔNLL 的 Spearman 約為 `−0.088` 到 `+0.078`

相關性都很小，適合成為下一步研究問題，而不是因果結論。

## 簡報更新決策

1. 保留前段「為什麼選 SiLU、為什麼可移植、怎麼公平比較」的短版說明。
2. 保留 model-quality gate 作為最主要成果。
3. 將 up-branch 觀察改成三語料與 pooled 結果，避免用 PTB 代表全部。
4. 將 sensitivity 與 proof cost 改成最終 audited values。
5. 在 factorial 頁補上六種 numerical regimes 的穩健性摘要。
6. 新增一頁 budget 選擇，讓會議可以討論 512／8,192／32,768 的研究用途。
7. 每頁只保留一個訊息、少量表格與可討論問題；完整精確值留在附錄。

## 文件邊界

- 不新增研究背景頁。
- 不重述 GELU-only 的既有發現。
- 不把不同模型的 raw PPL、raw RMSE 或 raw logits error直接排名。
- 不加入尚未完成或無法由 final bundle 重建的數據。
- 不新增 ADR：簡報敘事是可逆的溝通決策，不符合 ADR 的不可逆性門檻。
- 不修改 glossary：本次使用的 canonical terms 已存在於 `CONTEXT.md`。
