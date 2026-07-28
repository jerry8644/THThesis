# Hermite LUT 用於 SiLU 的實驗結果報告

日期：2026-07-28

實驗：LLaMA-2-7B / WikiText-2 / SiLU / Hermite LUT / Halo2 packed4

## 一句話結論

在本次選出的 176,128 個真實 LLaMA-2 pre-SiLU 數值上，Hermite LUT
計算結果和直接計算 SiLU 的結果非常接近：最差的一筆只差
`0.000000466`。同一批資料也通過 Halo2 MockProver、真實 proof
以及獨立 verifier。

因此，本次實驗支持以下結論：

> Hermite LUT 可以在這批真實 LLaMA-2 activation 上，以非常小的數值
> 誤差近似 SiLU，並且可以正確放進目前的 Halo2 packed4 電路中完成證明。

但這不是「整個 LLaMA-2 的模型效果沒有下降」的證明。要回答模型準確率
或 perplexity 是否改變，還需要另一個 end-to-end 模型評估。

## 這個實驗到底在測什麼？

LLaMA-2 的 MLP 使用 SiLU activation：

```text
SiLU(x) = x × sigmoid(x)
```

一般程式可以直接計算 sigmoid，但在 zero-knowledge circuit 裡直接處理
指數函數非常昂貴。因此，這個專案使用查表與三次 Hermite interpolation
來近似 SiLU。

白話來說：

1. 先在 `[-128, 128]` 放置 32,768 個很密的參考區間。
2. 每個區間記錄 SiLU 在左右端點的數值與斜率。
3. 當輸入落在兩個端點之間時，用一條三次曲線推算結果。
4. 將推算結果和直接計算的 SiLU 結果比較。
5. 再確認 Halo2 circuit 接受相同的輸入、輸出與 witness。

這份報告中的「誤差」就是：

```text
|直接計算的 SiLU 結果 − Hermite LUT 電路模擬結果|
```

數字越接近 0，代表 Hermite LUT 越接近原始 SiLU。

## 實驗資料從哪裡來？

資料不是人工隨便產生的數字，而是 LLaMA-2-7B 實際執行 WikiText-2
時，在每一層 MLP 的 `gate_proj` 後、進入 SiLU 前取得的數值。

完整掃描範圍：

| 項目 | 數量 |
|---|---:|
| WikiText-2 有效文字樣本 | 2,891 |
| LLaMA-2 layers | 32 |
| 掃描的 sample/layer 組合 | 92,512 |
| 每個樣本最多 token 數 | 16 |
| 全部掃描觀察到的最小值 | -64.121925 |
| 全部掃描觀察到的最大值 | 41.714790 |

完整掃描的用途有兩個：

- 確認 LUT 的輸入範圍必須容納實際模型數值；
- 找出單一 tensor 中數值跨度最大的案例，作為後續實驗輸入。

最後選中的是：

| 項目 | 結果 |
|---|---:|
| WikiText-2 filtered sample index | 1490 |
| LLaMA layer | 30 |
| 原始 tensor shape | `[1, 16, 11008]` |
| 實際評估數值數量 | 176,128 |
| 此 tensor 最小值 | -64.121925 |
| 此 tensor 最大值 | 31.049057 |

需要特別注意：92,512 個 sample/layer 組合全部都有做 min/max
掃描，但六項近似誤差是針對最後選中的 176,128 個數值計算，而不是把
所有 layer 的所有 activation 全部存下來計算。

## Hermite LUT 使用什麼設定？

| 設定 | 數值 | 白話解釋 |
|---|---:|---|
| activation | SiLU | 要近似的原始函數 |
| input range | `[-128, 128]` | LUT 可以接受的輸入範圍 |
| LUT rows | 32,768 | 參考區間數量 |
| step size | 0.0078125 | 相鄰參考點的距離 |
| interpolation | cubic Hermite | 使用端點數值與斜率畫三次曲線 |
| circuit layout | packed4 | 每一個 circuit row 處理四筆 witness |

實際掃描到的數值範圍是 `[-64.121925, 41.714790]`，因此全部落在
`[-128, 128]` 的 LUT 範圍內，不需要截斷或把超出範圍的值硬塞回來。

## 最重要的誤差結果

| 指標 | 實際結果 | 人類可讀解釋 |
|---|---:|---|
| 平均絕對誤差 | 0.000000122511 | 平均每筆約差八百萬分之一 |
| 中位數絕對誤差 | 0.000000112508 | 一半資料的誤差低於此數值 |
| P95 絕對誤差 | 0.000000270675 | 95% 的資料誤差不超過此數值 |
| P99 絕對誤差 | 0.000000322915 | 99% 的資料誤差不超過此數值 |
| 最大絕對誤差 | 0.000000466037 | 176,128 筆中最差的一筆 |
| RMSE | 0.000000147122 | 對較大誤差較敏感的整體指標 |

### 怎麼理解最大誤差？

最大誤差 `0.000000466037` 小於百萬分之一。

例如，假設直接 SiLU 的結果是 `1.000000000`，相同量級的最差誤差
會讓近似結果落在大約：

```text
0.999999534 到 1.000000466
```

這只是用來理解數量級，不代表最大誤差實際發生在輸出等於 1 的位置。
靠近 0 時，相對百分比也會失去意義，所以本實驗採用絕對誤差，而不是
用相對誤差宣稱改善比例。

專案另外設置了一個 `0.01` 的 engineering guard。實測最大誤差約比
這個門檻小 21,457 倍，因此 guard 通過。不過 `0.01` 只是工程上的
防呆界線，不是論文文獻所建立的 accuracy threshold，不能把它寫成
「學術標準」。

## Zero-knowledge circuit 的結果

誤差小只表示數值近似得好，還需要確認電路真的接受這些數值與 witness。

本次 circuit 結果：

| 項目 | 結果 |
|---|---:|
| 原始 witness 數量 | 176,128 |
| packed witness rows | 44,032 |
| circuit `k` | 16 |
| 可用 rows | 65,536 |
| MockProver | 通過 |
| 真實 proof | 成功產生 |
| prover 內部 sanity verification | 通過 |
| 獨立 verifier | 通過 |
| proof 大小 | 11,680 bytes |
| proof generation | 10.617 秒 |
| 獨立 verification | 0.141 秒 |

這代表：

- witness 滿足目前設計的 Hermite、range 與 packed4 constraints；
- proof 不只是產生檔案，prover 自己有成功驗證；
- 另一個獨立執行的 verifier 重新讀取 proof、verification key 和
  public instances 後也成功驗證。

這不代表：

- Hermite LUT 和原始 SiLU 在所有可能實數上完全相等；
- LLaMA-2 替換 activation 後的 perplexity 一定不變；
- 下游問答、分類或生成品質已經驗證；
- 目前的 proof time 已經和其他 zkML 方法完成公平效能比較。

## 最終判讀

### 可以做出的結論

1. LUT domain 足以包含這次完整 WikiText-2 掃描觀察到的 pre-SiLU
   數值。
2. 在選中的 176,128 個真實 LLaMA-2 activation 上，Hermite LUT
   對 SiLU 的最大絕對誤差低於 `4.67 × 10⁻⁷`。
3. 不只是平均誤差很小，P99 與最差案例的誤差也很小。
4. 同一份 witness 通過 packed4 MockProver。
5. 真實 proof 成功產生，並由另一個 verifier process 驗證成功。
6. 因此，將 Hermite SiLU approximation 接到現有 Halo2 activation
   circuit，在工程上是可行的。

### 目前不能做出的結論

1. 不能直接說「LLaMA-2 準確率完全沒有下降」。
2. 不能直接說「整個模型的輸出和原模型完全相同」。
3. 不能把這次選中的單一 tensor 當成所有模型、資料集與 sequence
   length 的完整代表。
4. 不能用 `0.01` engineering guard 取代論文需要的 baseline 或
   statistical evaluation。

## 如果論文要回答模型效果，下一步要補什麼？

建議增加一個 end-to-end 對照實驗：

1. 用原始 LLaMA-2 SiLU 跑 WikiText-2，記錄 perplexity。
2. 用相同輸入，把 SiLU 替換成 Hermite LUT 模擬結果。
3. 再跑一次 perplexity。
4. 報告兩者的絕對差與相對差。
5. 最好再加入不同 sequence length、不同 layer 與多個樣本的
   activation error distribution。

完成這一步後，才能把目前的「activation-level 數值非常接近」進一步
連接到「model-level 效果是否維持」。

## 可直接放進論文的保守描述

> 本研究以 LLaMA-2-7B 在 WikiText-2 test split 上產生的原生
> pre-SiLU activation 進行評估。首先掃描 2,891 個有效文字樣本與
> 32 個 transformer layers，共取得 92,512 組 sample-layer
> 統計，觀察到的全域輸入範圍為 -64.121925 至 41.714790。依此選用
> `[-128, 128]` 的對稱查表範圍，並以 32,768 個區間建立 cubic
> Hermite SiLU LUT。針對數值跨度最大的單一 activation tensor
> （176,128 個數值），近似結果的平均絕對誤差為
> `1.2251 × 10⁻⁷`，P99 絕對誤差為 `3.2291 × 10⁻⁷`，最大絕對
> 誤差為 `4.6604 × 10⁻⁷`。相同 witness 通過 Halo2 packed4
> MockProver，並成功產生及獨立驗證 production proof。此結果顯示
> Hermite LUT 在本次 activation-level 實驗中能以極小數值誤差近似
> SiLU；然而，本結果不等同於完整語言模型 perplexity 或下游任務
> 準確率已獲驗證。

## 原始結果檔案

如果需要核對報告中的數字：

- `canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/approximation_metadata.json`
  — 六項誤差指標。
- `canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/run_summary.json`
  — 完整實驗、circuit、proof 與 verification 摘要。
- `canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/input.metadata.json`
  — 被選中 tensor 的來源、shape、layer 與 replay 結果。
- `canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/config.macos.json`
  — LUT domain、budget、fixed-point scale 與 packed4 設定。
- `canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/mock_prover_metadata.json`
  — MockProver 與 circuit row 使用結果。
