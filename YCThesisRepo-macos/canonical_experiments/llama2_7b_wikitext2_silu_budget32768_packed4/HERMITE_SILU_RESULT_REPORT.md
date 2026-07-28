# Hermite LUT 近似 SiLU：人類可讀結果報告

## 一句話結論

在這次實驗使用的真實 LLaMA-2-7B activation 數值上，Hermite LUT 對 SiLU 的近似誤差非常小：最大的絕對誤差約為 **0.000000466**。這表示目前的 LUT 已經能非常接近原本的 SiLU 計算；同一批資料也成功通過 Halo2 的 MockProver、真實 proof 以及獨立 verifier。

這個結論只針對「SiLU 這個 activation 的近似」，不是完整 LLaMA 模型的 perplexity 或下游任務準確率。

## 1. 這個實驗想回答什麼？

LLaMA 模型裡的 SiLU 通常直接用浮點數計算。但在零知識 proof 電路中，直接計算 SiLU 很昂貴，所以我們把它改成一張查表（Look-Up Table，簡稱 LUT）。

可以把它想成：

```text
原本：輸入 x → 用公式計算 SiLU(x)
現在：輸入 x → 找到附近的 LUT 區間 → 用 Hermite 曲線估算 SiLU(x)
```

Hermite interpolation 不只是連接兩個點；它同時使用端點的函數值與斜率，因此可以讓曲線更平滑、更貼近真正的 SiLU。

本實驗的目標是確認兩件事：

1. Hermite LUT 的數值誤差是否足夠小。
2. 這些查表結果是否真的能放進 Halo2 circuit 並產生 proof。

## 2. 使用了什麼資料？

資料不是人工製造的小數字，而是從實際的 LLaMA-2-7B 模型中擷取的 SiLU 前輸入（`mlp.gate_proj` output）。

```text
模型：                 meta-llama/Llama-2-7b-hf
資料集：               WikiText-2 raw test split
有效文字樣本：         2,891
掃描層數：             32 層
掃描記錄：             92,512 筆（2,891 × 32）
每個樣本最多 token：   16
數值格式：             FP32
```

從全部記錄中，實驗選出變化範圍最大的那個 activation tensor 作為壓力測試資料：

```text
模型 layer：           30
原始 tensor shape：    [1, 16, 11008]
測試數值數量：         176,128
輸入最小值：           -64.1219253540039
輸入最大值：            31.049057006835938
```

因為全體掃描曾出現低於 -64 的數值，所以 LUT 的安全輸入範圍設定成 `[-128, 128]`。

## 3. LUT 的設定

```text
目標函數：             SiLU
近似方法：             cubic Hermite interpolation
LUT row 數：            32,768
輸入範圍：              [-128, 128]
每個 LUT 間距：         0.0078125
電路 layout：           packed4
```

`32,768` 個 row 代表把整個輸入範圍切得很細；每一小段寬度是 `0.0078125`。輸入落在哪個區間，就使用該區間的 LUT 資料和 Hermite 公式估算結果。

## 4. 近似誤差結果

以下數值都是「Hermite LUT 結果」和「高精度 SiLU 真值」逐點比較的結果，總共比較 176,128 個輸入。

| 指標 | 結果 | 白話意思 |
|---|---:|---|
| 最大絕對誤差 | `4.660365 × 10⁻⁷` | 最糟的一點也只差約 0.000000466 |
| 平均絕對誤差 | `1.225111 × 10⁻⁷` | 平均每一點只差約 0.000000123 |
| 中位數絕對誤差 | `1.125082 × 10⁻⁷` | 一半的資料誤差不超過約 0.000000113 |
| P95 絕對誤差 | `2.706747 × 10⁻⁷` | 95% 的資料誤差不超過約 0.000000271 |
| P99 絕對誤差 | `3.229149 × 10⁻⁷` | 99% 的資料誤差不超過約 0.000000323 |
| RMSE | `1.471215 × 10⁻⁷` | 綜合衡量整體誤差大小 |

### 怎麼解讀這些數字？

SiLU 的輸出通常是數十的量級，而最大誤差只有約 `4.66 × 10⁻⁷`。例如輸出約為 `10` 時，這個誤差相對於輸出約為 `0.0000047%`；因此就這批 activation 數值而言，LUT 近似非常精準。

程式另外使用 `0.01` 作為工程安全門檻。最大誤差約為 `4.66 × 10⁻⁷`，比 `0.01` 小很多，因此安全門檻通過。不過這個 `0.01` 是工程 guard，不是研究論文中的正式 accuracy 標準。

## 5. 電路與 proof 是否成功？

數值誤差很小還不夠，因為最後必須確認這些 LUT 結果能在零知識電路中成立。

```text
原始 witness 數量：    176,128
packed witness rows：   44,032
MockProver required：   44,042 rows
實際配置容量：          65,536 rows（2^16）
MockProver：             通過
真實 proof：             成功
獨立 verifier：          成功
```

這代表流程不是只在 Python 中算出一個漂亮的誤差數字，而是完整走過：

```text
真實 LLaMA activation
        ↓
Hermite SiLU LUT
        ↓
fixed-point witness
        ↓
Halo2 packed4 circuit
        ↓
MockProver
        ↓
真實 proof
        ↓
另一個獨立 verifier 驗證
```

## 6. 時間與資源

```text
產生 parameters：      1.807 秒
產生 proving key：      2.333 秒
產生 proof：            10.617 秒
prover 內部 sanity check：0.143 秒
獨立 verifier：         0.141 秒
proof 大小：            11,680 bytes
```

## 7. 最終判斷

### 可以確認的事情

- Hermite LUT 能以非常小的誤差近似這批真實 LLaMA-2 SiLU activation。
- `32,768` 個 LUT row 與 `0.0078125` 的區間間距，在這次測試資料上足夠精細。
- 近似結果能轉成 fixed-point witness。
- witness 能通過 packed4 Halo2 circuit。
- 真實 proof 能生成，並由獨立 verifier 驗證成功。

### 還不能確認的事情

- 尚未測量替換整個 LLaMA SiLU 後的 perplexity。
- 尚未測量下游分類、生成或其他任務準確率。
- 尚未證明所有可能輸入分布都會有同樣誤差；目前的結論是針對這次掃描出的真實 activation 範圍與選定 tensor。

因此最準確的結論是：

> **Hermite LUT 在 activation-level 的 SiLU 近似效果非常好，且已成功接入並通過 Halo2 proof 流程；但這還不是完整 LLaMA 模型效果的評估。**

## 8. 原始資料位置

- 機器可讀誤差結果：[approximation_metadata.json](./approximation_metadata.json)
- 完整實驗摘要：[run_summary.json](./run_summary.json)
- 實驗與重建指令：[README.md](./README.md)
- LUT 原始檔：[lut.json](./lut.json)（Git-ignored，本機保留）
- witness 原始檔：[witness.json](./witness.json)（Git-ignored，本機保留）
