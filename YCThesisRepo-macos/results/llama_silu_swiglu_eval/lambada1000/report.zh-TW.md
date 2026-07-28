# LLaMA-2 SiLU／SwiGLU Hermite-LUT 完整模型評估

## 這份結果回答什麼

這份評估在相同模型、tokenizer 與輸入上，比較原生精確 SiLU 和把所有 MLP layer 的 SiLU 換成 circuit-faithful Hermite-LUT 後的差異。Halo2 proof 的範圍仍只包含單獨 SiLU；SwiGLU、projection 與完整 LLaMA 推論是實測，不是被 proof 覆蓋。

## 資料與基準

- corpus：`lambada1000`
- 樣本數：1,000
- next-token labels：62,999
- 原生 baseline perplexity：27.27178448
- 判定門檻：`|相對 PPL 變化| ≤ 0.1%` 且 `last-token Top-1 agreement ≥ 0.99`

## 主要結果

| budget | ΔNLL | ΔNLL% | ΔPPL | ΔPPL% | Top-1 | mean／max／last KL | Top-10 | gate |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 512 | -4.09810713e-04 | -0.01239652% | -0.01117398 | -0.04097268% | 0.99500000 | 1.833e-05／3.818e-03／1.856e-05 | 0.99682495 | PASS |
| 8192 | -2.01116454e-06 | -0.00006084% | -0.00005485 | -0.00020112% | 1.00000000 | 5.249e-10／4.945e-08／5.477e-10 | 0.99999219 | PASS |
| 32768 | -2.25978987e-07 | -0.00000684% | -0.00000616 | -0.00002260% | 1.00000000 | 3.599e-11／9.472e-10／3.913e-11 | 0.99999844 | PASS |

## LAMBADA 最後一個詞準確率

- baseline：0.460000
- budget 512：0.460000
- budget 8192：0.460000
- budget 32768：0.460000

## Baseline／patched 執行成本

| arm | summed forward time | peak sampled RSS |
|---|---:|---:|
| native | 506.684s | 1.812 GiB |
| 512 | 1987.635s | 1.812 GiB |
| 8192 | 2503.430s | 1.812 GiB |
| 32768 | 2488.640s | 1.812 GiB |

## 誤差邊界怎麼看

`silu_local` 是同一份 patched gate input 上的 Hermite 與精確 SiLU 差異；`silu_accumulated` 再包含前面 layers 累積造成的輸入漂移；`swiglu_product`、`mlp_output`、`logits` 依序顯示誤差向模型輸出傳遞後的結果。完整的 mean／median／max／RMSE／P95／P99／P99.9／relative L2／cosine 數字在 `summary.json`。

## 統計與重現

相對 PPL 的 95% CI 使用固定 seed 的 paired sample bootstrap。每筆輸入與每個 budget 的資料都在 `samples.jsonl`，而 `artifacts.json` 記錄可交付檔案的 SHA-256。即使某個 budget 沒通過 gate，該結果也會原樣保留。
