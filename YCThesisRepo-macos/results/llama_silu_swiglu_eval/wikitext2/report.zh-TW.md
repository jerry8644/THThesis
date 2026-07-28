# LLaMA-2 SiLU／SwiGLU Hermite-LUT 完整模型評估

## 這份結果回答什麼

這份評估在相同模型、tokenizer 與輸入上，比較原生精確 SiLU 和把所有 MLP layer 的 SiLU 換成 circuit-faithful Hermite-LUT 後的差異。Halo2 proof 的範圍仍只包含單獨 SiLU；SwiGLU、projection 與完整 LLaMA 推論是實測，不是被 proof 覆蓋。

## 資料與基準

- corpus：`wikitext2`
- 樣本數：2,185
- next-token labels：116,694
- 原生 baseline perplexity：15.08482477
- 判定門檻：`|相對 PPL 變化| ≤ 0.1%` 且 `last-token Top-1 agreement ≥ 0.99`

## 主要結果

| budget | ΔNLL | ΔNLL% | ΔPPL | ΔPPL% | Top-1 | mean／max／last KL | Top-10 | gate |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 512 | +9.90234897e-05 | +0.00364904% | +0.00149383 | +0.00990284% | 0.99725400 | 1.684e-05／5.489e-03／2.001e-05 | 0.99725856 | PASS |
| 8192 | -9.92828459e-08 | -0.00000366% | -0.00000150 | -0.00000993% | 1.00000000 | 5.138e-10／3.051e-07／6.947e-10 | 0.99998234 | PASS |
| 32768 | -7.98814814e-08 | -0.00000294% | -0.00000120 | -0.00000799% | 1.00000000 | 3.667e-11／4.642e-09／3.484e-11 | 0.99999748 | PASS |

## Baseline／patched 執行成本

| arm | summed forward time | peak sampled RSS |
|---|---:|---:|
| native | 748.505s | 3.665 GiB |
| 512 | 2446.570s | 3.665 GiB |
| 8192 | 3218.843s | 3.665 GiB |
| 32768 | 3203.163s | 3.665 GiB |

## 誤差邊界怎麼看

`silu_local` 是同一份 patched gate input 上的 Hermite 與精確 SiLU 差異；`silu_accumulated` 再包含前面 layers 累積造成的輸入漂移；`swiglu_product`、`mlp_output`、`logits` 依序顯示誤差向模型輸出傳遞後的結果。完整的 mean／median／max／RMSE／P95／P99／P99.9／relative L2／cosine 數字在 `summary.json`。

## 統計與重現

相對 PPL 的 95% CI 使用固定 seed 的 paired sample bootstrap。每筆輸入與每個 budget 的資料都在 `samples.jsonl`，而 `artifacts.json` 記錄可交付檔案的 SHA-256。即使某個 budget 沒通過 gate，該結果也會原樣保留。
