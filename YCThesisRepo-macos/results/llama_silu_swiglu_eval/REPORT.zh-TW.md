# SiLU／SwiGLU Hermite-LUT 完整評估結果

## 結論先看

這份實驗把 LLaMA-2-7B 的 32 個 MLP layers 全部從原生 `SiLU(gate_proj(x))` 改成與 Halo2 circuit 相同 rounding、LUT lookup、整數 Hermite quotient 與 remainder 語義的版本，再和完全相同 weights、token IDs 與 FP32 baseline 配對比較。

| corpus | budget | baseline PPL | patched PPL | 相對變化 | 95% CI | Top-1 | gate |
|---|---:|---:|---:|---:|---:|---:|:---:|
| wikitext2 | 512 | 15.08482477 | 15.08631860 | +0.00990284% | [+0.005411%, +0.014404%] | 0.99725400 | PASS |
| wikitext2 | 8192 | 15.08482477 | 15.08482327 | -0.00000993% | [-0.000033%, +0.000015%] | 1.00000000 | PASS |
| wikitext2 | 32768 | 15.08482477 | 15.08482357 | -0.00000799% | [-0.000014%, -0.000003%] | 1.00000000 | PASS |
| lambada1000 | 512 | 27.27178448 | 27.26061050 | -0.04097268% | [-0.047434%, -0.034467%] | 0.99500000 | PASS |
| lambada1000 | 8192 | 27.27178448 | 27.27172963 | -0.00020112% | [-0.000236%, -0.000166%] | 1.00000000 | PASS |
| lambada1000 | 32768 | 27.27178448 | 27.27177832 | -0.00002260% | [-0.000030%, -0.000015%] | 1.00000000 | PASS |

## NLL／PPL 絕對與相對變化

| corpus | budget | ΔNLL | ΔNLL% | ΔPPL | ΔPPL% |
|---|---:|---:|---:|---:|---:|
| wikitext2 | 512 | +9.90234897e-05 | +0.00364904% | +0.00149383 | +0.00990284% |
| wikitext2 | 8192 | -9.92828459e-08 | -0.00000366% | -0.00000150 | -0.00000993% |
| wikitext2 | 32768 | -7.98814814e-08 | -0.00000294% | -0.00000120 | -0.00000799% |
| lambada1000 | 512 | -4.09810713e-04 | -0.01239652% | -0.01117398 | -0.04097268% |
| lambada1000 | 8192 | -2.01116454e-06 | -0.00006084% | -0.00005485 | -0.00020112% |
| lambada1000 | 32768 | -2.25978987e-07 | -0.00000684% | -0.00000616 | -0.00002260% |

## LAMBADA 標準 last-word accuracy

| arm | accuracy |
|---|---:|
| native | 0.460000 |
| 512 | 0.460000 |
| 8192 | 0.460000 |
| 32768 | 0.460000 |

## 怎麼判斷 Hermite LUT 對 SiLU／SwiGLU 的影響

每個 budget 都分五個觀察點：`silu_local` 只看近似本身；`silu_accumulated` 加入前層傳來的漂移；`swiglu_product` 看 gate 與 up branch 相乘後；`mlp_output` 看 down projection 後；`logits` 看完整模型輸出。各觀察點的完整統計在兩個 corpus 的 `summary.json`。

| corpus | budget | local SiLU RMSE | accumulated SiLU RMSE | local SwiGLU RMSE | MLP RMSE | logits RMSE |
|---|---:|---:|---:|---:|---:|---:|
| wikitext2 | 512 | 4.290e-04 | 1.049e-03 | 1.916e-04 | 2.031e-03 | 1.337e-02 |
| wikitext2 | 8192 | 2.230e-06 | 5.966e-06 | 1.058e-06 | 1.217e-05 | 7.622e-05 |
| wikitext2 | 32768 | 1.443e-07 | 7.817e-07 | 6.788e-08 | 1.620e-06 | 1.145e-05 |
| lambada1000 | 512 | 4.282e-04 | 1.170e-03 | 1.934e-04 | 2.551e-03 | 1.765e-02 |
| lambada1000 | 8192 | 2.229e-06 | 5.801e-06 | 1.072e-06 | 1.362e-05 | 8.712e-05 |
| lambada1000 | 32768 | 1.443e-07 | 7.264e-07 | 6.901e-08 | 1.775e-06 | 1.203e-05 |

## 完整模型執行成本

| corpus | wall time | peak RSS |
|---|---:|---:|
| wikitext2 | 2.786h | 3.702 GiB |
| lambada1000 | 2.137h | 1.812 GiB |

| corpus | arm | summed forward time | peak sampled RSS |
|---|---:|---:|---:|
| wikitext2 | native | 748.505s | 3.665 GiB |
| wikitext2 | 512 | 2446.570s | 3.665 GiB |
| wikitext2 | 8192 | 3218.843s | 3.665 GiB |
| wikitext2 | 32768 | 3203.163s | 3.665 GiB |
| lambada1000 | native | 506.684s | 1.812 GiB |
| lambada1000 | 512 | 1987.635s | 1.812 GiB |
| lambada1000 | 8192 | 2503.430s | 1.812 GiB |
| lambada1000 | 32768 | 2488.640s | 1.812 GiB |

## Proof 範圍與成本

三個 budget 都另外執行 packed4 MockProver、production prover 內部 sanity verification，以及在另一個 process 啟動的 independent verifier。這些 proof 只證明 standalone SiLU Hermite 算術；不包含 SwiGLU multiplication、projection、attention 或整個 LLaMA inference。

| budget | proof generation | prover total | verify | proof bytes | k |
|---:|---:|---:|---:|---:|---:|
| 512 | 9.168s | 14.848s | 0.146s | 11,680 | 16 |
| 8192 | 9.828s | 15.558s | 0.143s | 11,680 | 16 |
| 32768 | 10.390s | 16.374s | 0.143s | 11,680 | 16 |

## Quality／proof-cost frontier

在「兩個 corpus 中較大的絕對 PPL 變化」與「prover total time」兩個軸上，沒有被另一個 budget 同時超越的設定為：`512`、`8192`、`32768`。這只是本次固定模型與資料的 Pareto frontier，不代表任何情境下的普遍最佳解。

## 檔案導覽

- `summary.json`：兩個 corpus、三個 budget 與 proof 的總索引。
- `comparison.csv`：可直接匯入試算表或論文繪圖。
- `charts/`：模型品質、layerwise RMSE 與 quality／proof-cost 圖。
- `wikitext2/`、`lambada1000/`：baseline、三個 budgets 與完整逐筆配對結果。
- `domain_scan.json`：全 evaluation suite 的 pre-SiLU domain coverage。
- `proof_matrix.json`：MockProver、prover、verifier 與 artifact hashes。
- `artifacts.json`：整份交付內容的 SHA-256。
