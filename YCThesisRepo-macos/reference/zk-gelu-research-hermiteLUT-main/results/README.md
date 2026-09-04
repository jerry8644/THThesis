# Results Directory

這個資料夾保存論文主線實驗的整理結果與必要 JSON。它不是完整 raw artifact archive；大型 proof artifacts、Rust build output、完整 Hugging Face cache 與探索期舊結果不應放在這裡。

若要理解如何重跑這些結果，請先看 repo root 的：

```text
EXPERIMENT_REPRODUCTION.md
```

## Folder Layout

```text
results/
├── activation/
├── gpt2_eval/
└── row_packing/
```

## activation/

用途：GELU baseline 差異與 function-level 前置分析。

主要檔案：

```text
activation/erf_vs_tanh_gelu_error_summary.md
```

對應論文脈絡：

```text
第一章 GELU baseline 設定與比較原則
第四章主要實驗採用 exact-erf GELU baseline 的理由
```

重點：GPT-2 原生 tanh-approx GELU 與 exact-erf GELU 本身存在小但非零的函數差異。因此和 ZKTorch-style approximation 比較時，主要實驗統一使用 `baseline_activation=erf`。

## gpt2_eval/

用途：GPT-2 推論穩定性實驗結果。

對應論文：

```text
表 4-4 GPT-2 推論穩定性結果
表 4-5 GPT-2 推論穩定性與 observed largest-range input coverage 下的 table rows
```

主要檔案：

```text
gpt2_eval/gpt2_wikitext2_erf_baseline_full_eval.json
gpt2_eval/gpt2_lambada1000_erf_baseline_eval.json
gpt2_eval/gpt2_zktorch_sf8_wikitext2_erf_baseline_full_eval.json
gpt2_eval/gpt2_zktorch_sf8_lambada1000_erf_baseline_eval.json
gpt2_eval/gpt2_wikitext2_gelu_input_range.json
gpt2_eval/gpt2_wikitext2_widest_single_prompt_layer.json
```

JSON 中請優先看：

```text
aggregate.sample_count
aggregate.mean_kl
aggregate.last_token_top1_match_rate
aggregate.mean_baseline_nll
aggregate.mean_patched_nll
aggregate.mean_delta_nll
aggregate.mean_baseline_ppl
aggregate.mean_patched_ppl
```

若 JSON 很大，不建議直接手動編輯。可以另外產生 summary markdown，放在同一資料夾中。

## row_packing/

用途：Hermite-LUT Halo2 row packing 與 proving cost 補充分析。

對應論文：

```text
表 4-12 Hermite-LUT budget512 在 observed largest-range input 上不同 packing factor 的 proving cost
表 4-13 Hermite-LUT budget32768 在 observed largest-range input 上不同 packing factor 的 proving cost
```

主要檔案：

```text
row_packing/extreme_budget512_row_packing_summary.md
row_packing/extreme_budget8192_row_packing_summary.md
```

若有重跑 budget32768，建議補上：

```text
row_packing/extreme_budget32768_row_packing_summary.md
```

## 建議保留在 results/ 的內容

可以保留：

```text
整理後的 Markdown summary
論文表格對應的 aggregate JSON
小型、必要、可讀的 metadata
```

不建議保留：

```text
proof.bin
params.bin
vk.bin
pk.bin
witness.json
lut.json
rust_halo2/target/
完整 dataset cache
探索期大量舊實驗資料
```

若未來需要保存 raw artifacts，建議放在外部 archive 或 release asset，不要直接混入這個交接 repo 的主線文件。
