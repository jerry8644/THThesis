# SiLU／SwiGLU 完整模型評估開發筆記

這份筆記的目標是讓沒有 Python、LLaMA 或 zero-knowledge proof
背景的讀者，能從「檔案在哪裡」開始，理解 Issue #10–#19 做了什麼。

## 先看整體流程

```text
固定兩份 evaluation manifests
          │
          ▼
掃描所有正式輸入在 32 layers 的 pre-SiLU 範圍
          │
          ▼
用共同 domain 產生 512／8192／32768 三組 config + LUT
          │
          ├──────────────► standalone SiLU proof matrix
          │
          ▼
同一份 LLaMA-2-7B 逐筆跑：
Native baseline + 三個 all-layer Hermite arms
          │
          ▼
逐筆 JSONL → aggregate → 中文報告／CSV／SVG／hashes
```

「all-layer Hermite arm」表示模型的 weights、attention、normalization、
gate/up/down projections 都不變，只把每一層 MLP 中的精確 SiLU
替換成 circuit-faithful Hermite evaluator。

## Issue #10 — 固定 WikiText-2 與 LAMBADA 輸入

### Code 在哪裡？

```text
python_pipeline/formal/evaluation_manifests.py
python_pipeline/tests/test_evaluation_manifests.py
data/evaluation/
├── wikitext2_test_manifest.json
└── lambada_validation_1000_manifest.json
```

先讀 `evaluation_manifests.py` 的三個 public functions：

1. `build_wikitext_manifest`
2. `build_lambada_manifest`
3. `validate_manifest`

### 它解決什麼問題？

如果 baseline 和 patched model 讀到不同句子，或相同句子但順序不同，
PPL 差異就不能歸因於 Hermite LUT。因此 manifest 為每筆輸入保留：

```text
固定 index
固定 sample ID
原始文字
文字 SHA-256
dataset revision
selection rule
整份 samples SHA-256
整份 manifest SHA-256
```

WikiText-2 沿用 YCRepo 的規則：保持檔案順序、略過空行與 heading。
LAMBADA 保持 validation 順序、統一 whitespace、移除重複文字，取前
1,000 筆；最後一個詞另外分成 `prompt` 與 `target`。

## Issue #11 — Circuit-faithful batched Hermite evaluator

### Code 在哪裡？

```text
python_pipeline/formal/hermite_batch_evaluator.py
python_pipeline/native/hermite_eval.cpp
python_pipeline/tests/test_hermite_batch_evaluator.py
```

先讀 Python class：

```python
CircuitFaithfulHermiteEvaluator
```

它負責驗證 config 與 LUT、接收 NumPy 或 PyTorch tensor，再呼叫 C++
批次計算。C++ 的目的不是改變公式，而是讓數百萬個值不必用慢速
Python loop 處理。

### 一個輸入值怎麼通過 evaluator？

```text
float32 gate value
       │
       ▼
round(value × scale_in)        circuit input rounding
       │
       ▼
加 bias，拆成 LUT index + interval offset
       │
       ▼
讀取左右 endpoint value／slope
       │
       ▼
整數 cubic Hermite identity
       │
       ├── quotient  = circuit output integer
       └── remainder = circuit remainder witness
       │
       ▼
quotient / scale_in
```

測試會在 512、8,192、32,768 三個 budgets 上，把批次輸出的
`output_int`、`remainder_int` 與 float output 逐值對照既有 scalar
witness generator。NaN、Infinity，以及 domain 上界（上界不包含）
都會直接失敗；不會 clamp，也不會偷偷改用精確 SiLU。

## Issue #12 — 在 LLaMA 中比較 Native 與 Hermite SwiGLU

### Code 在哪裡？

```text
python_pipeline/formal/evaluate_llama_swiglu.py
python_pipeline/formal/evaluation_metrics.py
python_pipeline/tests/test_llama_swiglu_evaluation.py
```

最重要的入口是：

```python
evaluate_sample(...)
```

它先用完全原生 LLaMA 跑一次 baseline，再對每個 budget 跑一次
patched model。三個 patched runs 使用和 baseline 完全相同的
`input_ids`。

### Code 改的是模型哪一點？

LLaMA MLP 原本是：

```text
gate = gate_proj(hidden)
up   = up_proj(hidden)
product = exact_silu(gate) × up
output  = down_proj(product)
```

patched run 只把中間一行改成：

```text
product = circuit_faithful_hermite_silu(gate) × up
```

實作使用 PyTorch public forward hooks；hook 只在當次 forward 存在，
結束後一定移除，所以同一個 model object 可以安全地先跑 baseline，
再跑三個 budgets。

### 五種 error boundary

```text
silu_local
  同一個 patched gate input 上：Hermite SiLU vs 精確 SiLU

silu_accumulated
  Hermite output vs baseline 同一 layer 的 SiLU output
  （包含前面 layers 已經造成的輸入漂移）

swiglu_product
  同一個 patched hidden state、同一份 up_proj output 上：
  Hermite SiLU × up vs exact SiLU × up

mlp_output
  down projection 之後

logits
  完整 32-layer model 的輸出
```

每個 boundary 記錄 count、mean、median、max、RMSE、P95、P99、
P99.9、relative L2 和 cosine similarity。mean、RMSE、norm 與 cosine
來自可精確合併的 sums；percentiles 使用固定 log-histogram，因此長時間
run 不需要把所有中間 tensor 永久存到磁碟。

## Issue #13 — 掃描完整 evaluation domain 並建立三-budget family

### Code 在哪裡？

```text
python_pipeline/formal/scan_llama_silu_evaluation_domain.py
python_pipeline/formal/derive_silu_experiment.py
python_pipeline/formal/prepare_silu_evaluation_family.py
canonical_experiments/llama2_7b_silu_evaluation_family/
```

scanner 會跑：

```text
WikiText-2 primary/right-truncated       2,185 inputs
LAMBADA primary/right-truncated          1,000 inputs
LAMBADA last-word/left-truncated         1,000 inputs
                                         ------------
總共                                      4,185 inputs
```

每個 input 都看全部 32 個 `gate_proj` outputs。只有在所有值都位於
`[-128, 128)` 時，既有 domain 才能保留；否則 code 會選出能包含所有
observations 的最小 symmetric power-of-two domain，並讓三個 budgets
一起重建。

三組 experiment 共用：

- 相同 domain；
- 相同 proof input tensor；
- 相同 target activation；
- 相同 packed4 layout；
- 相同 model-evaluation protocol。

唯一有意變動的實驗因子是 interval budget。

## Issue #14 — 可續跑而且不能混入錯誤資料

### Code 在哪裡？

```text
python_pipeline/formal/model_evaluation_results.py
results/llama_silu_swiglu_eval/<corpus>/run_metadata.json
results/llama_silu_swiglu_eval/<corpus>/samples.jsonl
```

JSONL 表示一行是一個完成的 sample。每行寫完都會：

1. 先把三個 budgets 的 32-layer metric states 壓縮寫入
   `layer_metrics_budget*.bin` 並 `fsync`；
2. 再寫入只包含 offset、length 與 blob SHA-256 的 JSONL record；
3. flush／`fsync` JSONL；
4. 保留整筆 record SHA-256。

per-layer histograms 若直接重複寫成 JSON，WikiText 單一檔案會超過
GitHub 100 MB 限制。binary blob 使用固定欄位順序、uint64 histogram
和 zlib；loader 會逐筆驗證 byte range、SHA-256、magic、layer 數與
histogram 長度，再還原成同一份 metric state。這是儲存格式壓縮，不是
丟掉 per-layer 數據。

重跑時只接受 manifest 的連續 prefix，而且逐筆檢查：

```text
experiment identity
manifest index
sample ID
text SHA-256
config／LUT identity
record SHA-256
required budgets and boundaries
finite metrics
```

任何重複、跳號、竄改或來自另一組 model/config 的資料都會被拒絕，
不會和新結果混在一起。

## Issue #15 — YCRepo-aligned aggregate 與報告

### Code 在哪裡？

```text
python_pipeline/formal/model_evaluation_results.py
python_pipeline/formal/assemble_silu_swiglu_result_bundle.py
```

主要 model-quality non-degradation gate：

```text
relative perplexity change      <= +0.1%
last-token Top-1 agreement      >= 0.99
```

PPL 使用所有有效 next-token labels 的 token-weighted NLL，不是先算每句
PPL 再平均。補充指標包含 KL divergence、Top-10 overlap、paired
bootstrap 95% CI，以及 LAMBADA last-word exact-match accuracy。負的
relative PPL change 通過 PPL gate，但不解讀為模型被 approximation 改善。

## Issue #16 — 三-budget standalone SiLU proof matrix

### Code 在哪裡？

```text
python_pipeline/formal/run_silu_proof_matrix.py
rust_halo2/src/bin/mock_prover_packed4.rs
rust_halo2/src/bin/production_prover_packed4.rs
rust_halo2/src/bin/production_verify_packed4.rs
```

對每個 budget 依序執行：

```text
同步 Rust fixed-point constants
          │
          ▼
MockProver
          │
          ▼
production prover + prover 內部 sanity verification
          │
          ▼
前一個 process 結束後，另開 independent verifier process
          │
          ▼
重新計算並比對 config／LUT／witness／params／VK／proof／public hashes
```

最後會把 Rust constants 回復到 budget 32,768 的 canonical 狀態。

## Issues #17–#19 — 完整 runs 與最終 result bundle

完整重現入口：

```bash
scripts/run_silu_swiglu_full_evaluation.sh mps
```

腳本可以安全重跑；domain scan、兩個 corpora 的 model evaluation 與 proof
matrix 都會檢查既有結果並從可驗證的完成位置繼續。

最終先讀：

```text
results/llama_silu_swiglu_eval/
├── REPORT.zh-TW.md
├── summary.json
├── comparison.csv
├── artifacts.json
├── domain_scan.json
├── proof_matrix.json
├── charts/model_quality.svg
├── wikitext2/
└── lambada1000/
```

`Experimental Completion` 與 `Research Outcome` 被刻意分開：只要資料、
計算、proof、verification 與 hashes 都完整，即使某個 budget 沒通過
stability gate，experiment 仍然是完整的；FAIL 本身就是必須保留的研究
結果。

## 開發中的 prototype 實測與選擇

正式 full-corpus run 前，先用一筆真的 LLaMA-2-7B、64-token
WikiText input 比較執行方式：

```text
每層立即把 tensor 搬到 CPU 並串流聚合：  約 6.4–9.5 秒／sample
把所有 errors 留在 MPS，arm 結束才聚合： 約 51.5 秒／sample
```

第二種方法原本預期能減少 device synchronization，但 32 layers 的
activation、SwiGLU product 與 MLP output 同時留在 unified memory，
反而造成明顯 memory pressure。該 prototype 在 sample boundary 停止，
產物移到 `.scratch/`，正式結果從空的 JSONL 重新開始，沒有混入兩種
metric implementation。最後採用第一種較快、記憶體上限也較明確的路徑。

正式 domain scan 的結果：

```text
scan inputs:       4,185
layers:               32
global minimum:  -66.123291015625
global maximum:   43.894954681396484
domain:          [-128, 128)
violations:            0
```

同一個 176,128-value standalone SiLU proof input 上：

| budget | step size | max activation error | RMSE | guard |
|---:|---:|---:|---:|:---:|
| 512 | 0.5 | 0.001773984324 | 0.000427192108 | PASS |
| 8,192 | 0.03125 | 0.000007070342 | 0.000002307153 | PASS |
| 32,768 | 0.0078125 | 0.000000614566 | 0.000000147240 | PASS |

三組 proof 都使用 `k=16`、proof size 11,680 bytes。production proof
generation 分別約 9.17、9.83、10.39 秒；獨立 verification 約
0.14 秒；prover peak RSS 約 1.85–1.91 GB。

## 正式 full-corpus 結果

### 結果檔在哪裡？

```text
results/llama_silu_swiglu_eval/
├── REPORT.zh-TW.md              先讀這份中文結論
├── summary.json                 兩個 corpus、proof 與 domain 的總索引
├── comparison.csv               適合做論文表格或畫圖
├── charts/model_quality.svg      PPL 變化圖
├── wikitext2/summary.json        WikiText 完整 boundary statistics
└── lambada1000/summary.json      LAMBADA 完整 boundary statistics
```

### WikiText-2（2,185 samples／116,694 labels）

原生 SiLU baseline PPL 是 `15.08482477`：

| budget | Hermite PPL | 相對 PPL 變化 | last-token Top-1 | 95% CI | gate |
|---:|---:|---:|---:|---:|:---:|
| 512 | 15.08631860 | +0.00990284% | 0.997254 | [+0.005411%, +0.014404%] | PASS |
| 8,192 | 15.08482327 | -0.00000993% | 1.000000 | [-0.000033%, +0.000015%] | PASS |
| 32,768 | 15.08482357 | -0.00000799% | 1.000000 | [-0.000014%, -0.000003%] | PASS |

### LAMBADA（1,000 samples／62,999 labels）

原生 SiLU baseline PPL 是 `27.27178448`，標準 last-word accuracy 是
`0.46`：

| budget | Hermite PPL | 相對 PPL 變化 | last-token Top-1 | last-word accuracy | 95% CI | gate |
|---:|---:|---:|---:|---:|---:|:---:|
| 512 | 27.26061050 | -0.04097268% | 0.995000 | 0.46 | [-0.047434%, -0.034467%] | PASS |
| 8,192 | 27.27172963 | -0.00020112% | 1.000000 | 0.46 | [-0.000236%, -0.000166%] | PASS |
| 32,768 | 27.27177832 | -0.00002260% | 1.000000 | 0.46 | [-0.000030%, -0.000015%] | PASS |

這裡 PPL 的微小下降不代表 Hermite 讓模型普遍變好；它只表示在這批固定
樣本上，近似誤差碰巧讓 aggregate NLL 稍低。判斷近似是否穩定時，仍要
同時看 PPL 變化方向、是否上升超過門檻、信賴區間、Top-1 agreement 和
boundary errors。

### 誤差怎麼從 SiLU 傳到 logits？

以下用 WikiText-2 的 RMSE 作代表：

| budget | local SiLU | accumulated SiLU | SwiGLU product | MLP output | logits |
|---:|---:|---:|---:|---:|---:|
| 512 | 4.290e-4 | 1.049e-3 | 1.916e-4 | 2.031e-3 | 1.337e-2 |
| 8,192 | 2.230e-6 | 5.966e-6 | 1.058e-6 | 1.217e-5 | 7.622e-5 |
| 32,768 | 1.443e-7 | 7.817e-7 | 6.788e-8 | 1.620e-6 | 1.145e-5 |

誤差會經過後續 layers 放大，所以不能只報 standalone SiLU error；
不過三個 budgets 在完整模型輸出都仍通過 model-quality
non-degradation gate。

這裡的 `SwiGLU product` 刻意固定同一個 patched `up_proj` branch，只把
Hermite gate activation 換回 exact SiLU 作配對比較。因此它回答的是
「乘上同一個 up branch 後，local SiLU 近似誤差變成多少」，而不是把
前面 layers 已累積的 drift 混進來。三個 budgets 的 product/local-SiLU
RMSE 比分別是 `0.447`、`0.474`、`0.471`；在這批資料上，乘法平均衰減
了 local activation error，但後續 32 層累積仍使 logits error 可測得。

### 實際花多少時間與記憶體？

在這台 Apple Silicon、MPS、FP32 環境：

| corpus | 完整 wall time | peak RSS |
|---|---:|---:|
| WikiText-2 | 2.786 小時 | 3.702 GiB |
| LAMBADA | 2.137 小時 | 1.812 GiB |

三組 standalone SiLU production proof 的 total prover time 分別為
`14.848`、`15.558`、`16.374` 秒；獨立 verifier 約 `0.143–0.146`
秒，proof 都是 `11,680` bytes。這個 proof 只涵蓋 standalone SiLU
Hermite 算術，不聲稱已證明 SwiGLU、projection、attention 或完整模型
inference。

### 該選哪個 budget？

- `512` 已通過門檻、LUT 最小，但完整模型差異可測得且明顯大於另外兩組。
- `8,192` 在兩個 corpora 都達到 100% Top-1 agreement，PPL 變化已接近
  數值噪音，同時 table／public-instance 成本低於 32,768。
- `32,768` 的 activation 與 boundary error 最小，適合把 fidelity
  放在首位，但本次完整模型品質沒有顯示相對 8,192 的實質任務收益。

因此若論文需要一個主要工程設定，`8,192` 是本次證據下較平衡的選擇；
`512` 和 `32,768` 應保留為 cost／accuracy trade-off 的兩端。這是本次
LLaMA-2-7B、64-token、兩個固定 corpora 的實驗結論，不外推成其他模型
或 sequence length 的普遍定律。
