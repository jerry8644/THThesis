# Issues #20–#32 開發筆記：GPT-2/GELU 與 LLaMA-2/SiLU/SwiGLU 公平對照

這份筆記的目的不是只列「改了哪些檔案」，而是讓第一次接觸此領域的人能從
一個實際入口一路找到 code、資料與結果。

## 先從哪裡開始看

整個實驗唯一的最高層入口是：

```text
python_pipeline/formal/run_matched_hermite_study.py
```

正式設定在：

```text
experiments/matched_gpt2_llama_hermite/protocol.json
```

執行一個 stage 的方式：

```bash
.venv/bin/python python_pipeline/formal/run_matched_hermite_study.py \
  --protocol experiments/matched_gpt2_llama_hermite/protocol.json \
  --output-dir results/matched_gpt2_llama_hermite \
  --stage controlled_activation
```

`--stage` 依序換成：

```text
prepare
controlled_activation
model_evaluation
factorial_mlp
signed_bias
proof_cost
budget_frontier
assemble
```

## #21：versioned protocol 與 resumable runner

### Code 在哪裡

- `python_pipeline/formal/matched_study_protocol.py`
- `python_pipeline/formal/run_matched_hermite_study.py`
- `python_pipeline/tests/test_matched_study_runner.py`

### 它解決什麼

protocol 決定模型、corpus、budget、domain、precision 與 proof repetitions。
runner 先算整份 protocol 的 SHA-256；舊結果的 hash 不同就拒絕混用。完成的
stage 再執行時會顯示 `[Resume]`，不重算。resume 不只看一個
`complete` 字串：它也重算該 stage 的 output、raw JSONL、外部 LLaMA
summary 與 proof measurement hashes；檔案遺失或被改過就停止。下游 stage
開始前還會確認直接上游的 status 是 `complete`，而且上游目前的 identity
和 status 中保存的 identity 完全相同。

### 結果在哪裡

- `results/matched_gpt2_llama_hermite/protocol.json`
- `results/matched_gpt2_llama_hermite/provenance.json`
- `results/matched_gpt2_llama_hermite/stage_status.json`

## #22：GPT-2 與 LLaMA 共用 metrics

### Code 在哪裡

- `python_pipeline/formal/cross_model_metrics.py`
- `python_pipeline/formal/evaluation_metrics.py`
- `python_pipeline/tests/test_cross_model_metrics.py`

### 最重要的規則

KL 一律先把 logits 轉成 FP64 再做 log-softmax。跨模型 propagation 用
relative L2 與 cosine；raw RMSE 只用來看同一模型內部，不能拿 GPT-2 與
LLaMA 的 raw scale 直接排名。

## #23：受控 GELU/SiLU activation 比較

### Code 在哪裡

- `python_pipeline/formal/controlled_activation_comparison.py`

### 比較方式

exact-erf GELU 與 SiLU 共用 `[-128, 128]`、同一 dense grid、512/8192/32768
budgets 與 circuit-faithful fixed-point 規則。總誤差再拆成 floating Hermite
interpolation error 與 fixed-point/rounding error。

### 結果在哪裡

- `results/matched_gpt2_llama_hermite/controlled_activation/summary.json`
- `results/matched_gpt2_llama_hermite/controlled_activation/comparison.csv`

## #24：GPT-2 exact-erf、native tanh sensitivity 與三個 Hermite arms

### Code 在哪裡

- `python_pipeline/formal/matched_gpt2_evaluator.py`
- `python_pipeline/formal/matched_model_stage.py`
- `python_pipeline/tests/test_matched_gpt2_evaluator.py`

### 一個 sample 經過什麼

1. 原生 GPT-2 tanh-GELU 跑一次，作為 activation replacement sensitivity。
2. 每層暫時換成 exact-erf GELU 跑一次，這才是 Hermite 的 reference。
3. 512、8192、32768 Hermite 各跑一次。
4. 每層記錄 local GELU error、accumulated activation drift、`c_proj` 後的
   MLP output drift；最後記錄 logits、KL、Top-1、Top-10 與 NLL。

### 結果在哪裡

- `results/matched_gpt2_llama_hermite/model_evaluation/gpt2-*.jsonl`
- `results/matched_gpt2_llama_hermite/model_evaluation/summary.json`

`gpt2-run-identity.json` 使用 v5 schema；除了 protocol SHA、模型、
manifest、config/LUT
與 evaluator/metrics implementation source hashes，也綁定 Python、
PyTorch、Transformers、NumPy、編譯器版本，以及實際載入的 native Hermite
evaluator binary hash。每一筆 JSONL row 都保存同一個 run identity hash。
這次正式重算的四個檔案共 5,185 rows，identity mismatch 是 0。若長跑中斷後
runtime 或 native binary 改變，resume 會拒絕把新舊 rows 混在一起。

## #25：LLaMA up branch 與 gated error scaling

### Code 在哪裡

- 原始 hook：`python_pipeline/formal/evaluate_llama_swiglu.py`
- 真實 tensor 擷取：
  `python_pipeline/formal/capture_llama_up_branch.py`
- 分析：`python_pipeline/formal/up_branch_analysis.py`
- 測試：`python_pipeline/tests/test_up_branch_analysis.py`

### 為什麼 product/local ratio 不是固定的「改善率」

每個位置都滿足：

```text
product error = local SiLU error × 同一位置的 up value
```

因此 ratio 是「被 error 位置加權後的 up RMS」。把 up 放大 2 倍，product
error 也會放大 2 倍；shuffle 與 deliberately aligned conditions 用來確認
誤差位置是否剛好落在較大或較小的 up 值。

正式分析不能只從既有 RMSE 倒推 up。capture 會在 LLaMA 的 `act_fn`、
`up_proj` 與 `down_proj` 邊界取得同一次 forward 的 local error、shared up
與 product，然後把真實 trace 交給 scale、shuffle、alignment 分析。

### 結果在哪裡

- `results/matched_gpt2_llama_hermite/up_branch/summary.json`

## #26：WikiText-2、LAMBADA-1000、PTB-1000

### Code 與 manifest

- `python_pipeline/formal/evaluation_manifests.py`
- `data/evaluation/wikitext2_test_manifest.json`
- `data/evaluation/lambada_validation_1000_manifest.json`
- `data/evaluation/ptb_test_1000_manifest.json`

PTB 保存原始 line index、selection seed、selection order、text hash 與整份
manifest hash。兩個模型吃相同 source text，但各自 tokenizer 的 token count
分開記錄。

## #27：四組 factorial MLP 實驗

### Code 在哪裡

- `python_pipeline/formal/factorial_mlp_study.py`
- `python_pipeline/tests/test_factorial_mlp_study.py`

### 四組是什麼

- GELU MLP：GELU，無 gate。
- SiLU MLP：SiLU，無 gate。
- GEGLU：GELU × up。
- SwiGLU：SiLU × up。

同一 seed 的 gate/up inputs 配對使用，並跑 parameter-matched、
width-matched、0.5×/1×/2× input scales 與三個 budgets。結果是連續 effect
size，不設任意 10% 通過線。這裡不是直接抽 gate/up 值：每個 seed 先抽
`512 × 768` input，再乘 variance-preserving gate/up projection matrices，
通過四種 MLP，最後經完整的 `hidden_width × 768` down-projection matrix；
不是用單一向量把整個 MLP output 壓成 scalar。95% 區間是對 paired seed
的 mean 做 5,000 次 bootstrap，不是把 seed 分布的 2.5/97.5 percentile
誤叫 CI。

## #28：corpus-conditioned signed bias

### Code 在哪裡

- `python_pipeline/formal/signed_bias_analysis.py`
- `python_pipeline/tests/test_signed_bias_analysis.py`

### 看什麼

每筆 sample 保留 signed ΔNLL，再分 positive/negative/zero、median、10%
trimmed mean，並分別計算 signed activation error 與 absolute activation
error 的關係。ΔPPL bootstrap 每次都先用 `sum(loss) / sum(label_count)`
得到配對的 token-weighted NLL，再算 `exp(candidate NLL - baseline NLL)-1`，
所以輸出是相對 ΔPPL，且長 sequence 的有效 next-token labels 不會和短
sequence 被錯誤地給相同權重。相關分析使用能正確處理 ties 的 Spearman
rank correlation。protocol 預先固定 `|ΔNLL| ≤ 1e-6` 為 near-zero，
另外輸出三個 budget 的 CI 方向一致性、WikiText-2/LAMBADA/PTB 的 18 個
corpus contrasts，以及 GPT-2 12 層、LLaMA 32 層的 signed/absolute drift。
layer/token follow-up 明確標為 exploratory，保留所有 effect sizes 且不做
顯著性挑選。

## #29：matched proof cost

### Code 在哪裡

- orchestration：`python_pipeline/formal/matched_proof_cost.py`
- 既有 production boundary：
  `python_pipeline/formal/run_silu_proof_matrix.py`
- 測試：`python_pipeline/tests/test_matched_proof_cost.py`

### 公平條件

GELU/SiLU 使用相同 input tensor/hash、input count、domain、budget、packed4
layout 與 Rust build。順序交錯，保留一筆 cold 與五筆 warm。每筆都經過
MockProver、production proof 與 independent verifier。resume 前會比對
input/config/LUT/witness/prover-source hashes，不能把舊 measurement 混進
新的 proof artifacts。每筆 measurement 另外保存 exact
`params.bin`、`vk.bin`、`proof.bin`、`public_instances.json` 路徑與 hash；
只要缺檔、多檔或 hash 不同，都不能 resume。摘要保留五次 warm prove 的
原始秒數、median、Q1、Q3、IQR，以及 verify、總 prover 時間、RSS 和各類
artifact 大小，避免只報一個容易受系統抖動影響的時間。每筆 run identity
也綁定 Cargo/rustc 版本與該次實際執行的 compiled mock/prover/verifier
binaries hashes。

## #30：budget frontier

### Code 在哪裡

- `python_pipeline/formal/budget_frontier.py`

### 結果不是單一 winner

它分別回答：

- 最小且通過 model stability gate 的 budget。
- 最高 fidelity budget。
- 512→8192 與 8192→32768 多花多少成本、減少多少誤差。
- 哪些 budget 在 model quality、local/MLP/logits relative L2、controlled
  RMSE、prove/verify/total time、RSS、LUT/params/VK/proof/public-instance
  儲存空間的共同比較下屬於 Pareto non-dominated。

## #31–#32：bundle、production run 與 audit

### Code 在哪裡

- `python_pipeline/formal/assemble_matched_study.py`
- `python_pipeline/tests/test_matched_bundle.py`

### 最後從哪裡讀結果

- 中文報告：
  `results/matched_gpt2_llama_hermite/bundle/REPORT.zh-TW.md`
- machine-readable 總表：
  `results/matched_gpt2_llama_hermite/bundle/summary.json`
- 圖與原始資料：
  `results/matched_gpt2_llama_hermite/bundle/charts/`

報告會保留失敗或不利結果。`experiment_complete` 只代表所有預定 arms 都有
有效 artifact 或 auditable failure，不代表結果一定通過 stability gate。

## 這次 production run 實際得到什麼

- protocol SHA-256：
  `76e421eadc01c98a17b618728f1af82f87fc3a0b4eee37c4dbf21355ece36605`
- 依 signed relative PPL non-degradation gate，六個 model/corpus cells
  全部通過的最小 budget：`512`。
- 受控 GELU total RMSE（512/8192/32768）：
  `2.32832e-4 / 6.95900e-7 / 3.99378e-8`。
- 受控 SiLU total RMSE：
  `2.86497e-4 / 1.13249e-6 / 1.01989e-7`。
- 真實 LLaMA capture 的 product/local RMS ratio：LAMBADA `0.461876`、
  PTB `0.427036`、WikiText-2 `0.446877`，三語料合併為 `0.445304`。
  但合併 trace 的 magnitude-aligned 變成 `1.37582`，4× up 變成
  `1.78122`，證明它不是 SwiGLU 固定提供的誤差折扣。每個語料各用
  8 samples × 32 layers × 每層 2048 positions，並另外輸出大誤差位置與
  `|error|` quintile 的條件分布。
- warm proof median（GELU / SiLU）在 budget 512 是
  `0.585 / 0.577 s`，IQR `0.028 / 0.041 s`；8192 是
  `2.432 / 2.477 s`，IQR `0.022 / 0.012 s`；32768 是
  `7.443 / 7.481 s`，IQR `0.032 / 0.016 s`。36/36 都通過獨立 verifier；
  同 budget 的 activation 差距遠小於 budget 差距。
- 四組 factorial 的 down-projection shape 是完整
  `intermediate_width × 768`，exact/candidate/down outputs 全部是 FP32。
  parameter-matched、1× input 的 interaction 在 512/8192/32768 分別是
  `7.33550e-7 / 6.07134e-9 / -4.47726e-9`；方向會隨 regime 改變，
  所以不能寫成「SwiGLU 一定抑制誤差」。
- GPT-2 原生 tanh-GELU 相對 exact-erf GELU 的分析已補齊 12 層：
  同時保存 local GELU、accumulated GELU、MLP output 與最終 logits error，
  因此 aligned layerwise 表不再只有 LLaMA 的 MLP output。
- 18 個 corpus-level signed-bias groups 的 Spearman 係數約在
  `-0.0876` 到 `+0.0785`，目前沒有強相關證據可把 activation error
  單獨當成 ΔPPL 的預測器。跨 budget 方向中，LLaMA WikiText-2 是
  512 正、8192 不確定、32768 負，為唯一明確不一致的 model/corpus；
  LLaMA PTB 三個 budget 則都是正。
- 三個 budget 都是 Pareto non-dominated，沒有 universal winner。若優先
  proof/storage，建議 512；若要大幅降低最大模型偏移又不採最高成本，
  8192 是中間折衷；若只優先 fidelity，則是 32768。
- 正式流程完成後立刻依原順序再執行八個 stage；八個都顯示
  `[Resume] ... already complete`，確認 final artifacts、implementation
  identity 與 dependency closure 一致。
- 三組完整 LLaMA signed capture、三組 8-sample up-branch capture 與 GPT-2
  全部使用 v4 runtime identity 重跑。它們共同綁定 PyTorch `2.12.1`、
  Transformers `5.13.0`、NumPy `2.4.6`，以及 native evaluator binary
  SHA-256
  `b2293e9759aa3e5922de515a6cb396b49d20b502c5399dd74501ed5c5c346b4a`。
  新舊 model summary 逐 byte 相同，表示這次 identity 加固沒有改變研究數值。

完整數字、paired confidence intervals 與可研究的特殊現象，直接讀：

```text
results/matched_gpt2_llama_hermite/bundle/REPORT.zh-TW.md
```

## 已知限制（讀論文結論前要知道）

既有 LLaMA v2 full-model records 保存每一筆 ΔNLL 與 absolute activation
error，但沒有保存 signed activation error；因此這次用新版 instrumentation
對三個完整 manifest 逐筆補跑 signed capture。每筆 sample、每層固定取
256 個等距 activation positions，並綁定 manifest/model/tokenizer/config/LUT
hash、完整 capture-producer implementation hashes、runtime versions 與
實際 native evaluator binary hash。這讓 corpus-level
signed correlation 與逐層 drift 有完整 sample coverage，但仍是
deterministic sampled estimator，不冒充對每個 activation element 的 exact
mean。另有每個 corpus 8-sample、每層 2048 positions 的 real up-branch
trace，專門驗證 `product_error = local_error × up` 與 up-scale 機制。
