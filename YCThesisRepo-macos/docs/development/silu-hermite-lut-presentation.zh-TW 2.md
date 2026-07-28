# Hermite LUT 移植到 SiLU：成果報告簡報底稿

> 使用方式：每個 `##` 代表一頁投影片。頁面只放簡報需要的主訊息；完整數據與實作細節請回看 `silu-engineering-port-notes.md` 及 canonical experiment artifacts。
>
> 報告狀態：activation-level engineering port 與後續完整
> LLaMA-2-7B／SwiGLU model-level evaluation 均已完成。模型結果詳見
> `results/llama_silu_swiglu_eval/REPORT.zh-TW.md`。

## 第 1 頁｜我們完成了什麼？

### 將既有的 Hermite-LUT／Halo2 流程移植到 SiLU

- 原本流程是為 GELU 設計
- 現在改成可以處理原生 SiLU 模型的輸入
- 已完成從輸入擷取、LUT、witness 到 proof verification 的 activation-level pipeline

**一句話重點：**不是只換一條公式，而是把整條可驗證計算流程接到 SiLU 上。

## 第 2 頁｜為什麼要做這個移植？

### SiLU 是 LLaMA 類模型的重要 activation

- LLaMA 的 gated MLP 使用 SiLU
- 若要研究 ZKML 中的 SiLU，不能直接沿用 GPT-2／GELU 的輸入與範圍假設
- 因此需要用原生 SiLU 模型重新取得實際 activation input

**報告重點：**我們保留原本 Hermite-LUT 的證明架構，改寫 activation 相關部分。

## 第 3 頁｜原本的流程與移植後的流程

### 原本：GELU pipeline

```text
GPT-2 input → GELU input → GELU LUT → witness → Halo2 proof
```

### 現在：SiLU pipeline

```text
LLaMA gate_proj output → SiLU LUT → witness → Halo2 proof
```

模型的 projection、attention 與其他運算沒有被改動；這次移植聚焦在 SiLU activation 本身。

## 第 4 頁｜SiLU 在這裡怎麼被近似？

### 先用精確 SiLU 產生 LUT，再用 Hermite interpolation 近似

```text
SiLU(x) = x · sigmoid(x)
```

LUT 每一列記錄一個區間的：

- 左右端點函數值
- 左右端點斜率

輸入落在某個區間後，電路只需要查表，並用三次 Hermite interpolation 算出近似值。

**一句話重點：**把複雜的非線性函數，轉成 LUT 加上可驗證的整數運算。

## 第 5 頁｜這次主要改了哪些地方？

### 把 activation 相關邏輯集中管理

- 新增共用的 `ActivationSpec`
- LUT generator 與 witness generator 使用同一份 SiLU 定義
- 保留舊的 GELU command，避免破壞既有實驗
- Rust circuit 改成 activation-neutral，不需要再做一套 SiLU circuit

**解決的問題：**避免 LUT 產生的是 SiLU，但 witness 或驗證仍然偷偷使用 GELU。

## 第 6 頁｜輸入不是隨便取的

### 從原生 LLaMA 的 SiLU 前一層取得真實輸入

```text
WikiText-2
    ↓
LLaMA-2-7B
    ↓
mlp.gate_proj output
    ↓
SiLU input
```

- 掃描所有 32 個 transformer layers
- 記錄每個 sample／layer 的輸入範圍
- 選擇 range 最大的 tensor 作為 canonical proof input
- extract 時重新 replay，確認輸入範圍一致

**為什麼重要：**LUT 的 domain 必須來自真正的 SiLU input，而不是沿用 GELU 的假設。

## 第 7 頁｜目前完成的 canonical activation-level experiment

### 實驗設定

- Model：LLaMA-2-7B base checkpoint
- Dataset：WikiText-2 raw-v1 test
- Scan：2,891 個 usable samples、32 layers、每筆最多 16 tokens
- SiLU input domain：`[-128, 128)`
- LUT budget：32,768 intervals
- Circuit layout：packed4

這一階段的目標是確認：SiLU 的 LUT、witness 與 Halo2 circuit 可以完整接通。

## 第 8 頁｜Activation approximation 結果

### Hermite-LUT 與精確 SiLU 的差異很小

在 canonical input 上：

- 最大絕對誤差：約 `4.66 × 10⁻⁷`
- 平均絕對誤差：約 `1.23 × 10⁻⁷`
- RMSE：約 `1.47 × 10⁻⁷`

工程 guard `max error < 0.01` 通過。

> 這個 guard 只是確認移植沒有明顯壞掉，不代表「最佳近似」或模型等價。

## 第 9 頁｜Proof pipeline 已經接通

### 同一份 SiLU witness 通過三層檢查

1. MockProver：檢查 lookup、decomposition、Hermite identity 與 remainder
2. Production prover：產生真正的 Halo2 proof
3. Independent verifier：在另一個 process 重新驗證 proof artifacts

canonical packed4 run 的結果：

- circuit：`k = 16`
- witness count：176,128
- proof generation：約 10.6 秒
- independent verification：約 0.14 秒
- proof size：11,680 bytes

## 第 10 頁｜這個 proof 到底證明什麼？

### Proof 邊界是 standalone SiLU

Proof 證明的是：

```text
fixed-point input
→ LUT lookup
→ Hermite integer computation
→ quotient / remainder
→ public input-output consistency
```

Proof 不包含：

- SwiGLU multiplication
- up／down projection
- attention
- 完整 LLaMA inference

**這個界線要講清楚：**模型層級影響需要另外做 empirical evaluation，不能直接說成被 proof 證明。

## 第 11 頁｜完整 model-level evaluation 已完成

### 同一個 LLaMA-2-7B baseline，比較三種 Hermite budgets

- WikiText-2：完整 2,185 samples
- LAMBADA：固定 1,000 samples
- 所有 32 層都改成 circuit-faithful Hermite evaluator
- budgets：512、8,192、32,768
- 三組都完成 standalone SiLU proof 與 independent verification
- 三組在兩個 corpora 都通過 model-quality non-degradation gate

## 第 12 頁｜模型評估回答了什麼？

### LUT 近似會影響模型，但 8,192 以上已非常接近 native

| corpus | budget | 相對 PPL 變化 | Top-1 agreement |
|---|---:|---:|---:|
| WikiText-2 | 512 | +0.009903% | 0.997254 |
| WikiText-2 | 8,192 | -0.000010% | 1.000000 |
| WikiText-2 | 32,768 | -0.000008% | 1.000000 |
| LAMBADA | 512 | -0.040973% | 0.995000 |
| LAMBADA | 8,192 | -0.000201% | 1.000000 |
| LAMBADA | 32,768 | -0.000023% | 1.000000 |

LAMBADA 標準 last-word accuracy 在 native 與三組 Hermite arms 都是
`0.46`。512 通過門檻但仍有可測差異；8,192 與 32,768 的模型品質已
幾乎和 native 相同。

## 第 13 頁｜現在可以下的結論

### 工程主設定建議使用 budget 8,192

- Hermite-LUT 的核心電路不必為 SiLU 重寫
- 512 的 LUT 最小且通過 gate，但完整模型差異最明顯
- 8,192 在兩個 corpora 都有 100% Top-1 agreement，品質／成本較平衡
- 32,768 的 activation error 最小，但任務品質沒有顯示相對 8,192 的
  實質收益
- 這是固定模型、資料與 64-token protocol 下的結論，不宣稱普遍最佳
- proof 仍只涵蓋 standalone SiLU；SwiGLU 與完整 LLaMA 是 empirical
  evaluation，不是 proof claim

## 第 14 頁｜收尾

### 從 GELU 到 SiLU，完成的是一條可重用的 pipeline

```text
原生模型輸入
→ activation-specific LUT
→ circuit-faithful witness
→ Halo2 proof
→ model-level effect evaluation
```

五個步驟都已完成；model-level 結果、proof cost、逐層誤差與 hashes
已整理成可重現的最終 result bundle。

**最後一句：**這次工作的重點不是單純把 GELU 名稱改成 SiLU，而是把 SiLU 重新接進一條可重現、可驗證、可延伸的研究流程。

## 附錄｜資料與程式位置

- 移植開發筆記：`docs/development/silu-engineering-port-notes.md`
- canonical experiment：`canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4/`
- SiLU activation spec：`python_pipeline/formal/activation_spec.py`
- LUT generator：`python_pipeline/formal/gen_activation_params.py`
- input capture：`python_pipeline/formal/collect_llama_silu_inputs.py`
- proof runner：`rust_halo2/src/bin/production_prover_packed4.rs`
- 後續 model evaluation 筆記：`docs/development/silu-swiglu-model-evaluation-notes.md`
