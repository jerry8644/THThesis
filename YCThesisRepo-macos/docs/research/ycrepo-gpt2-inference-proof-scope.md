# YCRepo GPT-2 推論與 proof 範圍確認

日期：2026-07-28

## 結論

YCRepo **有執行完整 GPT-2 language-model forward pass 的經驗性評估**：
它載入 `GPT2LMHeadModel`，把 12 個 transformer blocks 的 GELU 都換成
Hermite-LUT GELU，再讓模型其餘的 attention、projection、residual、
normalization 與 LM head 照原本 PyTorch 路徑繼續執行，最後比較 logits、
NLL、perplexity、KL divergence、Top-k overlap 與 last-token Top-1。

但 YCRepo **沒有把整個 GPT-2 放進 Halo2，也沒有產生完整 GPT-2 inference
proof**。Halo2 proof 的範圍只是 standalone GELU/Hermite activation
算術：輸入分解、LUT lookup、range checks、Hermite interpolation identity
與 remainder。

所以最精確的描述是：

> YCRepo 做的是「完整 GPT-2 forward 的 model-level 行為評估，
> 介入內容只有 all-layer GELU replacement」；proof 則仍停在
> standalone GELU activation boundary。

這和目前 LLaMA-2 第二個實驗屬於同一類設計，不是 full-model ZK proof。

## 1. GPT-2 model-level 評估實際做了什麼？

評估器載入完整 Hugging Face `GPT2LMHeadModel`，預設 `patch_layers=all`：

- [載入模型、取得全部 layer 並建立 Hermite evaluator](../../python_pipeline/formal/evaluate_gpt2_zk_gelu.py#L397-L415)
- [`all` 被解析成模型的所有 transformer blocks](../../python_pipeline/formal/evaluate_gpt2_zk_gelu.py#L100-L107)

baseline 與 patched run 都呼叫完整的 `model(**encoded).logits`：

- [baseline 完整 forward](../../python_pipeline/formal/evaluate_gpt2_zk_gelu.py#L202-L229)
- [patched 完整 forward](../../python_pipeline/formal/evaluate_gpt2_zk_gelu.py#L232-L282)

實際替換點是每個 block 的 `block.mlp.act` forward hook。patched hook
在選定 layer 回傳 `zk_gelu(hook_in[0])`，因此取代 GELU 輸出；其他模型
operation 沒有被改寫：

- [逐層註冊 GELU hook 與回傳 Hermite-LUT 結果](../../python_pipeline/formal/evaluate_gpt2_zk_gelu.py#L244-L272)

每筆輸入會先跑 baseline，再跑 patched model，之後比較完整模型輸出：

- [baseline／patched 配對執行與 NLL、Top-1 計算](../../python_pipeline/formal/evaluate_gpt2_zk_gelu.py#L285-L330)
- [彙總 logits、KL、Top-k、Top-1、NLL 與 PPL](../../python_pipeline/formal/evaluate_gpt2_zk_gelu.py#L333-L394)

因此這確實是完整 GPT-2 forward 的輸出品質評估，但不是 autoregressive
generation loop，也不是完整模型電路化。

## 2. 保存下來的正式 model-level 結果

目前 handover snapshot 中保存的 Hermite-LUT model-level 結果使用：

- model：`my_local_gpt2`
- tokenizer：`gpt2`
- sequence 上限：64 tokens
- baseline activation：exact-erf GELU
- patched activation：Hermite-LUT GELU
- patched layers：0–11，亦即 GPT-2 small 的全部 12 層
- Hermite budget：512，step size 0.25

證據：

- [WikiText-2 結果的設定與全部 12 層](../../results/gpt2_eval/gpt2_wikitext2_erf_baseline_full_eval.json#L1-L35)
- [LAMBADA1000 結果的設定與全部 12 層](../../results/gpt2_eval/gpt2_lambada1000_erf_baseline_eval.json#L1-L35)

WikiText-2 保存結果包含 2,185 samples、113,711 個 next-token positions：

- token-weighted PPL：`72.3447830613 → 72.3141813190`
- 相對變化：約 `-0.04230%`
- last-token Top-1 match：`0.996796339`

來源：[WikiText-2 aggregate](../../results/gpt2_eval/gpt2_wikitext2_erf_baseline_full_eval.json#L36-L55)

LAMBADA1000 保存結果包含 1,000 samples、62,985 個 next-token positions：

- token-weighted PPL：`90.0036129339 → 89.9222858354`
- 相對變化：約 `-0.09036%`
- last-token Top-1 match：`0.999`

來源：[LAMBADA1000 aggregate](../../results/gpt2_eval/gpt2_lambada1000_erf_baseline_eval.json#L36-L55)

負的 PPL 變化只能解讀為本次 patched run 的 PPL 略低，不能據此宣稱
Hermite-LUT 普遍改善模型。

### Baseline 的重要限制

這裡的主要 baseline 是 **exact-erf GELU GPT-2**，不是 Hugging Face
GPT-2 原生的 tanh-approximate GELU。專案 README 明確要求使用
`baseline_activation=erf`，目的是避免把 tanh／erf 定義差異算成 Hermite
approximation 誤差：

- [README 的 activation 注意事項](../../README.md#L74-L78)
- [baseline hook 如何把 GELU 改成 exact-erf](../../python_pipeline/formal/evaluate_gpt2_zk_gelu.py#L184-L187)

因此主實驗比較的是：

```text
同一個 GPT-2 weights + exact-erf GELU
vs.
同一個 GPT-2 weights + Hermite-LUT exact-erf GELU
```

而不是嚴格的「原生 GPT-2 tanh GELU vs Hermite GELU」。

## 3. Halo2 proof 到底證明什麼？

Rust prover 只載入 LUT 與 GELU witness，然後建立 `FullCircuit`：

- [prover 載入 LUT／witness 並建立 FullCircuit](../../rust_halo2/src/bin/production_prover.rs#L47-L84)
- [用該 activation circuit 產生及驗證 proof](../../rust_halo2/src/bin/production_prover.rs#L122-L177)

`FullCircuit` 的資料結構只有 LUT rows 與 activation witness rows，沒有
GPT-2 weights、attention tensors、linear-layer weights、embeddings 或
LM-head outputs：

- [FullCircuit 結構](../../rust_halo2/src/circuits/full_circuit.rs#L25-L76)

其 constraints 包含：

1. LUT parameter lookup；
2. offset 與 remainder range checks；
3. remainder decomposition；
4. activation input decomposition；
5. cubic Hermite interpolation identity。

來源：[FullCircuit constraints](../../rust_halo2/src/circuits/full_circuit.rs#L131-L247)

沒有 constraints 的項目包括：

- token／position embedding；
- QKV projection 與 attention；
- softmax；
- MLP linear projections；
- layer normalization；
- residual connections；
- LM head；
- 完整 GPT-2 logits 或 next-token computation。

因此 `FullCircuit` 中的 **Full** 是「完整 GELU/Hermite 子電路」，不是
「完整 GPT-2 model circuit」。

## 4. 三種容易誤解的 `full`

| 名稱 | 實際意思 | 不是什麼 |
|---|---|---|
| `gpt2_*_full_eval.json` | 對保存 corpus 跑完整 GPT-2 PyTorch forward 並比較模型輸出 | 不是 full-model proof |
| Rust `FullCircuit` | 包含完整 GELU/Hermite lookup、range、decomposition、interpolation constraints | 不是 GPT-2 circuit |
| `*_full_layer` | 對單一 GELU layer tensor 的全部 scalar values 建 witness／計算 proof rows | 不是 12 層 GPT-2 proof |

`full_layer` artifact 的 metadata 指向 `layer_0_input.npy`，共有 122,880
個 activation scalars：

- [full-layer approximation metadata](../../canonical_experiments/hermite_erf_budget8192_full_layer/approximation_metadata.json#L1-L23)
- [full-layer circuit rows 說明](../../canonical_experiments/hermite_erf_budget8192_full_layer/run_commands.md#L91-L104)

主線 extreme proof input 則是 WikiText-2 sample 120、layer 2 的單一
`[1, 64, 3072]` tensor，共 196,608 個 GELU inputs：

- [canonical GPT-2 activation input metadata](../../canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/input.metadata.json#L1-L18)

這再次說明 proof witness 來自 GPT-2 activation，但 proof 並未包含
產生這些 activation 的完整 GPT-2 computation。

## 5. 和 LLaMA-2 第二個實驗的關係

兩者的核心設計相同：

```text
完整原模型 forward
    └─ 只替換所有 activation
       └─ 比較下游 logits／PPL／ranking

獨立 activation Halo2 circuit
    └─ 只證明 Hermite-LUT activation 算術
```

差異如下：

| 面向 | YCRepo GPT-2 | LLaMA-2 第二實驗 |
|---|---|---|
| 模型介入 | 12 層 GELU 全部替換 | 32 層 SiLU 全部替換 |
| baseline | exact-erf GELU；不是 GPT-2 原生 tanh GELU | LLaMA 原生 SiLU |
| 保存的 model-level Hermite budgets | 512 | 512、8192、32768 |
| corpora | WikiText-2 2,185 prompts、LAMBADA1000 | 同樣兩組 corpus |
| 中間觀察點 | GELU local／accumulated drift、logits | SiLU local／accumulated、SwiGLU product、MLP output、logits |
| 統計 | PPL、KL、Top-k、last-token Top-1 | 另加入配對 CI 與標準 LAMBADA last-word accuracy |
| proof boundary | standalone GELU Hermite | standalone SiLU Hermite |
| full-model proof | 無 | 無 |

LLaMA 報告也明確說明 proof 不含 SwiGLU、projection、attention 或完整模型：
[LLaMA proof scope](../../results/llama_silu_swiglu_eval/REPORT.zh-TW.md#L67-L75)。

所以 LLaMA 第二實驗不是降低到 YCRepo 以下，而是延續 YCRepo 的
「all-layer activation intervention + full-model empirical evaluation +
standalone activation proof」分工，並把 model-level 評估做得更完整。

## 6. 重現性 caveat

目前 handover snapshot 的 GPT-2 result artifacts 足以證明上述實驗曾執行，
但完整重跑仍有兩個問題：

1. 結果檔只記錄本地路徑名稱 `my_local_gpt2`，沒有 checkpoint revision
   或 weights hash；環境文件也說重跑通常需要未納入 handover 的本地模型
   目錄。[環境說明](../../ENVIRONMENT.md#L23-L35)
2. `evaluate_gpt2_zk_gelu.py` import
   `formal.zk_simulated_gelu.ZkSimulatedGELU`，但本 snapshot 中沒有保存
   `zk_simulated_gelu.py`。因此不能只靠目前 handover snapshot 完整稽核
   Python evaluator 內部每一個整數運算，也不能原樣重跑。

這些 caveat 影響可重現性與 provenance 完整度，但不改變從保存的 call
path、results 與 Rust circuit 得出的 proof-scope 判斷。
