# Corpus-conditioned token/layer causal attribution 實作結果

## Outcome

研究已完成。budget 512 的六個 Causal Attribution Cohorts 全部重現既有
Population Direction Anchors：

| Model／Corpus | Anchor relative ΔPPL | Causal cohort direction |
|---|---:|:---:|
| GPT-2／WikiText-2 | −0.108636% | negative |
| GPT-2／LAMBADA-1000 | −0.240693% | negative |
| GPT-2／PTB-1000 | −0.139443% | negative |
| LLaMA-2／WikiText-2 | +0.009903% | positive |
| LLaMA-2／LAMBADA-1000 | −0.040973% | negative |
| LLaMA-2／PTB-1000 | +0.063083% | positive |

每格使用 2 個 direction drivers、2 個 counter-drivers 與 2 個 near-zero
controls，共 36 個 samples。每個 sample 執行 forward／reverse ordered layer
interventions，保存每個 next-token NLL 的 layer attribution。

## Main finding

在 outcome-stratified purposive cohort 的 selected examples 中，LLaMA-2
的 corpus sign 差異主要出現在 early-layer signed contributions：

- LAMBADA early contribution：`−7.468473e-04`
- WikiText-2 early contribution：`+6.425778e-04`
- PTB early contribution：`+5.406094e-03`

LAMBADA examples 由 layer 1 的負向 contribution 主導；WikiText-2 的
layers 2、0 為主要正向來源；PTB examples 幾乎由 layer 0 的正向 effect
決定。這支持
activation-dependent signed error 經 SwiGLU up-branch、down projection 與
token-specific loss sensitivity 後形成 corpus-conditioned direction，而不是由
local activation-error magnitude 單獨決定。

GPT-2 三個 corpora 並非共享同一個 dominant layer：LAMBADA 的 early／middle
為負，PTB 三個 regions 都為負，WikiText-2 early 為正但 middle／late 負向
總和反超。因此 selected examples 顯示三種不同 cancellation patterns，
不支持一個 corpus-independent constant bias。

六格 cancellation ratio 為 `70.3%–98.3%`。正負 token effects 大量抵銷，
所以 aggregate sign 不代表所有 tokens 同方向。forward／reverse layer
disagreement 常大於 mean attribution，表示 layer interactions 強；報告因此
保留 order sensitivity，不把兩路平均稱為 exact Shapley。

這些 layers/tokens 是局部因果機制例證，不是 full-corpus layer estimator。
因為每格 6 個 samples 是依既有 outcome strata 選取，研究不能單獨證明
early layers 決定完整 evaluation 的 population aggregate；要識別 population
layer shares 仍需 outcome-independent representative sampling 或
full-corpus interventions。

## Reproducibility finding

既有 Population Anchors 使用混合 execution devices：

- GPT-2 三格：CPU
- LLaMA WikiText-2、LAMBADA：MPS
- LLaMA PTB：CPU

causal runner 逐 cell 匹配 source device。LLaMA 的 WikiText-2 與 LAMBADA
同為 MPS 卻方向相反，因此 device 不是 corpus sign flip 的充分解釋。runner
使用獨立 child processes 執行每個 model-device group，避免 7B FP32 model
在同一 process 由 CPU 切換 MPS 時停滯。

run identity 綁定完整 result-producing modules 與 Population Direction
Anchor source hash；per-model identity 另含實際 execution device。CPU 與 MPS
records 因而具有不同、可驗證的 provenance hashes。

## Validation

- 36/36 records 通過 identity 與 content-hash validation。
- 六格 maximum token attribution completeness residual 均為 `0.0`。
- 對 formal signed-record endpoint 的最大 mismatch 為
  `1.734303e-06`。
- causal cohort directions 6/6 與 Population Direction Anchors 相同。
- targeted causal tests：10/10 通過。
- 完整 Python suite：114/114 通過。
- artifact index：15/15 hashes 通過。

## Artifacts

- 完整研究報告：
  `results/corpus_conditioned_causal_attribution/REPORT.zh-TW.md`
- Machine-readable summary：
  `results/corpus_conditioned_causal_attribution/summary.json`
- Cohort provenance：
  `results/corpus_conditioned_causal_attribution/cohort.json`
- Layer table：
  `results/corpus_conditioned_causal_attribution/layer_contributions.csv`
- Token table：
  `results/corpus_conditioned_causal_attribution/top_tokens.csv`
- Hash index：
  `results/corpus_conditioned_causal_attribution/artifacts.json`

負 ΔPPL 仍只表示 directional bias，不解讀為 pretrained model 改善。
