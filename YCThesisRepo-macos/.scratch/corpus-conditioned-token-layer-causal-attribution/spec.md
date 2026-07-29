# Corpus-conditioned token/layer causal attribution study

Status: ready-for-agent

## Problem Statement

現有 formal evidence 已確認 Hermite-LUT budget 512 在 GPT-2／exact-erf
GELU 的 WikiText-2、LAMBADA-1000、PTB-1000 上 relative ΔPPL 皆為負，
但 LLaMA-2／SiLU／SwiGLU 只有 LAMBADA-1000 為負，WikiText-2 與
PTB-1000 為正。現有 signed-bias 與 layerwise drift 報表只提供分布與相關性；
它們無法指出哪些 activation-layer interventions 造成哪些 next-token losses
往正或負方向移動，也無法解釋 GPT-2 為何方向一致、LLaMA-2 為何依 corpus
翻轉。

研究者需要一套可重現、circuit-faithful、能逐 token 加總回 all-layer ΔNLL
的因果 attribution study，並且必須把完整語料的 Population Direction Anchor
與運算昂貴的 Causal Attribution Cohort 清楚分開，避免把探索性 cohort
誤報成 full-corpus 結論。

## Solution

建立一個只針對 budget 512 的 Token/Layer Causal Attribution workflow。
它沿用既有 checkpoints、tokenizers、manifests、64-token cap、FP32 model
execution 與 circuit-faithful Hermite evaluators。每個 cohort sample 先取得
exact-activation baseline 與 all-layer Hermite token losses，再沿兩條固定路徑
逐層加入 Hermite intervention：input-to-output 與 output-to-input。

每一步的 next-token NLL 差就是該路徑下的 layer/token causal increment；
兩條路徑平均後形成主要 Token/Layer Causal Attribution Matrix。每個 token 的
layer contributions 必須精確重建 all-layer ΔNLL；兩條路徑的差異則量化
layer interaction／order sensitivity。

workflow 會從既有完整 per-sample signed records deterministic 地選出
direction drivers、counter-drivers 與 near-zero controls，保存完整 provenance、
可續跑的 per-sample records、machine-readable summary 與繁體中文報告。
報告把 population anchors、cohort causal evidence、observation、mechanism
interpretation 與 limitations 分開，直接回答三個 corpora 及兩種模型路徑的
符號差異，但不把 negative ΔPPL 解讀為模型改善。

## User Stories

1. 身為研究者，我希望凍結 budget 512，以便研究符號差異最大的共同穩定設定。
2. 身為研究者，我希望沿用六個完整 formal model × corpus cells 作為 Population Direction Anchors，以便不重跑或改寫既有正式結果。
3. 身為研究者，我希望 attribution outcome 是 teacher-forced next-token NLL，以便直接分解 relative ΔPPL 背後的 token-weighted loss change。
4. 身為研究者，我希望每個 next-token label 都有 baseline NLL、all-layer Hermite NLL 與 ΔNLL，以便找出 corpus aggregate 的正負 token drivers。
5. 身為研究者，我希望 GPT-2 保持 exact-erf GELU baseline，以便不把 native tanh-GELU replacement drift 混入 Hermite effect。
6. 身為研究者，我希望 LLaMA-2 保持原生 SiLU／SwiGLU 架構，以便不做未訓練過的 activation 或 architecture surgery。
7. 身為研究者，我希望 Hermite intervention 使用既有 circuit-faithful fixed-point evaluator，以便 attribution 描述的 computation 與正式 model evaluation 相同。
8. 身為研究者，我希望 forward ordered path 從第 0 層逐層加入 Hermite，以便取得一條可 telescoping 的 causal decomposition。
9. 身為研究者，我希望 reverse ordered path 從最後一層逐層加入 Hermite，以便檢查主要結論是否依賴單一 layer order。
10. 身為研究者，我希望主要 attribution 是 forward／reverse increments 的平均，以便降低單一路徑任意性。
11. 身為審查者，我希望每個 token 的 layer attribution sum 都重建 all-layer ΔNLL，以便 fail closed 地偵測漏層、錯位或 loss indexing 錯誤。
12. 身為審查者，我希望保留 forward／reverse disagreement，以便看見 layer interactions，而不是用平均把它隱藏。
13. 身為研究者，我希望 cohort selection deterministic 且以既有 signed records 為唯一來源，以便可從 sample identities 重建。
14. 身為研究者，我希望 cohort 包含 aggregate-direction drivers，以便分析造成 population 方向的強貢獻樣本。
15. 身為研究者，我希望 cohort 包含 counter-direction drivers，以便解釋 cancellation 而不是只挑支持結論的例子。
16. 身為研究者，我希望 cohort 包含 near-zero controls，以便區分普遍微小 drift 與真正決定 signed aggregate 的 tokens。
17. 身為審查者，我希望 cohort 報告不可替代 full-corpus anchor，以免 purposive mechanistic sample 被誤當 population estimator。
18. 身為研究者，我希望每個 attribution record 綁定 model revision、tokenizer revision、manifest hash、sample identity、LUT/config hash、protocol hash 與 implementation hash，以便稽核。
19. 身為研究者，我希望 workflow 可安全續跑，以便 LLaMA-2 的長時間 intervention run 中斷後不用重做。
20. 身為審查者，我希望 resume 在任一研究 identity 改變時拒絕既有 records，以免不同實驗被拼接。
21. 身為研究者，我希望 token records 保存 position、token id、可顯示 token、baseline NLL、all-layer ΔNLL 與各層 attribution，以便做語料內診斷。
22. 身為研究者，我希望 summary 報告每個 model × corpus 的正負 token 比例、signed mass、cancellation ratio 與 layer-region contribution，以便比較符號結構。
23. 身為研究者，我希望 summary 列出主要正向與負向 layers，以及每層的 order disagreement，以便辨識穩定 drivers 與 interaction-heavy layers。
24. 身為研究者，我希望 token 分析以模型內 tokenization 為單位，以便不假裝 GPT-2 與 LLaMA token ids 可直接對齊。
25. 身為研究者，我希望報告比較 early／middle／late layer regions，以便在不同 layer counts 的模型間做有限、scale-aware 的結構比較。
26. 身為研究者，我希望報告明示 GPT-2 GELU 與 LLaMA SwiGLU 的 local perturbation path 不同，以便把 activation function、gating 與 pretrained weights 視為共同的 architecture-conditioned mechanism。
27. 身為審查者，我希望所有因果敘述都限制在「固定 inputs 與 model 下切換 activation evaluator」的 intervention，以免把 corpus membership 當成隨機處置。
28. 身為審查者，我希望 negative ΔPPL 仍只被稱為 directional bias，以免宣稱 approximation 改善 pretrained model。
29. 身為研究者，我希望得到 machine-readable cohort、records、summary 與人類可讀報告，以便論文重建與後續圖表使用。
30. 身為開發者，我希望 pure analyzer 可用小型 literal fixtures 驗證，以便不載入大型模型也能測 completeness、selection 與 aggregation。
31. 身為開發者，我希望 model intervention seam 可用 miniature causal LM 驗證 selective layer patching，以便測到真正外部行為而非 mock 私有函式。
32. 身為研究者，我希望正式執行完成後有精確重建命令與 execution metadata，以便在同一環境重現。

## Implementation Decisions

- 新增一個獨立 causal-attribution protocol，只接受共同的 budget 512，並引用既有 matched-study protocol 的 model、corpus 與 numerical identities。
- 新增純資料分析模組，公開 cohort selection、ordered-path attribution 與 study summarization 三個 seams。
- cohort 每個 model × corpus cell 固定選取 direction-driver、counter-driver 與 near-zero 三種 strata；每個 stratum 依 token-weighted sample contribution 排序並以 stable tie-breaker 選取。
- cohort selection 保存完整候選數、選取規則、sample identities、source record hash 及每個 stratum 的 population signed mass，明示它是 mechanistic cohort。
- model runtime 透過 activation-module public forward hooks 選擇要切換的 layers；除選取 layer set 外，其餘 model state 與 input 完全相同。
- GPT-2 intervention 的 exact baseline 是 exact-erf GELU；LLaMA-2 intervention 的 exact baseline 是 native SiLU。
- LLaMA-2 Hermite output 在回到 model 前維持既有 circuit-faithful FP32 model activation path；SwiGLU up branch、multiplication、down projection 與其餘 inference 不改。
- 每個 sample 執行 exact baseline、all-layer Hermite，以及兩條包含所有中間 layer subsets 的 ordered paths；相同 endpoint 只計算一次。
- next-token loss 以 unreduced cross entropy 計算，token index 明確對應 input token position 1..N−1。
- forward path attribution、reverse path attribution與兩者平均全部保存；主要 summary 使用平均值，order disagreement 使用兩路差的絕對值。
- completeness 在 per-token、per-sample 與 cell aggregate 三層驗證；超過固定 absolute/relative tolerance 即拒絕寫出 accepted summary。
- layer regions 依 normalized depth 切成 early、middle、late 三段，避免直接把 GPT-2 layer 11 與 LLaMA layer 31 當作同一尺度。
- token-level summary 同時保存 signed sum 與 absolute sum；cancellation ratio 由兩者推導，不用只報平均值掩蓋正負抵銷。
- run identity 包含 protocol、implementation、model、tokenizer、manifest、LUT/config、numerical path、device 與 runtime；resume 僅接受 exact identity match。
- per-sample record append-only 且自帶內容 hash；summary 只能由完成且 hash-valid 的 records 重建。
- 人類可讀報告以 Population Direction Anchor、cohort coverage、causal results、cross-model interpretation、limitations、reproduction 依序呈現。
- 最終機制解釋使用「activation-dependent signed approximation error × architecture-conditioned propagation × token-specific loss sensitivity」的證據鏈；若 attribution 結果不支持其中任一環，報告保留不利結果而不調整 protocol。

## Testing Decisions

- 好測試只透過公開 analyzer、selector、summarizer 與 CLI contracts 觀察輸出，不 mock 私有 helpers 或模型內部呼叫次數。
- Ordered attribution seam 使用手算 literal loss paths，驗證 forward/reverse increments、平均、per-token telescoping completeness 與 interaction disagreement。
- Cohort selector 使用包含 ties、全同號、缺少 near-zero、不同 label counts 的固定 records，驗證 deterministic selection、stable tie-breaker、stratum coverage 與不重複 sample。
- Study summarizer 使用兩個不同 layer counts 的固定 causal records，驗證 token-weighted signed aggregation、cancellation、normalized layer regions、top drivers 與 population anchor 不被 cohort 覆寫。
- Resume contract 使用臨時 artifact directory，驗證相同 identity 續跑、任一 identity drift fail closed、record hash corruption 被拒絕。
- Selective layer patching 使用現有 tiny／miniature causal-model testing prior art；測試 exact layer set、all-layer endpoint 與 token-loss indexing，不要求大型 checkpoint。
- production smoke 使用每個模型與 corpus 的極小固定 cohort，確認 local checkpoints、budget-512 evaluator、兩條 paths 與 artifact schema 可整合。
- 完成後執行 targeted unit tests、完整 Python test suite、靜態語法／型別可用檢查與 artifact validator。

## Out of Scope

- 重新調整或搜尋 Hermite-LUT budget。
- 對 8,192 或 32,768 做完整 token/layer attribution。
- exact Shapley values 或所有 layer subsets。
- 把 attribution cohort 當作新的 full-corpus ΔPPL estimator。
- 將 corpus membership、文體或語言特徵聲稱為已隨機化的 causal treatment。
- GPT-2 與 LLaMA token ids、raw PPL 或 raw layer numbers 的直接對齊排名。
- activation／architecture replacement、retraining、fine-tuning 或 calibration。
- attention-head、neuron、source-token position 或 vocabulary-logit 級 intervention。
- full-model Halo2 proof；proof boundary仍是 standalone activation。
- 宣稱 negative ΔPPL 是模型品質改善。

## Further Notes

- 既有 Population Direction Anchors 與 paired-bootstrap intervals 保持唯讀。
- 若 cohort 的 summed all-layer direction 與 population anchor 不同，報告必須
  明示 selection limitation；不得擴樣直到得到偏好的符號，除非另立新 protocol。
- 這個研究回答的是「固定 corpus examples 上，Hermite activation
  interventions 透過哪些 layers 改變哪些 token losses」，不是把所有
  corpus difference 化約為單一 activation-error 統計量。
- Canonical vocabulary 與 attribution decision 分別記錄於 project glossary
  與 ADR 0038。
