# Research Handover: ZK-Friendly GELU Approximation

這個資料夾是給後續接手者復刻實驗用的乾淨入口。它不是完整歷史備份，而是把目前研究主線需要的程式、設定、metadata 與結果摘要集中在一起。

## 研究主線

本研究目標是在 ZKML / Halo2 環境中，對 GPT-2 的 GELU activation 建立可驗證且成本較低的近似方法。

核心方法：

```text
Hermite cubic interpolation + LUT + range check table
```

## 資料夾內容

```text
research_handover/
├── README.md
├── QUICKSTART.md
├── ENVIRONMENT.md
├── python_pipeline/
│   └── formal/
├── scripts/
├── rust_halo2/
│   ├── Cargo.toml
│   ├── Cargo.lock
│   ├── src/
│   └── scripts/
├── canonical_experiments/
├── results/
│   ├── activation/
│   ├── row_packing/
│   └── gpt2_eval/
└── archive_index/
```

## 先看哪裡

1. 讀 `ENVIRONMENT.md`
   - 確認 Windows Python / conda / WSL / Rust 環境。

2. 讀 `QUICKSTART.md`
   - 先照最小流程理解如何產 LUT/witness、同步到 WSL、跑 Rust prover/verifier。

3. 看 `canonical_experiments/`
   - 正式主線實驗設定。

4. 看 `results/`
   - 已整理的主要結果。

## 正式主線實驗

目前建議接手者優先理解這幾組：

```text
canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/
canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget8192/
canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget32768/
```

這三組使用同一個 extreme GPT-2 GELU input：

```text
dataset = WikiText-2 raw test
sample_index = 120
GPT-2 GELU layer = 2
token_count = 64
witness count = 196608
observed input min = -36.88050079345703
observed input max = 62.884376525878906
```

## 重要注意事項

- GPT-2 原生 GELU 是 tanh approximation。
- ZKTorch 對照實驗主要用 exact-erf GELU。
- 和 ZKTorch 比較時，請使用 `baseline_activation=erf`，避免 tanh/erf activation-form drift。
- `proof size`、`vk.bin`、`params.bin` 是不同 artifact。
- first run 會產生 SRS/params；cached run 會讀取既有 `params.bin`。
- `keygen time` 指 circuit proving/verifying key generation，不是 SRS generation。
- 大型 generated artifacts 目前沒有全部放進這個交接包，例如 `witness.json`、`lut.json`、`proof.bin`、`params.bin`，請用 config 和指令重新產生。
