# Research Handover: ZK-Friendly GELU Approximation

這個 repo 是給後續接手者復刻實驗用的乾淨入口。它不是完整歷史備份，而是把目前研究主線需要的程式、設定、metadata 與結果摘要集中在一起。

## 這份 Repo 是什麼

本 repo 的目標是讓接手者可以：

1. 理解本研究的主要實驗流程。
2. 從 canonical experiment 重新產生 config、LUT 與 witness。
3. 在 WSL/Rust/Halo2 端重新執行 prover 與 verifier。
4. 對照已整理的主要實驗結果。

若需要重現實驗，請用 `canonical_experiments/` 裡的 config 與 input，照 `QUICKSTART.md` 或 `EXPERIMENT_REPRODUCTION.md` 重新產生需要的檔案。

## 研究主線

本研究目標是在 ZKML / Halo2 環境中，對 GPT-2 的 GELU activation 建立可驗證且成本較低的近似方法。

核心方法：

```text
Hermite cubic interpolation + LUT + range check table
```

主要比較方向包含：

- exact-erf GELU 與 tanh-approx GELU 的差異。
- Hermite-LUT table budget 對 approximation error 的影響。
- Halo2 row packing 對 rows、k、proving time、verification time 與 proof size 的影響。
- 和 ZKTorch exact-erf GELU 對照時的注意事項。

## 資料夾內容

```text
research_handover/
├── README.md
├── QUICKSTART.md
├── CONFIG_GENERATION.md
├── EXPERIMENT_REPRODUCTION.md
├── ENVIRONMENT.md
├── python_pipeline/
│   └── formal/
├── scripts/
├── rust_halo2/
│   ├── Cargo.toml
│   ├── Cargo.lock
│   ├── src/
│   └── scripts/
├── zktorch_experiment/
├── canonical_experiments/
└── results/
    ├── README.md
    ├── activation/
    ├── row_packing/
    └── gpt2_eval/
```

## 建議閱讀順序

1. 讀 `README.md`
   - 先確認這份 repo 的定位與主線。

2. 讀 `ENVIRONMENT.md`
   - 確認 Windows Python / conda / WSL / Rust 環境。

3. 讀 `QUICKSTART.md`
   - 這是主要操作文件。請沿著同一份文件完成 input、config、LUT、witness、prover 與 verifier，不需要中途切換到其他文件。

4. 讀 `EXPERIMENT_REPRODUCTION.md`
   - 如果要對應論文第四章重跑主要實驗，從這裡看每個實驗的目的、流程與對應表格。

5. 選用：讀 `CONFIG_GENERATION.md`
   - 只有要建立不同 input、table budget 或 fixed-point 參數的新實驗時才需要查閱。

6. 需要重跑 ZKTorch proof 時，讀 `zktorch_experiment/README.md`
   - 依固定 upstream commit 建立 ZKTorch，安裝 WikiText-2 experiment bundle，再執行 sf8 cold/warm runs。

7. 看 `canonical_experiments/`
   - 正式主線實驗設定與固定 input。

8. 看 `results/`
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

完整論文實驗重現請看：

```text
EXPERIMENT_REPRODUCTION.md
```

## 重要注意事項

- GPT-2 原生 GELU 是 tanh approximation。
- ZKTorch 對照實驗主要用 exact-erf GELU。
- 和 ZKTorch 比較時，請使用 `baseline_activation=erf`，避免 tanh/erf activation-form drift。
- `proof size`、`vk.bin`、`params.bin` 是不同 artifact。
- first run 會產生 SRS/params；cached run 會讀取既有 `params.bin`。
- `keygen time` 指 circuit proving/verifying key generation，不是 SRS generation。
- 大型 generated artifacts 目前沒有全部放進這個交接包，例如 `witness.json`、`lut.json`、`proof.bin`、`params.bin`，請用 config 和指令重新產生。




