# ZKTorch WikiText-2 GELU Experiment

這個資料夾保存論文實驗二所需的 ZKTorch experiment bundle 與參考結果。ZKTorch 主程式是第三方專案，因此不直接複製進本 repo；重跑時使用公開 upstream 的固定 commit，再把 bundle 安裝進去。

這份 README 是 ZKTorch proof 重跑指令的唯一操作來源。`EXPERIMENT_REPRODUCTION.md` 只負責說明論文實驗目的、比較設定與參考結果；若兩份文件的操作細節不同，以本文件為準。

## 實驗內容

```text
input = WikiText-2 raw test, sample 120, GPT-2 GELU layer 2
input shape = [1, 256, 768]
input count = 196608
input range = [-36.88050079345703, 62.884376525878906]
activation reference = exact-erf GELU
main setting = sf8, CQ table size 2^15 = 32768
supplementary setting = sf7, CQ table size 2^14 = 16384
```

ONNX 使用 `[1, 256, 768]`，與原始 GELU tensor `[1, 64, 3072]` 具有相同的 `196608` 個 scalar inputs；ZKTorch 在此驗證逐元素 GELU，因此 reshape 不改變輸入值或比較目標。

## 執行環境

ZKTorch proof 與論文 timing 建議在 Linux 或 WSL 內執行。以下第 1 到第 5 節預設 terminal 已位於 Linux/WSL。

交接 repo 不必複製進 ZKTorch。Python 安裝與 challenge 產生工具可以留在交接 repo，直接接收 `--zktorch-root` 指向另一個資料夾。但執行 Python 的環境必須能直接存取該 ZKTorch 路徑：

- ZKTorch 位於 WSL `/home/...`：請在 WSL 執行 `python3`。
- ZKTorch 位於 macOS/Linux：直接在該系統執行 Python。
- 不建議從 Windows Python 操作位於 WSL `/home/...` 的 clone。

Python 工具本身可在 Windows、macOS、Linux 使用；ZKTorch proof timing 則以 Linux/WSL 為準。

## 1. 建立固定版本的 ZKTorch

在 Linux 或 WSL 執行：

```bash
git clone https://github.com/uiuc-kang-lab/zk-torch.git
cd zk-torch
git checkout 63b9c68960f3ca84026d89428dd6d8129e930d53
rustup override set nightly
```

這個 commit 是原實驗 private fork 的 upstream base。執行 GELU proof 所需的 input、ONNX 與設定都包含在本交接 bundle，不需要存取 private fork。

## 2. 安裝 Experiment Bundle

從 WSL 進入本交接 repo root。若交接 repo 位於 Windows 磁碟，可透過 `/mnt/c/...` 進入；不需要把安裝腳本複製到 ZKTorch。

將 `<zktorch-root>` 換成剛 clone 的 ZKTorch 路徑：

```console
python3 scripts/install_zktorch_experiment.py --zktorch-root <zktorch-root>
```

例如 ZKTorch clone 位於 WSL home：

```console
python3 scripts/install_zktorch_experiment.py --zktorch-root /home/<user>/zk-torch
```

這會複製：

```text
experiments/wikitext2_sample120_layer2_gelu/
scratch/gelu_quant_error.py
```

安裝工具也會將 `kstring` 固定為原實驗驗證過的 `2.0.2`。公開 commit 的 `Cargo.lock` 目前記錄 `kstring 2.0.4`，但該版本要求比原實驗使用的 `rustc 1.89.0-nightly` 更新的編譯器，因此若不固定版本會在編譯前失敗。

若 bundle 已經安裝完成、只需要手動修復依賴，請在 ZKTorch root 執行：

```console
cargo update -p kstring --precise 2.0.2
```

可用以下指令確認：

```console
cargo check --release --bin zk_torch --features fold
```

## 3. 準備 challenge_0018

sf7 與 sf8 設定都使用：

```text
ptau_path = challenge_0018
pow_len_log = 18
loaded_pow_len_log = 18
```

原實驗檔案大小為 `100663424` ，它超過一般 GitHub 100 MB 單檔限制，因此不放在這個 repo。若沒有另外取得該檔案，請在能存取 ZKTorch root 的同一個環境安裝 Node.js 與 `snarkjs`：

```console
node --version
npm --version
npm install -g snarkjs
snarkjs --version
```

接著仍從交接 repo root 執行 Python 工具；腳本不需要複製到 ZKTorch：

```console
python3 scripts/generate_zktorch_challenge.py --zktorch-root <zktorch-root>
```

WSL 範例：

```console
python3 scripts/generate_zktorch_challenge.py --zktorch-root /home/<user>/zk-torch
```

這個工具只使用 Python standard library 呼叫 `snarkjs`，可在 Windows、macOS、Linux 執行；但 Python、`snarkjs` 與 ZKTorch root 必須在彼此可存取的同一個檔案系統環境。新產生的有效 pow18 challenge 不一定與原檔案具有相同 hash；

## 4. 重跑 sf8

不需要把 runner 複製進 ZKTorch。從交接 repo root 執行 Python runner，並用 `--zktorch-root` 指定 ZKTorch clone。

在乾淨 clone 上依序執行 cold 與 warm：

```console
python3 scripts/run_zktorch_sf8.py --zktorch-root <zktorch-root> --run both
```

WSL 範例：

```console
python3 scripts/run_zktorch_sf8.py --zktorch-root /home/<user>/zk-torch --run both
```

也可以分開執行：

```console
python3 scripts/run_zktorch_sf8.py --zktorch-root <zktorch-root> --run cold
python3 scripts/run_zktorch_sf8.py --zktorch-root <zktorch-root> --run warm
```

runner 會執行：

```text
cargo run --release --bin zk_torch --features fold -- <sf8-config>
```

Python 會設定 `RUST_LOG=debug`、即時顯示並保存 Cargo output、記錄 wall time 與 JSON metadata。在 Linux/WSL 會自動使用 `/usr/bin/time -v` 保存 CPU time 與 max RSS；其他系統仍可執行，但只保證 Python wall time，因此不適合直接比較論文 timing。

runner 會在正式計時前執行一次 release build，避免把 Rust 編譯時間混入 cold run 的 wall time。若先前已完成相同設定的 build，Cargo 通常只會快速確認，不會重新編譯，因此一般直接使用預設指令即可。`--skip-build` 只是選用功能，僅供確定 binary 已是最新狀態時略過 build 檢查。

若 runner 發現 `layer_setup/8_15_14` 已存在，會拒絕把該次執行標成 cold。正式 cold timing 請使用乾淨 clone；`--allow-existing-cache` 僅適合明知 cache 已存在仍要執行的情況。

## 5. Cold 與 Warm 的差別

- cold run：尚未有對應 layer setup cache，包含 setup 與 model encoding 成本。
- warm run：保留 cold run 產生的 cache，再跑相同設定，主要觀察重用 setup 後的成本。
- 不要在 cold 與 warm 之間刪除 `layer_setup/8_15_14` 或 config 指定的 sf8 artifacts。

## 6. 論文參考結果

sf8 最新成功重跑結果：

| run | ZKTorch total | wall time | setup + encode | prove | verify | max RSS | result |
|---|---:|---:|---:|---:|---:|---:|---|
| cold | 122.3749 s | 2:02.49 | 75.5915 s | 34.4735 s | 0.2137 s | 265780 KB | success |
| warm | 54.9179 s | 0:55.06 | 8.7565 s | 34.5772 s | 0.2131 s | 266012 KB | success |

```text
proof size = 335928 bytes
final accumulated proof size = 2184 bytes
verification = true
```

sf7 結果與所有小型 raw logs 位於 `reference_results/`。

## 7. Quantization Error

Experiment bundle 安裝完成後，先進入 ZKTorch root：

```console
cd <zktorch-root>
```

接著重新計算 sf7 到 sf25：

```bash
python3 scratch/gelu_quant_error.py --input experiments/wikitext2_sample120_layer2_gelu/wikitext2_sample120_layer2_gelu_input.json --min-sf-log 7 --max-sf-log 25
```

上述 `scratch/` 與 `experiments/` 都是安裝工具複製到 ZKTorch root 的路徑，因此不需要進入交接 repo 的 `zktorch_experiment/bundle`。

公平比較時使用 `error vs erf`，不要使用 tanh-reference error。sf17/sf18 沒有成功 full-proof logs；目前確認成功的 worst-case ZKTorch proof runs 是 sf7 與 sf8。

## 8. 必要檔案雜湊

```text
ONNX SHA-256 = c4dc770b05114a2b16faabf822f2a9284d3b8e7e637854817cba993f903cd179
input SHA-256 = 26b24ca82ae73cfe3cdda5203fc9e33bde0b02f45f8e05c09e29a115971ae985
```
