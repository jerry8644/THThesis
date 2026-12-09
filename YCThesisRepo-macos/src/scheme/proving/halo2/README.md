# F13–F22 電路驗收

F13 沿用 YC 原始電路的取格公式、五欄係數查表、Hermite 三次式和四位餘數驗證。Rust 從建表時保存的 `config` 取得整數格寬和表格起點，並檢查輸入與輸出倍率相同、`coefficient_scale` 等於整數格寬平方。四個餘數數字和格內位置共用 `0..width-1` 查表。

單筆驗收把代表輸入和輸出接到公開值，用 MockProver（直接檢查電路規則的工具）核對。

## 重跑 GPT-2 交接案例

在專案根目錄執行。建表使用臨時目錄。

```bash
PYTHONPATH=YCThesisRepo-macos/src/scheme .venv/bin/python -B - <<'PY'
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from config.reader import read_config
from proving.halo2.runner import check_hermite_representative
from proving.runner import run_experiment

with TemporaryDirectory() as folder:
    config = read_config("YCThesisRepo-macos/src/scheme/config/th.example.jsonc")
    config["framework"]["coefficient_table_path"] = str(Path(folder) / "table.json")
    config_path = Path(folder) / "th.jsonc"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    def check(prepared):
        return check_hermite_representative(prepared, input_int=-42921)

    result = run_experiment(config_path, Random(7), check)["proof"]
    print(json.dumps(result, indent=2))
PY
```

程式按電路及 F12 排版所需的列數自動選擇最小 `k`。計算時包含 Halo2 保留列，以及查表需要的一列填補空間。驗證結果會回報實際選到的 `k`。

## F14 全批轉換驗收

F14 用固定查表核對每段轉換範圍和代表，並用 F13 的共用整數表檢查 `input - start` 及 `end - input`。建表時先逐一核對範圍中的整數與代表同格、同輸出。電路再把轉換的代表輸入與輸出分別接到 F13 驗過的兩格。同列每筆轉換可使用各自的範圍。

重跑上面的 GPT-2 範例時，將匯入的函式改為 `check_conversions`，並將 `check(prepared)` 裡的回傳改為 `check_conversions(prepared)`。

目前 `Random(7)` 的樣本驗過 6,070 筆代表值、6,364 段範圍和 14,575 筆轉換。固定轉換表含停用列共 6,365 列，`k=13` 提供 8,186 個可用列。越界一格、錯誤代表和錯誤輸出都被電路拒絕。另以這批資料在本機產生一份 Halo2 證明並通過驗證，修改公開的代表輸出後驗證失敗。

## F15 原始公開位置驗收

F15 依 F12 的位置安排，把每筆公開輸入及輸出接到 F13 的代表格或 F14 的轉換格。相同輸入可共用電路中的結果，但每次出現都有自己的公開位置。驗證入口按原始位置數檢查公開資料的長度。

重跑上面的 GPT-2 範例時，將匯入的函式改為 `check_public_io`，並將 `check(prepared)` 裡的回傳改為 `check_public_io(prepared)`。

目前 `Random(7)` 的樣本共驗過 36,864 個原始公開位置，其中 16,219 個是重複出現的位置。修改一筆輸入或輸出、交換不同位置，或漏掉一筆重複資料，都會被拒絕。用 `k=13` 在本機產生的完整 Halo2 證明也通過驗證，修改一筆重複位置的輸出後驗證失敗。

## F16 保存與讀回執行紀錄

每次指定一個新目錄。F16 保存原設定 `config.jsonc`、實際送入 F15 的 `circuit_input.json`、驗證統計 `result.json`，以及含模型、資料集和保存檔案指紋的 `manifest.json`。讀回會核對公開資料的原始順序、每個位置用的代表或轉換、設定和列數。

歷史紀錄位於 `output/f16-th-gpt2-2026-12-09`。現行批次執行的輸出格式見 F19。

## F17 與參考計算逐筆核對

YC 使用原版保存的 WikiText-2 樣本 120、GPT-2 第 2 層及 64 個 token。原版程式重新建表、算逐筆答案，新版用同一份輸入另外計算。確認兩邊的 512 格係數和 196,608 筆整數結果一致後，可用新版電路產生證明，再從保存的資料另開程序驗證。

TH 讀回 F16 的設定與電路資料，使用精確分數公式另外計算。逐筆比對 6,070 筆代表、14,575 筆轉換和 36,864 個公開位置，再把原請求送回電路，核對驗證統計。

歷史驗收結果位於 `output/f17-reference-2026-12-09`。

`comparison.json` 保存比對筆數與指紋，`reference_rows.csv.gz` 保存原始順序的逐筆參考值。YC 的 `verification.json` 保存另開程序的驗證結果和證明檔指紋。驗收使用本機產生的參數，正式的參數與金鑰管理在 F18。

## F18 載入參數、建立和重用金鑰

`capacity` 從當次電路取得最小的 `k`。`prepare` 再核對參數檔內的 `k` 和先前確認的 SHA-256（檔案指紋）。第一次建立金鑰時會保存 `proving_key.bin`、`verification_key.bin` 和 `manifest.json`。同一目錄再次使用時，會核對檔案指紋，並以當次固定表與連線重新計算驗證金鑰來比對。

下面是 YC 的命令。TH 可把 `yc` 換成 `th`，並把 `request` 指到從 F16 的 `circuit_input.json` 取出的 `request`。

```bash
manifest=YCThesisRepo-macos/src/scheme/proving/halo2/Cargo.toml
request=output/f17-reference-2026-12-09/yc/circuit_input.json
cargo run --locked --release --manifest-path "$manifest" --bin halo2_keys -- capacity yc "$request"
cargo run --locked --release --manifest-path "$manifest" --bin halo2_keys -- prepare yc "$request" "$params_path" "$params_sha256" "$key_directory"
```

如要用管理好的金鑰產生 YC 證明，將當次電路請求保存在新的證明目錄，再傳入相同的參數、指紋和金鑰目錄。

```bash
cargo run --locked --release --manifest-path "$manifest" --bin hermite_proof -- prove "$proof_directory" "$params_path" "$params_sha256" "$key_directory"
cargo run --locked --release --manifest-path "$manifest" --bin hermite_proof -- verify "$proof_directory"
```

驗證從 `proof_manifest.json` 讀取當時使用的 `k`。舊 F17 證明則用封存請求內的 `k` 與原驗收紀錄的檔案指紋。這兩條驗證路徑都會核對參數、驗證金鑰與證明。F17 的本機產證範例和 F18 驗收所用的參數只供本機驗收。

## F19 單組和交錯批次

設定檔放在 `YCThesisRepo-macos/src/scheme/config/`。從專案根目錄執行並指定要讀的檔名。

```bash
./YCThesisRepo-macos/src/scripts/run_experiment.sh th.example.jsonc
```

腳本每次都需要明確指定至少一份放在 `YCThesisRepo-macos/src/scheme/config/` 底下的設定檔，可以只傳檔名。有多組時按傳入順序輪流暖機，再輪流量正式證明；符合比較條件的組別以第一份可比較設定為基準。

```bash
./YCThesisRepo-macos/src/scripts/run_experiment.sh th.example.jsonc yc.example.jsonc
```

預設暖機 1 輪、正式 1 輪、4 個執行緒，可用 `--warmups`、`--rounds`、`--threads` 調整。zkTorch 預設使用已封存的 YC sf8 challenge，自選的檔案可用 `--challenge` 提供。

需要各組有不同輪數或自訂交錯順序時，可直接使用實驗計畫。

```bash
PYTHONPATH=YCThesisRepo-macos/src/scheme .venv/bin/python -B -m experiments.runner \
  YCThesisRepo-macos/src/scheme/config/experiment.example.json
```

計畫裡每組填 `id`、`config_path`、`warmups` 和 `rounds`。TH 與 YC 先由電路算出 `k`，再依該容量建立本機驗收參數。正式執行 zkTorch 時，另填原生 challenge 的 `parameters.path` 和 `parameters.sha256`。路徑以計畫檔所在目錄為起點。同樣的模型與輸入來源共用一次固定的 token 選擇。`order` 可指定交錯順序；省略時按組別順序跑完各組。

每次執行時，每組都在獨立的暫存目錄建立金鑰或準備 zkTorch 查表資料。金鑰建立時間另計，同組的暖機與正式輪共用當次建立的資料。重跑舊計畫時，先移除 `k`、`expected_domain_rows` 和 `key_directory`。TH 與 YC 的舊計畫也要移除 `parameters`。

TH 和 YC 用各自的 config 準備 Halo2 金鑰。zkTorch 透過同一個入口執行 YC 採用的官方 `zk_torch --features fold`。暖機與正式輪都須通過才會發布實驗。預設輸出至 `YCThesisRepo-macos/src/output/`，名稱例如 `gpt2-gelu2-conv4-scale8192-1`，刻度取自 `input_scale`。同名時依序使用 `-2`、`-3`。

每組的 `run/` 保存設定、輸入、布局、輪次紀錄、證明和該框架的驗證產物。`report/` 保存 `SUMMARY.md`、`comparison.csv` 與同欄位的彩色 `comparison.xlsx`。同一計畫有多組時，每組的報告都包含同批對照與已知失敗原因。整批失敗時可在終端的 `report_directory` 取得失敗報告。可用 `--report-output` 額外匯出一份含 JSON 的完整報告。

## F20 獨立複驗紀錄

歷史獨立複驗紀錄位於 `output/f20-2026-12-09` 和 `output/f22-2026-12-09/replay/verification`。在 F21 可附上這些紀錄。

## F21 從量測與複驗紀錄產生報告

```bash
PYTHONPATH=YCThesisRepo-macos/src/scheme .venv/bin/python -B -m experiments.report_results \
  --run YCThesisRepo-macos/src/output/gpt2-gelu2-conv4-scale8192-1 \
  --output output/f21-new
```

可重複指定 `--run`，或用 `--batch` 讀既有的封存批次。報告會產生 `report.json`、單層欄名的 `comparison.csv`、同欄位且依用途上色的 `comparison.xlsx`，以及含結果表和可用數據摘要的 `SUMMARY.md`。摘要只在當次各組的設定有差異時列設定差異表，共通設定可在 CSV 查閱。CSV 依照 `THESIS_REPORT_HANDOFF.md` 的交接範例保留六個每列筆數欄位與實際布局列數。可用 `--verification` 附上既有的獨立複驗紀錄。附上後，只有具備相符複驗紀錄的組別才會納入比較。

## F22 三框架整合驗收

驗收使用兩種模型。TH、YC、zkTorch 共用 GPT-2 同一個 token 的 12 層、每層 3,072 筆 GELU 輸入。另驗收 TH 的 2,048 列容量、兩個 token、`interval=0.5` 和 Pythia-70m。兩個 token 的 config 只改 `token_count`。調大 `interval` 時，係數刻度與範圍表大小跟著整數格寬調整。

zkTorch 使用 `YCThesisRepo-macos/reference/zk-torch` 的固定版本 `63b9c68960f3ca84026d89428dd6d8129e930d53`，建置需要 Rust nightly。每份證明涵蓋選中 token 的 GELU 查表，使用的本機參數只供驗收。工作計畫、各組 config 與首次執行的紀錄位於 `output/f22-2026-12-09`。

F22 紀錄使用當時的逐塊 CQ2 實作。新的 zkTorch 實驗請用下方的 YC sf8 設定。

## zkTorch YC sf8 基準

`config/zktorch.example.jsonc` 使用 YC 的 WikiText-2 樣本 120、GPT-2 第 2 層和原始 GELU ONNX。輸入共 196,608 筆，形狀為 `[1, 256, 768]`，刻度為 256，查表為 32,768 列。執行前使用 YC 的腳本產生 `challenge_0018`，將路徑和 SHA-256 放在計畫的 `parameters`。正式比較請記錄執行平台。

程式在獨立目錄建置版本 `63b9c68960f3ca84026d89428dd6d8129e930d53`，以 Rust nightly 啟用 `fold`。同一實驗組從空的 setup 快取開始，後續輪重用前一輪的快取。報告的 zkTorch 證明大小使用最終累積證明，並另存原始證明大小及 setup 與編碼時間。要用自己的 GPT-2 GELU 輸入時，將 dataset 改為 `wikitext2_test`、設定 token 數量，並準備 Python `onnx` 套件，讓程式依輸入資料重設同一個 GELU ONNX 的形狀。

```bash
export PYTHONPATH=YCThesisRepo-macos/src/scheme
destination=output/zktorch-yc-sf8-rerun
.venv/bin/python -B -m experiments.runner output/zktorch-yc-sf8-2026-12-09/plan.json \
  --output-root "$destination" --no-comparisons
```

F22 的歷史驗收結果與獨立複驗證據保存在 `output/f22-2026-12-09/replay`。
