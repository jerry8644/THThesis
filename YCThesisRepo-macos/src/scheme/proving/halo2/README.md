# F13 單筆 TH Hermite 驗收

F13 沿用 YC 原始電路的取格公式、五欄係數查表、Hermite 三次式和四位餘數驗證。Rust 從建表時保存的 `config` 取得整數格寬和表格起點，並檢查輸入與輸出倍率相同、`coefficient_scale` 等於整數格寬平方。四個餘數數字和格內位置共用 `0..width-1` 查表。

單筆驗收把代表輸入和輸出接到公開值，用 MockProver（直接檢查電路規則的工具）核對。正式產證、代表值轉換及原始位置綁定接在後續階段。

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
        return check_hermite_representative(prepared, input_int=-42921, k=12)

    result = run_experiment(config_path, Random(7), check)["proof"]
    print(json.dumps(result, indent=2))
PY
```

單筆驗收也會比較 F12 的 `used_rows` 與 Halo2 的實際可用列數。
