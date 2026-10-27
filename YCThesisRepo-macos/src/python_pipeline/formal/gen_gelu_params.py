# 實驗的第一步，目前 LUT 的主要來源。

# 這份程式碼做了三件事：
# 實作 GELU 及其導數：包含精確的數學公式與極端值處理 (Outlier Handling)。
# 生成 5 欄位查找表：按照我們約定的格式 ($Idx, Y_L, M_L, Y_R, M_R$) 進行量化。
# 提供查表估算函式：供外部呼叫，主流程只產生與保存表格。

# 輸出 gelu_lut_0.25.json 裡面存放之後建立表格需要的資訊
# 裡面的值包含 index, fixed_val_l, fixed_slope_l, fixed_val_r, fixed_slope_r (Lookup Table 的 5個欄位)


import numpy as np
import json
import math
import argparse
import sys
from pathlib import Path

try:
    from formal.zk_gelu_config import (
        load_zk_gelu_config,
        input_range,
        detect_config_mode,
    )
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from formal.zk_gelu_config import (
        load_zk_gelu_config,
        input_range,
        detect_config_mode,
    )
# ==========================================
# 1. 參數設定 (v2: Step=0.25, No Hardcoded Logic)
# ==========================================
# SCALE_VALUE = 256         # 輸入縮放 (把原本的輸入 x = 1.0 變成 256)
# SCALE_SLOP = 65536
# SCALE_STEP = 64        # 因為我的間隔大小是 0.25 ， 所以我 256 * 0.25 = 64

# SCALE_VALUE = 1024       # 2^10 (原 256)
# SCALE_SLOP = 65536   # 保持不變
# SCALE_STEP = 256      # 0.25 * 1024 (原 64)

# 把精度調成 2^14 次方看看
SCALE_VALUE = 16384
SCALE_SLOP = 16777216
SCALE_STEP = 4096
CONFIG_MODE = ""  # 尚未載入設定，由 apply_config 統一更新。

# 表格範圍
STEP_SIZE = 0.25
MIN_RANGE = -64.0
MAX_RANGE = 64.0
NUM_ROWS = int((MAX_RANGE - MIN_RANGE) / STEP_SIZE)  # 512 行


def apply_config(config):
    global CONFIG_MODE
    global SCALE_VALUE, SCALE_SLOP, SCALE_STEP
    global STEP_SIZE, MIN_RANGE, MAX_RANGE, NUM_ROWS

    CONFIG_MODE = detect_config_mode(config)

    if CONFIG_MODE == "sectioned":
        return {
            "mode": CONFIG_MODE,
            "input_path": config["input_path"],
            "scale_in": config["scale_in"],
            "global": config["global"],
            "local": config["local"],
            "outer": config["outer"],
        }

    SCALE_VALUE = int(config["scale_in"])
    SCALE_SLOP = int(config["scale_coeff"])
    SCALE_STEP = int(config["scale_step"])
    MIN_RANGE, MAX_RANGE = input_range(config)
    STEP_SIZE = SCALE_STEP / SCALE_VALUE
    NUM_ROWS = int((MAX_RANGE - MIN_RANGE) / STEP_SIZE)

    return {"mode": CONFIG_MODE}


def calculate_setup_range(input_path):
    path = Path(input_path).resolve()
    values = np.load(path, allow_pickle=False)
    values = values.astype(np.float64).reshape(-1)

    minimum = float(np.min(values))
    maximum = float(np.max(values))
    p01, p99 = np.percentile(values, [1, 99], method="linear")
    p01, p99 = float(p01), float(p99)

    if p01 >= 0:
        main_upper = p99
    elif p99 <= 0:
        main_upper = abs(p01)
    else:
        main_upper = max(abs(p01), abs(p99))

    table_upper = max(abs(minimum), abs(maximum))

    return {
        "input_path": str(path),
        "count": int(values.size),
        "percentile_method": "linear",
        "min": minimum,
        "p01": p01,
        "p99": p99,
        "max": maximum,
        "main_upper": main_upper,
        "table_upper": table_upper,
    }


def append_section_cells(cells, start, end, section):
    interval = section["interval"]
    if "A" not in section:
        raise ValueError(f"Missing A for interval={interval}")
    A = section["A"]
    left = start
    step = 1

    while left < end:
        right = min(start + step * interval, end)
        width = right - left

        if width <= 0:
            raise ValueError("Cell width must be positive.")

        cells.append(
            {
                "index": len(cells),
                "left": left,
                "right": right,
                "width": width,
                "A": A,
                "C": (A * width) ** 2,
            }
        )

        if start + step * interval > end:
            print(f"[Short tail] [{left}, {right}], width={width}, A={A}")

        left = right
        step += 1


def build_section_cells(setup):
    config = setup["config"]
    main_upper = setup["main_upper"]
    table_upper = setup["table_upper"]
    cells = []

    local_sections = sorted(
        config["local"],
        key=lambda section: section["start"],
    )

    cursor = 0.0

    for section in local_sections:
        start = section["start"]
        end = section["end"]

        if not (0 <= start < end <= main_upper):
            raise ValueError("Local section must lie within the main range.")

        if start < cursor:
            raise ValueError("Local sections must not overlap.")

        append_section_cells(cells, cursor, start, config["global"])
        append_section_cells(cells, start, end, section)
        cursor = end

    append_section_cells(cells, cursor, main_upper, config["global"])
    append_section_cells(cells, main_upper, table_upper, config["outer"])

    return cells


def resolve_activation(cli_activation, config):
    activation = (
        cli_activation
        or config.get("target_activation")
        or config.get("activation")
        or "tanh"
    )
    activation = (
        str(activation).strip().lower().replace("_gelu", "").replace("-gelu", "")
    )
    if activation in {"tanh", "tanh_approx", "approximate_tanh"}:
        return "tanh"
    if activation in {"erf", "exact_erf", "exact"}:
        return "erf"
    raise ValueError(
        f"Unsupported GELU activation target: {activation}. Expected 'tanh' or 'erf'."
    )


# ==========================================
# 2. 數學函數 (Pure Math, No If-Else)
# ==========================================


def gelu_tanh(x):
    """
    GELU Tanh Approximation
    """
    sqrt_2_over_pi = np.sqrt(2 / np.pi)
    inner = sqrt_2_over_pi * (x + 0.044715 * x**3)

    # 使用 numpy 的 tanh，它能自動處理極大極小值的 overflow 問題 (會收斂到 1 或 -1)
    return 0.5 * x * (1 + np.tanh(inner))


def gelu_tanh_derivative(x):
    """
    Tanh-approx GELU Derivative
    """
    sqrt_2_over_pi = np.sqrt(2 / np.pi)
    inner = sqrt_2_over_pi * (x + 0.044715 * x**3)
    tanh_inner = np.tanh(inner)

    sech_sq = 1.0 - tanh_inner**2
    du_dx = sqrt_2_over_pi * (1 + 3 * 0.044715 * x**2)

    return 0.5 * (1 + tanh_inner) + 0.5 * x * sech_sq * du_dx


def gelu_erf(x):
    """
    Exact-erf GELU.
    """
    return 0.5 * x * (1 + math.erf(float(x) / math.sqrt(2.0)))


def gelu_erf_derivative(x):
    """
    Exact-erf GELU Derivative.
    """
    normal_pdf = math.exp(-0.5 * float(x) ** 2) / math.sqrt(2.0 * math.pi)
    normal_cdf = 0.5 * (1 + math.erf(float(x) / math.sqrt(2.0)))
    return normal_cdf + x * normal_pdf


def gelu_value(x, activation):
    if activation == "erf":
        return gelu_erf(x)
    return gelu_tanh(x)


def gelu_derivative(x, activation):
    if activation == "erf":
        return gelu_erf_derivative(x)
    return gelu_tanh_derivative(x)


# ==========================================
# 3. 生成表格 (LUT Generation)
# ==========================================


def generate_lut(activation, cells=None):
    table = []
    if cells is None:
        num_rows = NUM_ROWS
        print(
            f"正在生成表格 (v2)... Activation: {activation}, Step: {STEP_SIZE}, Rows: {num_rows}"
        )
    else:
        num_rows = len(cells)
        print(f"正在生成分區表格... Activation: {activation}, Rows: {num_rows}")

    for i in range(num_rows):
        if cells is None:
            x_left = MIN_RANGE + (i * STEP_SIZE)
            x_right = x_left + STEP_SIZE
            value_scale = SCALE_VALUE
            slope_scale = SCALE_SLOP
        else:
            cell = cells[i]
            x_left = cell["left"]
            x_right = cell["right"]
            value_scale = cell["A"]
            slope_scale = cell["C"]

        # 直接計算，不手動截斷
        y_left = gelu_value(x_left, activation)
        m_left = gelu_derivative(x_left, activation)
        y_right = gelu_value(x_right, activation)
        m_right = gelu_derivative(x_right, activation)

        row = {
            "index": i,
            "x_val": x_left,  # Debug 用
            "fixed_val_l": int(round(y_left * value_scale)),
            "fixed_slope_l": int(round(m_left * slope_scale)),
            "fixed_val_r": int(round(y_right * value_scale)),
            "fixed_slope_r": int(round(m_right * slope_scale)),
        }
        if cells is not None:
            row.update(cell)
        table.append(row)

    return table


# ==========================================
# 4. 查表估算
# ==========================================


def simulate_circuit(input_val, lut):
    if not CONFIG_MODE:
        raise ValueError("Call apply_config() before simulate_circuit().")
    sectioned = CONFIG_MODE == "sectioned"
    if sectioned:
        # 正側表：左閉右開，最後一格包含最右端；不截斷超界輸入。
        u = abs(input_val)
        if not (lut[0]["left"] <= u <= lut[-1]["right"]):
            raise ValueError(f"Input {input_val} is outside the setup table range.")
        for idx, candidate in enumerate(lut):
            if candidate["left"] <= u < candidate["right"] or (
                idx == len(lut) - 1 and u == candidate["right"]
            ):
                row = candidate
                break
        else:
            raise ValueError(f"No LUT cell covers input {input_val}.")

        offset_real = u - row["left"]
        width = row["width"]
        value_scale = row["A"]
        slope_scale = row["C"]
    else:
        # 舊表保留原本的固定格寬與邊界處理。
        idx = int((input_val - MIN_RANGE) / STEP_SIZE)
        if idx < 0:
            idx = 0
        if idx >= len(lut):
            idx = len(lut) - 1
        row = lut[idx]
        offset_real = input_val - row["x_val"]
        width = STEP_SIZE
        value_scale = SCALE_VALUE
        slope_scale = SCALE_SLOP

    # 3. Hermite Interpolation
    # 以實際格寬插值；目前仍是浮點模擬，不宣稱滿足整數電路契約。
    t = offset_real / width  # Normalize 0~1

    y_k = row["fixed_val_l"] / value_scale
    y_k_next = row["fixed_val_r"] / value_scale
    m_k = row["fixed_slope_l"] / slope_scale
    m_k_next = row["fixed_slope_r"] / slope_scale

    h00 = 2 * (t**3) - 3 * (t**2) + 1
    h10 = t**3 - 2 * (t**2) + t
    h01 = -2 * (t**3) + 3 * (t**2)
    h11 = t**3 - t**2

    y_est = h00 * y_k + h10 * (m_k * width) + h01 * y_k_next + h11 * (m_k_next * width)
    if sectioned and input_val < 0:
        return y_est - u
    return y_est


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--activation", choices=["tanh", "erf"], default=None)
    args = parser.parse_args()

    # 1. 讀取外部設定，準備格子；舊模式使用原本的固定格寬。
    config = load_zk_gelu_config(args.config)
    mode = detect_config_mode(config)
    cells = None

    if mode == "sectioned":
        setup_path = Path(config["input_path"]).resolve().with_suffix(".setup.json")

        if setup_path.exists():
            with setup_path.open("r", encoding="utf-8") as f:
                setup = json.load(f)

            print(f"[Loaded] Setup: {setup_path}")
        else:
            setup = calculate_setup_range(config["input_path"])
            setup["config"] = config

            with setup_path.open("x", encoding="utf-8") as f:
                json.dump(setup, f, ensure_ascii=False, indent=2)

            print(f"[Saved] Setup: {setup_path}")

        # 把本次外部設定放進 setup；既有檔案不改寫。
        setup["config"] = config
        cells = build_section_cells(setup)
        NUM_ROWS = len(cells)
        print(f"[Cells] Rows: {NUM_ROWS}")

    # 2. 套用外部設定，只執行一次。
    apply_config(config)

    # 3. 產表；cells=None 時，generate_lut 沿用舊模式。
    activation = resolve_activation(args.activation, config)
    lut = generate_lut(activation, cells=cells)

    # 4. 選定輸出路徑並存檔。
    output_path = Path(
        args.output
        or config.get("python_lut_path")
        or config.get("lut_path", "formal/table/new_gelu_lut_0.25.json")
    )
    if mode == "sectioned":
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("x", encoding="utf-8") as f:
            json.dump(lut, f, ensure_ascii=False, indent=2)
        print(f"[Saved] LUT: {output_path}, Rows: {len(lut)}")
    else:
        with output_path.open("w") as f:
            json.dump(lut, f, indent=2)
        print(f"\n[Saved] LUT: {output_path}")

