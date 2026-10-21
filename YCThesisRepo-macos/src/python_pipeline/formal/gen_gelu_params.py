# 實驗的第一步，目前 LUT 的主要來源。

# 這份程式碼做了三件事：
# 實作 GELU 及其導數：包含精確的數學公式與極端值處理 (Outlier Handling)。
# 生成 5 欄位查找表：按照我們約定的格式 ($Idx, Y_L, M_L, Y_R, M_R$) 進行量化。
# 自動驗證 (Simulation)：在生成後，它會隨機跑幾個測試點，模擬「整數電路」的插值運算，並計算誤差，確保精度符合你的預期。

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

# 表格範圍
STEP_SIZE = 0.25
MIN_RANGE = -64.0
MAX_RANGE = 64.0
NUM_ROWS = int((MAX_RANGE - MIN_RANGE) / STEP_SIZE)  # 512 行


def apply_config(config):
    global SCALE_VALUE, SCALE_SLOP, SCALE_STEP
    global STEP_SIZE, MIN_RANGE, MAX_RANGE, NUM_ROWS

    mode = detect_config_mode(config)

    if mode == "sectioned":
        return {
            "mode": mode,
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

    return {"mode": mode}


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


def generate_lut(activation):
    table = []
    print(
        f"正在生成表格 (v2)... Activation: {activation}, Step: {STEP_SIZE}, Rows: {NUM_ROWS}"
    )

    for i in range(NUM_ROWS):
        x_left = MIN_RANGE + (i * STEP_SIZE)
        x_right = x_left + STEP_SIZE

        # 直接計算，不手動截斷
        y_left = gelu_value(x_left, activation)
        m_left = gelu_derivative(x_left, activation)
        y_right = gelu_value(x_right, activation)
        m_right = gelu_derivative(x_right, activation)

        row = {
            "index": i,
            "x_val": x_left,  # Debug 用
            "fixed_val_l": int(round(y_left * SCALE_VALUE)),
            "fixed_slope_l": int(round(m_left * SCALE_SLOP)),
            "fixed_val_r": int(round(y_right * SCALE_VALUE)),
            "fixed_slope_r": int(round(m_right * SCALE_SLOP)),
        }
        table.append(row)

    return table


# ==========================================
# 4. 驗證 (包含極端值測試)
# ==========================================


def simulate_circuit(input_val, lut):
    # 1. 找到 Index
    idx = int((input_val - MIN_RANGE) / STEP_SIZE)
    if idx < 0:
        idx = 0
    if idx >= len(lut):
        idx = len(lut) - 1

    row = lut[idx]

    # 2. 計算 Offset
    # Step = 0.25, Scale = 256 -> Step_Int = 64
    x_real_scaled = input_val * SCALE_VALUE
    x_start_scaled = row["x_val"] * SCALE_VALUE
    offset_real = input_val - row["x_val"]

    # 3. Hermite Interpolation
    t = offset_real / STEP_SIZE  # Normalize 0~1

    y_k = row["fixed_val_l"] / SCALE_VALUE
    y_k_next = row["fixed_val_r"] / SCALE_VALUE
    m_k = row["fixed_slope_l"] / SCALE_SLOP
    m_k_next = row["fixed_slope_r"] / SCALE_SLOP

    h00 = 2 * (t**3) - 3 * (t**2) + 1
    h10 = t**3 - 2 * (t**2) + t
    h01 = -2 * (t**3) + 3 * (t**2)
    h11 = t**3 - t**2

    y_est = (
        h00 * y_k
        + h10 * (m_k * STEP_SIZE)
        + h01 * y_k_next
        + h11 * (m_k_next * STEP_SIZE)
    )
    return y_est


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--activation", choices=["tanh", "erf"], default=None)
    args = parser.parse_args()

    config = load_zk_gelu_config(args.config)
    settings = apply_config(config)

    if settings["mode"] == "sectioned":
        setup_path = Path(settings["input_path"]).resolve().with_suffix(".setup.json")

        if setup_path.exists():
            with setup_path.open("r", encoding="utf-8") as f:
                setup = json.load(f)

            print(f"[Loaded] Setup: {setup_path}")
        else:
            setup = calculate_setup_range(settings["input_path"])
            setup["config"] = config

            with setup_path.open("x", encoding="utf-8") as f:
                json.dump(setup, f, ensure_ascii=False, indent=2)

            print(f"[Saved] Setup: {setup_path}")

        cells = build_section_cells(setup)
        NUM_ROWS = len(cells)

        print(f"[Cells] Rows: {NUM_ROWS}")
        sys.exit(0)

    activation = resolve_activation(args.activation, config)

    lut = generate_lut(activation)

    # 儲存
    output_path = (
        args.output
        or config.get("python_lut_path")
        or config.get("lut_path", "formal/table/new_gelu_lut_0.25.json")
    )
    with open(output_path, "w") as f:
        json.dump(lut, f, indent=2)
    print(f"\n[Saved] LUT: {output_path}")

    # 測試點：包含正常區間與極端區間
    test_points = [-10.0, -5.0, -3.25, -1.0, 0.0, 1.0, 2.75, 5.0, 10.0, 20.0]

    print(f"\n{'Input':<10} | {'Real':<10} | {'Est':<10} | {'Error':<10}")
    print("-" * 45)

    for x in test_points:
        real = gelu_value(x, activation)
        est = simulate_circuit(x, lut)
        err = abs(real - est)
        print(f"{x:<10.2f} | {real:<10.4f} | {est:<10.4f} | {err:<10.6f}")
