import json
from fractions import Fraction
from math import exp, modf, sqrt
from pathlib import Path

from activation_inputs.capture import MODEL_SETTINGS


def _zk_torch_gelu(value):
    x = value / sqrt(2.0)
    magnitude = abs(x)
    t = 1.0 / (1.0 + 0.3275911 * magnitude)
    polynomial = 1.061405429
    for coefficient in (-1.453152027, 1.421413741, -0.284496736, 0.254829592):
        polynomial = polynomial * t + coefficient
    erf = 1.0 - polynomial * t * exp(-magnitude * magnitude)
    if x < 0:
        erf = -erf
    return 0.5 * value * (1.0 + erf)


def _silu(value):
    exponential = exp(-abs(value))
    if value < 0:
        return value * exponential / (1.0 + exponential)
    return value / (1.0 + exponential)


def write_direct_map_table(config):
    framework = config["framework"]
    activation = MODEL_SETTINGS[config["model"]]["activation"]
    activation_function = {"gelu": _zk_torch_gelu, "silu": _silu}[activation]

    input_scale = framework["input_scale"]
    output_scale = framework["output_scale"]
    input_range = framework["input_range"]
    start, stop = (int(Fraction(str(bound)) * input_scale) for bound in input_range)

    rows = []
    for input_int in range(start, stop):
        scaled_output = activation_function(input_int / input_scale) * output_scale
        fraction, integer = modf(scaled_output)
        output = int(integer) + (fraction >= 0.5) - (fraction <= -0.5)
        rows.append({"input_int": input_int, "output": output})

    table = {
        "settings": {
            "activation": activation,
            "input_range": input_range,
            "input_scale": input_scale,
            "output_scale": output_scale,
        },
        "rows": rows,
    }
    table_path = Path(framework["direct_map_table_path"])
    table_path.parent.mkdir(parents=True, exist_ok=True)
    with table_path.open("w", encoding="utf-8") as table_file:
        json.dump(table, table_file, indent=2)
        table_file.write("\n")
    return table_path
