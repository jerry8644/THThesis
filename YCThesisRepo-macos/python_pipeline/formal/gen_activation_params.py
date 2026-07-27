import argparse
import json
import sys
from pathlib import Path

try:
    from formal.activation_spec import resolve_activation
    from formal.zk_gelu_config import input_range, load_zk_gelu_config
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from formal.activation_spec import resolve_activation
    from formal.zk_gelu_config import input_range, load_zk_gelu_config


def generate_lut(config, activation_spec):
    scale_in = int(config["scale_in"])
    scale_coeff = int(config["scale_coeff"])
    step_size = int(config["scale_step"]) / scale_in
    min_range, max_range = input_range(config)
    num_rows = int((max_range - min_range) / step_size)

    table = []
    for index in range(num_rows):
        x_left = min_range + index * step_size
        x_right = x_left + step_size
        table.append(
            {
                "index": index,
                "x_val": x_left,
                "fixed_val_l": int(
                    round(activation_spec.value_scalar(x_left) * scale_in)
                ),
                "fixed_slope_l": int(
                    round(
                        activation_spec.derivative_scalar(x_left)
                        * scale_coeff
                    )
                ),
                "fixed_val_r": int(
                    round(activation_spec.value_scalar(x_right) * scale_in)
                ),
                "fixed_slope_r": int(
                    round(
                        activation_spec.derivative_scalar(x_right)
                        * scale_coeff
                    )
                ),
            }
        )
    return table


def _expected_lut_row(config, activation_spec, index):
    scale_in = int(config["scale_in"])
    scale_coeff = int(config["scale_coeff"])
    step_size = int(config["scale_step"]) / scale_in
    min_range, _ = input_range(config)
    x_left = min_range + index * step_size
    x_right = x_left + step_size
    return {
        "index": index,
        "x_val": x_left,
        "fixed_val_l": int(
            round(activation_spec.value_scalar(x_left) * scale_in)
        ),
        "fixed_slope_l": int(
            round(
                activation_spec.derivative_scalar(x_left) * scale_coeff
            )
        ),
        "fixed_val_r": int(
            round(activation_spec.value_scalar(x_right) * scale_in)
        ),
        "fixed_slope_r": int(
            round(
                activation_spec.derivative_scalar(x_right) * scale_coeff
            )
        ),
    }


def validate_lut(lut, config, activation_spec):
    scale_in = int(config["scale_in"])
    step_size = int(config["scale_step"]) / scale_in
    min_range, max_range = input_range(config)
    expected_rows = int(round((max_range - min_range) / step_size))
    if len(lut) != expected_rows:
        raise ValueError(
            f"LUT row count mismatch: expected {expected_rows}, got {len(lut)}"
        )

    for index, row in enumerate(lut):
        expected = _expected_lut_row(config, activation_spec, index)
        for key, expected_value in expected.items():
            observed_value = row.get(key)
            if observed_value != expected_value:
                raise ValueError(
                    f"LUT row {index} field {key} mismatch: "
                    f"expected {expected_value}, got {observed_value}"
                )


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--activation", default=None)
    args = parser.parse_args(argv)

    config = load_zk_gelu_config(args.config)
    activation_spec = resolve_activation(args.activation, config)
    lut = generate_lut(config, activation_spec)
    validate_lut(lut, config, activation_spec)

    output_path = (
        args.output
        or config.get("python_lut_path")
        or config.get("lut_path", "formal/table/activation_lut.json")
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(lut, output_file, indent=2)


if __name__ == "__main__":
    main()
