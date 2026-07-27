import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

try:
    from formal.activation_spec import resolve_activation
    from formal.gen_activation_params import validate_lut
    from formal.zk_gelu_config import load_zk_gelu_config
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from formal.activation_spec import resolve_activation
    from formal.gen_activation_params import validate_lut
    from formal.zk_gelu_config import load_zk_gelu_config


# These defaults must match the Rust constants unless a config file overrides
# them. Rust currently validates config values against compile-time constants.
SCALE_VALUE = 16384
SCALE_SLOP = 16777216
SCALE_STEP = 4096
BIAS = 1048576


def apply_config(config):
    global SCALE_VALUE, SCALE_SLOP, SCALE_STEP, BIAS
    SCALE_VALUE = int(config["scale_in"])
    SCALE_SLOP = int(config["scale_coeff"])
    SCALE_STEP = int(config["scale_step"])
    BIAS = int(config["bias"])


def compute_hermite_with_remainder_py(v_l, m_l, v_r, m_r, offset, scale_step=None):
    """Integer-only Hermite interpolation used to generate circuit witness."""
    if scale_step is None:
        scale_step = SCALE_STEP

    s = int(scale_step)
    d = int(offset)

    h00 = 2 * (d**3) - 3 * (d**2) * s + s**3
    h01 = -2 * (d**3) + 3 * (d**2) * s
    h10_poly = (d**3) - 2 * (d**2) * s + d * (s**2)
    h11_poly = (d**3) - (d**2) * s

    rhs = (v_l * s * h00) + (v_r * s * h01) + (m_l * h10_poly) + (m_r * h11_poly)
    s4 = s**4

    output = rhs // s4
    remainder = rhs % s4

    return output, remainder


def get_witness_for_input(val, lut):
    val_int = int(round(float(val) * SCALE_VALUE))
    val_shifted = val_int + BIAS

    index = val_shifted // SCALE_STEP
    offset = val_shifted % SCALE_STEP

    if index < 0 or index >= len(lut):
        raise ValueError(
            f"input {float(val)} is outside LUT domain after quantization "
            f"(input_int={val_int}, shifted={val_shifted}, index={index}, lut_rows={len(lut)})"
        )

    row = lut[index]
    output_int, remainder_int = compute_hermite_with_remainder_py(
        row["fixed_val_l"],
        row["fixed_slope_l"],
        row["fixed_val_r"],
        row["fixed_slope_r"],
        int(offset),
        scale_step=SCALE_STEP,
    )

    return {
        "input_original": float(val),
        "input_int": val_int,
        "index": int(index),
        "offset": int(offset),
        "v_l": row["fixed_val_l"],
        "m_l": row["fixed_slope_l"],
        "v_r": row["fixed_val_r"],
        "m_r": row["fixed_slope_r"],
        "hermite_output_int": output_int,
        "hermite_remainder_int": remainder_int,
        "simulated_output": output_int / SCALE_VALUE,
    }


def build_error_metadata(errors, config, paths, sample_count):
    errors_np = np.asarray(errors, dtype=np.float64)
    max_abs_error = float(np.max(errors_np))
    engineering_guard_threshold = 0.01
    return {
        "config_path": paths["config_path"],
        "lut_path": paths["lut_path"],
        "input_path": paths["input_path"],
        "expected_output_path": paths["expected_output_path"],
        "witness_path": paths["witness_path"],
        "scale_in": SCALE_VALUE,
        "scale_coeff": SCALE_SLOP,
        "scale_step": SCALE_STEP,
        "bias": BIAS,
        "step_size": SCALE_STEP / SCALE_VALUE,
        "input_range": config.get("input_range"),
        "target_activation": paths["target_activation"],
        "sample_count": sample_count,
        "max_abs_error": max_abs_error,
        "mean_abs_error": float(np.mean(errors_np)),
        "median_abs_error": float(np.median(errors_np)),
        "p95_abs_error": float(np.percentile(errors_np, 95)),
        "p99_abs_error": float(np.percentile(errors_np, 99)),
        "rmse": float(np.sqrt(np.mean(errors_np**2))),
        "engineering_error_guard": {
            "threshold": engineering_guard_threshold,
            "passed": max_abs_error < engineering_guard_threshold,
            "classification": "non-research engineering guard",
        },
    }


def print_error_report(metadata, input_data, output_data, witness_list):
    print(f"\n[Report] Approximation error report ({metadata['sample_count']} samples):")
    print(f"{'Metric':<15} | {'Value':<15}")
    print("-" * 35)
    print(f"{'Max Error':<15} | {metadata['max_abs_error']:.8f}")
    print(f"{'Avg Error':<15} | {metadata['mean_abs_error']:.8f}")
    print(f"{'Median Error':<15} | {metadata['median_abs_error']:.8f}")
    print(f"{'P95 Error':<15} | {metadata['p95_abs_error']:.8f}")
    print(f"{'P99 Error':<15} | {metadata['p99_abs_error']:.8f}")
    print(f"{'RMSE':<15} | {metadata['rmse']:.8f}")

    print("\n[Sample]")
    print(f"{'Input':<10} | {'PyTorch':<10} | {'Circuit':<10} | {'Diff':<10}")
    sample_count = min(5, metadata["sample_count"])
    for idx in np.linspace(0, metadata["sample_count"] - 1, sample_count, dtype=int):
        real = output_data[idx]
        est = witness_list[idx]["simulated_output"]
        inp = input_data[idx]
        print(f"{inp:<10.4f} | {real:<10.4f} | {est:<10.4f} | {abs(real - est):.6f}")


def resolve_process_limit(limit, total_count):
    if limit is None or limit <= 0:
        return total_count
    return min(limit, total_count)


def _next_power_of_two_at_least(x):
    if x <= 1:
        return 1.0
    return float(2 ** math.ceil(math.log2(x)))


def validate_input_range(input_data, config, process_limit):
    configured_range = config.get("input_range")
    if not configured_range or len(configured_range) != 2:
        print("[Error] Missing config input_range. Example: \"input_range\": [-64.0, 64.0]")
        raise SystemExit(1)

    low = float(configured_range[0])
    high = float(configured_range[1])
    if not low < high:
        print(f"[Error] Invalid input_range: {configured_range}. Expected [low, high] with low < high.")
        raise SystemExit(1)

    values = np.asarray(input_data, dtype=np.float64).reshape(-1)[:process_limit]
    if values.size == 0:
        print("[Error] No input rows selected for witness generation.")
        raise SystemExit(1)

    # The LUT represents intervals [low, high). The exact high endpoint would
    # map one interval past the last LUT row in the integer index formula.
    lower_mask = values < low
    upper_mask = values >= high
    out_mask = lower_mask | upper_mask

    observed_min = float(np.min(values))
    observed_max = float(np.max(values))
    out_count = int(np.count_nonzero(out_mask))

    print(f"[Range] Configured activation input domain: [{low}, {high})")
    print(f"[Range] Observed input min/max: {observed_min:.8f} / {observed_max:.8f}")

    if out_count == 0:
        print(f"[Range] Pass: all {values.size} selected inputs are inside the configured domain.")
        return

    lower_count = int(np.count_nonzero(lower_mask))
    upper_count = int(np.count_nonzero(upper_mask))
    out_ratio = out_count / int(values.size)
    suggested_low = math.floor(min(observed_min, low))
    suggested_high = math.ceil(max(observed_max, high))
    symmetric_bound = _next_power_of_two_at_least(max(abs(suggested_low), abs(suggested_high)))

    print(
        "\n[Error] Activation input is outside the configured "
        "approximation range."
    )
    print(f"configured domain: [{low}, {high})")
    print(f"observed min: {observed_min:.8f}")
    print(f"observed max: {observed_max:.8f}")
    print(f"out-of-range count: {out_count} / {values.size}")
    print(f"out-of-range ratio: {out_ratio:.6%}")
    print(f"lower violations: {lower_count}")
    print(f"upper violations: {upper_count}")

    out_indices = np.flatnonzero(out_mask)
    preview_count = min(10, len(out_indices))
    print("\nfirst out-of-range examples:")
    for idx in out_indices[:preview_count]:
        print(f"  row {int(idx)}: {values[idx]:.8f}")

    print("\nsuggested config changes:")
    print(f"  input_range: [{float(suggested_low)}, {float(suggested_high)}]")
    print(f"  symmetric input_range: [{-symmetric_bound}, {symmetric_bound}]")
    print("\nRegenerate the LUT and witness after changing the input range.")
    raise SystemExit(1)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--lut", default=None)
    parser.add_argument("--input", default=None)
    parser.add_argument("--expected-output", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--metadata-output", default=None)
    parser.add_argument("--limit", type=int, default=None, help="Number of rows to process. Omit or set 0 to process all rows.")
    parser.add_argument("--activation", default=None)
    args = parser.parse_args(argv)

    config = load_zk_gelu_config(args.config)
    apply_config(config)
    activation_spec = resolve_activation(args.activation, config)

    lut_file = args.lut or config.get("python_lut_path") or config.get(
        "lut_path", "formal/table/new_gelu_lut_0.25.json"
    )
    input_file = args.input or config.get("input_path", "gpt2_gelu_experiment/layer_0_input.npy")
    expected_output_file = args.expected_output or config.get(
        "expected_output_path", "gpt2_gelu_experiment/layer_0_output.npy"
    )
    output_json = args.output or config.get("python_witness_path") or config.get(
        "witness_path", "formal/new_witness_layer_0_new.json"
    )

    print(f"[Init] Loading LUT: {lut_file}")
    try:
        with open(lut_file, "r", encoding="utf-8") as f:
            lut = json.load(f)
    except FileNotFoundError:
        print(f"[Error] LUT not found: {lut_file}. Run gen_gelu_params.py first.")
        raise SystemExit(1)
    try:
        validate_lut(lut, config, activation_spec)
    except ValueError as error:
        print(f"[Error] Invalid LUT artifact: {error}")
        raise SystemExit(1) from error

    print(f"[Init] Loading input: {input_file}")
    if not os.path.exists(input_file):
        print(f"[Error] Input file not found: {input_file}")
        raise SystemExit(1)

    input_data = np.load(input_file).reshape(-1)
    output_data = None
    if expected_output_file and os.path.exists(expected_output_file):
        output_data = np.load(expected_output_file).reshape(-1)

    total_count = len(input_data)
    process_limit = resolve_process_limit(args.limit, total_count)
    print(f"[Info] Total input rows: {total_count}")
    print(f"[Info] Processing rows: {process_limit}")
    print(f"[Info] Target activation: {activation_spec.id}")
    validate_input_range(input_data, config, process_limit)

    if output_data is None:
        print(
            "[Info] Computing expected output from input with exact "
            f"{activation_spec.id}."
        )
        output_data = activation_spec.value_array(input_data[:process_limit])

    witness_list = []
    errors = []

    print("[Process] Generating witness...")
    for i in range(process_limit):
        witness = get_witness_for_input(input_data[i], lut)
        witness_list.append(witness)

        if output_data is not None:
            real_val = output_data[i]
            est_val = witness["simulated_output"]
            errors.append(abs(real_val - est_val))

    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(witness_list, f, indent=2)

    print(f"\n[Success] Witness saved: {output_json}")
    print("[Info] Fields: input_int, index, offset, v_l, m_l, v_r, m_r, hermite_output_int, hermite_remainder_int")

    if errors:
        paths = {
            "config_path": args.config,
            "lut_path": lut_file,
            "input_path": input_file,
            "expected_output_path": expected_output_file,
            "witness_path": output_json,
            "target_activation": activation_spec.id,
        }
        metadata = build_error_metadata(errors, config, paths, process_limit)
        print_error_report(metadata, input_data, output_data, witness_list)

        metadata_output = args.metadata_output or config.get("approximation_metadata_path")
        if metadata_output is None:
            metadata_output = os.path.splitext(output_json)[0] + "_approximation_metadata.json"

        metadata_path = Path(metadata_output)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        print(f"\n[Saved] Approximation metadata: {metadata_output}")

        if metadata["engineering_error_guard"]["passed"]:
            print(
                "\n[Engineering guard only — not a research threshold] "
                f"Pass: max error is below 0.01 with SCALE_VALUE={SCALE_VALUE}"
            )
        else:
            print(
                "\n[Engineering guard only — not a research threshold] "
                "Warning: max error is at least 0.01."
            )
    else:
        print("\n[Info] Expected output file not found; skipped approximation error metadata.")


if __name__ == "__main__":
    main()
