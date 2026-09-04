import argparse
import json
import math


def erf_approx(x):
    """Same A&S 7.1.26 erf approximation used by src/util/arithmetic.rs."""
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p = 0.3275911

    sign = -1.0 if x < 0.0 else 1.0
    x = abs(x)
    t = 1.0 / (1.0 + p * x)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * math.exp(-x * x)
    return sign * y


def gelu_zktorch(x):
    return 0.5 * x * (1.0 + erf_approx(x / math.sqrt(2.0)))


def gelu_exact_erf(x):
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))


def gelu_tanh_approx(x):
    inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)
    return 0.5 * x * (1.0 + math.tanh(inner))


def quantize(x, scale):
    return round(x * scale) / scale


def percentile(sorted_values, p):
    return sorted_values[int((len(sorted_values) - 1) * p)]


def flatten(values):
    if isinstance(values, list):
        result = []
        for value in values:
            result.extend(flatten(value))
        return result
    return [float(values)]


def load_inputs(path):
    with open(path) as f:
        payload = json.load(f)
    return flatten(payload["input_data"])


def summarize_errors(inputs, sf_log):
    scale = 1 << sf_log
    err_vs_erf = []
    err_vs_tanh = []

    for x in inputs:
        quantized_input = quantize(x, scale)
        quantized_output = quantize(gelu_zktorch(quantized_input), scale)

        reference_erf = gelu_exact_erf(x)
        reference_tanh = gelu_tanh_approx(x)

        err_vs_erf.append(abs(quantized_output - reference_erf))
        err_vs_tanh.append(abs(quantized_output - reference_tanh))

    err_vs_erf_sorted = sorted(err_vs_erf)
    err_vs_tanh_sorted = sorted(err_vs_tanh)

    q_min = round(min(inputs) * scale)
    q_max = round(max(inputs) * scale)

    return {
        "sf_log": sf_log,
        "scale": scale,
        "quantized_input_min": q_min,
        "quantized_input_max": q_max,
        "max_error_vs_erf": max(err_vs_erf),
        "mean_error_vs_erf": sum(err_vs_erf) / len(err_vs_erf),
        "p99_error_vs_erf": percentile(err_vs_erf_sorted, 0.99),
        "max_error_vs_tanh": max(err_vs_tanh),
        "mean_error_vs_tanh": sum(err_vs_tanh) / len(err_vs_tanh),
        "p99_error_vs_tanh": percentile(err_vs_tanh_sorted, 0.99),
    }


def main():
    parser = argparse.ArgumentParser(description="Estimate GELU quantization error for ZKTorch settings.")
    parser.add_argument("--input", default="input.json", help="Input JSON with an input_data field.")
    parser.add_argument("--min-sf-log", type=int, default=0)
    parser.add_argument("--max-sf-log", type=int, default=10)
    args = parser.parse_args()

    inputs = load_inputs(args.input)
    print(f"input_path={args.input}")
    print(f"count={len(inputs)}")
    print(f"input_range=[{min(inputs)}, {max(inputs)}]")
    print()
    print(
        "sf_log scale q_range max_err_erf mean_err_erf p99_err_erf "
        "max_err_tanh mean_err_tanh p99_err_tanh"
    )

    for sf_log in range(args.min_sf_log, args.max_sf_log + 1):
        row = summarize_errors(inputs, sf_log)
        print(
            f"{row['sf_log']:>6} "
            f"{row['scale']:>5} "
            f"[{row['quantized_input_min']},{row['quantized_input_max']}] "
            f"{row['max_error_vs_erf']:.8g} "
            f"{row['mean_error_vs_erf']:.8g} "
            f"{row['p99_error_vs_erf']:.8g} "
            f"{row['max_error_vs_tanh']:.8g} "
            f"{row['mean_error_vs_tanh']:.8g} "
            f"{row['p99_error_vs_tanh']:.8g}"
        )


if __name__ == "__main__":
    main()
