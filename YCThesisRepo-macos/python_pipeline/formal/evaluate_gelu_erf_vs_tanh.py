from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List


DEFAULT_RANGES = [
    ("circuit_range", -64.0, 64.0),
    ("gpt2_wikitext2_observed", -36.88050079345703, 63.0737190246582),
    ("zktorch_layer0_cq8192_sf8", -16.0, 16.0),
]


def gelu_erf(x: float) -> float:
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))


def gelu_tanh(x: float) -> float:
    inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x**3))
    return 0.5 * x * (1.0 + math.tanh(inner))


def percentile(sorted_values: List[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    position = (len(sorted_values) - 1) * q / 100.0
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight)


def summarize_range(name: str, x_min: float, x_max: float, num_points: int) -> Dict[str, object]:
    if num_points < 2:
        raise ValueError("--num-points must be at least 2")

    step = (x_max - x_min) / float(num_points - 1)
    abs_values: List[float] = []
    sum_abs = 0.0
    sum_sq = 0.0
    max_abs = -1.0
    max_signed = -math.inf
    min_signed = math.inf
    argmax = {
        "x": float("nan"),
        "erf_gelu": float("nan"),
        "tanh_gelu": float("nan"),
        "signed_diff": float("nan"),
        "abs_diff": float("nan"),
    }

    for i in range(num_points):
        x = x_min + step * i
        erf_value = gelu_erf(x)
        tanh_value = gelu_tanh(x)
        signed = tanh_value - erf_value
        abs_diff = abs(signed)

        abs_values.append(abs_diff)
        sum_abs += abs_diff
        sum_sq += signed * signed
        max_signed = max(max_signed, signed)
        min_signed = min(min_signed, signed)
        if abs_diff > max_abs:
            max_abs = abs_diff
            argmax = {
                "x": float(x),
                "erf_gelu": float(erf_value),
                "tanh_gelu": float(tanh_value),
                "signed_diff": float(signed),
                "abs_diff": float(abs_diff),
            }

    abs_values.sort()
    return {
        "name": name,
        "x_min": float(x_min),
        "x_max": float(x_max),
        "num_points": int(num_points),
        "definition": {
            "erf_gelu": "0.5 * x * (1 + erf(x / sqrt(2)))",
            "tanh_gelu": "0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3)))",
            "signed_diff": "tanh_gelu - erf_gelu",
        },
        "max_abs_error": float(max_abs),
        "argmax_abs_error": argmax,
        "mean_abs_error": float(sum_abs / num_points),
        "median_abs_error": percentile(abs_values, 50),
        "p95_abs_error": percentile(abs_values, 95),
        "p99_abs_error": percentile(abs_values, 99),
        "p999_abs_error": percentile(abs_values, 99.9),
        "rmse": float(math.sqrt(sum_sq / num_points)),
        "max_signed_diff": float(max_signed),
        "min_signed_diff": float(min_signed),
    }


def parse_range(value: str) -> tuple[str, float, float]:
    parts = value.split(":")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("range must be name:min:max")
    name, x_min, x_max = parts
    return name, float(x_min), float(x_max)


def write_markdown(output_path: Path, summaries: Iterable[Dict[str, object]], json_path: Path) -> None:
    lines: List[str] = [
        "# Erf GELU vs Tanh-Approx GELU Pure Function Error",
        "",
        "本實驗只比較兩個 GELU 定義本身的差異，不包含 fixed-point quantization、LUT interpolation 或 GPT-2 end-to-end drift。",
        "",
        "```text",
        "erf GELU  = 0.5 * x * (1 + erf(x / sqrt(2)))",
        "tanh GELU = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3)))",
        "error     = tanh GELU - erf GELU",
        "```",
        "",
        f"完整 JSON 結果：`{json_path.as_posix()}`",
        "",
        "## Summary",
        "",
        "| range | x min | x max | points | max abs | mean abs | p99 abs | RMSE | argmax x | signed diff at argmax |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for item in summaries:
        argmax = item["argmax_abs_error"]
        lines.append(
            "| {name} | {x_min:.6g} | {x_max:.6g} | {num_points} | "
            "{max_abs_error:.6e} | {mean_abs_error:.6e} | {p99_abs_error:.6e} | "
            "{rmse:.6e} | {argmax_x:.6f} | {signed:.6e} |".format(
                name=item["name"],
                x_min=item["x_min"],
                x_max=item["x_max"],
                num_points=item["num_points"],
                max_abs_error=item["max_abs_error"],
                mean_abs_error=item["mean_abs_error"],
                p99_abs_error=item["p99_abs_error"],
                rmse=item["rmse"],
                argmax_x=argmax["x"],
                signed=argmax["signed_diff"],
            )
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- 這個數字可作為 ZKTorch-style GPT-2 replacement 的 baseline drift 下限之一，因為 ZKTorch eval 目前把 GPT-2 的 tanh-approx GELU 換成 exact-erf GELU。",
            "- 後續比較 ZKTorch quantization 或 Hermite-LUT approximation 時，應把這裡的 activation-form error 和 fixed-point / LUT error 分開描述。",
            "- 若要和 GPT-2 full WikiText-2 observed range 對齊，可優先引用 `gpt2_wikitext2_observed` 那列。",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare exact-erf GELU and GPT-2 tanh-approx GELU as pure functions.")
    parser.add_argument("--num-points", type=int, default=1_000_001, help="Uniform grid size for each range.")
    parser.add_argument(
        "--range",
        action="append",
        type=parse_range,
        dest="ranges",
        help="Custom range in name:min:max format. Can be passed multiple times.",
    )
    parser.add_argument("--output-dir", default="experiments/gelu_erf_vs_tanh_function")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ranges = args.ranges or DEFAULT_RANGES

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "erf_vs_tanh_gelu_error.json"
    md_path = output_dir / "erf_vs_tanh_gelu_error_summary.md"

    summaries = [summarize_range(name, x_min, x_max, args.num_points) for name, x_min, x_max in ranges]
    output = {
        "experiment": "erf_vs_tanh_gelu_pure_function_error",
        "num_points_per_range": int(args.num_points),
        "ranges": summaries,
    }

    json_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    write_markdown(md_path, summaries, json_path)

    print(f"[Saved] {json_path}")
    print(f"[Saved] {md_path}")
    for item in summaries:
        print(
            "{name}: max_abs={max_abs_error:.6e}, mean_abs={mean_abs_error:.6e}, "
            "rmse={rmse:.6e}, argmax_x={x:.6f}".format(
                name=item["name"],
                max_abs_error=item["max_abs_error"],
                mean_abs_error=item["mean_abs_error"],
                rmse=item["rmse"],
                x=item["argmax_abs_error"]["x"],
            )
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
