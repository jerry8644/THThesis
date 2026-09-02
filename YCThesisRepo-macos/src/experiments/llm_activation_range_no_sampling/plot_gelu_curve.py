import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import torch
import torch.nn.functional as functional


CURVE_POINT_COUNT = 4_000
HISTOGRAM_BIN_WIDTH = 0.05
READ_CHUNK_SIZE = 5_000_000

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
RESULTS_ROOT = REPOSITORY_ROOT / "results" / "gelu_input_values"

MODEL_PROFILES = {
    "gpt2": {
        "model_label": "GPT-2",
        "output_name": "gelu_curve_with_input_distribution.png",
        "csv_output_name": "gelu_input_bin_counts.csv",
        "datasets": (
            {
                "label": "LAMBADA",
                "directory": RESULTS_ROOT / "gpt2_lambada",
                "color": "#ff7f0e",
            },
            {
                "label": "WikiText-2",
                "directory": RESULTS_ROOT / "gpt2_wikitext2",
                "color": "#2ca02c",
            },
        ),
    },
    "llama-3.2-1b": {
        "model_label": "Llama-3.2-1B",
        "output_name": "silu_curve_with_input_distribution.png",
        "csv_output_name": "silu_input_bin_counts.csv",
        "datasets": (
            {
                "label": "LAMBADA",
                "directory": RESULTS_ROOT / "llama_3_2_1b_lambada",
                "color": "#ff7f0e",
            },
            {
                "label": "WikiText-2",
                "directory": RESULTS_ROOT / "llama_3_2_1b_wikitext2",
                "color": "#2ca02c",
            },
        ),
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot a GELU or SiLU curve with full input distributions."
    )
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_PROFILES),
        default="gpt2",
    )
    parser.add_argument(
        "--output",
        type=Path,
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
    )
    return parser.parse_args()


def activation_curve(values: torch.Tensor, activation_name: str) -> torch.Tensor:
    if activation_name in {"silu", "swish"}:
        return functional.silu(values)
    if activation_name in {"gelu_new", "gelu_fast", "gelu_pytorch_tanh"}:
        return functional.gelu(values, approximate="tanh")
    if activation_name in {"gelu", "gelu_pytorch"}:
        return functional.gelu(values, approximate="none")
    raise ValueError(f"Unsupported activation: {activation_name}")


def activation_label(activation_name: str) -> str:
    if activation_name in {"silu", "swish"}:
        return "SiLU"
    if activation_name in {"gelu_new", "gelu_fast", "gelu_pytorch_tanh"}:
        return "GELU (tanh approximation)"
    if activation_name in {"gelu", "gelu_pytorch"}:
        return "Exact GELU"
    raise ValueError(f"Unsupported activation: {activation_name}")


def load_metadata(dataset_directory: Path) -> dict:
    metadata_path = dataset_directory / "metadata.json"
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def scan_value_range(dataset_directory: Path) -> tuple[float, float, int]:
    metadata = load_metadata(dataset_directory)
    observed_min = float("inf")
    observed_max = float("-inf")
    total_value_count = 0

    for layer in metadata["layers"]:
        layer_path = dataset_directory / layer["file"]
        values = np.memmap(layer_path, dtype=np.float32, mode="r")

        if values.size != layer["value_count"]:
            raise ValueError(
                f"Value-count mismatch for {layer_path}: "
                f"metadata={layer['value_count']}, file={values.size}"
            )

        total_value_count += values.size
        for start in range(0, values.size, READ_CHUNK_SIZE):
            chunk = values[start : start + READ_CHUNK_SIZE]
            chunk_min = float(np.min(chunk))
            chunk_max = float(np.max(chunk))
            if not math.isfinite(chunk_min) or not math.isfinite(chunk_max):
                raise ValueError(f"Non-finite value found in {layer_path}")
            observed_min = min(observed_min, chunk_min)
            observed_max = max(observed_max, chunk_max)

        del values

    return observed_min, observed_max, total_value_count


def make_bin_edges(observed_min: float, observed_max: float) -> np.ndarray:
    minimum_index = math.floor(observed_min / HISTOGRAM_BIN_WIDTH)
    maximum_index = math.ceil(observed_max / HISTOGRAM_BIN_WIDTH)
    if maximum_index == minimum_index:
        maximum_index += 1
    bin_count = maximum_index - minimum_index
    input_min = minimum_index * HISTOGRAM_BIN_WIDTH
    return input_min + np.arange(bin_count + 1) * HISTOGRAM_BIN_WIDTH


def count_all_values(
    dataset_directory: Path,
    bin_edges: np.ndarray,
) -> tuple[np.ndarray, int, int]:
    metadata = load_metadata(dataset_directory)
    counts = np.zeros(len(bin_edges) - 1, dtype=np.int64)
    total_value_count = 0
    in_range_value_count = 0

    for layer in metadata["layers"]:
        layer_path = dataset_directory / layer["file"]
        values = np.memmap(layer_path, dtype=np.float32, mode="r")

        if values.size != layer["value_count"]:
            raise ValueError(
                f"Value-count mismatch for {layer_path}: "
                f"metadata={layer['value_count']}, file={values.size}"
            )

        total_value_count += values.size
        for start in range(0, values.size, READ_CHUNK_SIZE):
            chunk = values[start : start + READ_CHUNK_SIZE]
            chunk_counts, _ = np.histogram(chunk, bins=bin_edges)
            counts += chunk_counts
            in_range_value_count += int(chunk_counts.sum())

        del values

    return counts, total_value_count, in_range_value_count


def histogram_quantile(
    bin_edges: np.ndarray,
    counts: np.ndarray,
    quantile: float,
) -> float:
    cumulative_counts = np.cumsum(counts)
    target_count = quantile * cumulative_counts[-1]
    bin_index = int(np.searchsorted(cumulative_counts, target_count, side="left"))
    bin_index = min(bin_index, len(counts) - 1)

    count_before_bin = cumulative_counts[bin_index - 1] if bin_index > 0 else 0
    count_inside_bin = counts[bin_index]
    if count_inside_bin == 0:
        return float(bin_edges[bin_index])

    fraction_inside_bin = (target_count - count_before_bin) / count_inside_bin
    bin_width = bin_edges[bin_index + 1] - bin_edges[bin_index]
    return float(bin_edges[bin_index] + fraction_inside_bin * bin_width)


def make_raw_count_formatter(maximum_count: int) -> FuncFormatter:
    exponent = math.floor(math.log10(maximum_count))
    scale = 10**exponent

    def format_raw_count(value: float, _position: float) -> str:
        if value == 0:
            return "0"
        return rf"${value / scale:g}\times 10^{{{exponent}}}$"

    return FuncFormatter(format_raw_count)


def save_bin_counts_csv(
    output_path: Path,
    bin_edges: np.ndarray,
    dataset_results: list[dict],
) -> None:
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            (
                "bin_start_inclusive",
                "bin_end_exclusive",
                "bin_center",
                "lambada_count",
                "wikitext2_count",
            )
        )
        for index, bin_center in enumerate(bin_centers):
            writer.writerow(
                (
                    f"{bin_edges[index]:.2f}",
                    f"{bin_edges[index + 1]:.2f}",
                    f"{bin_center:.3f}",
                    int(dataset_results[0]["counts"][index]),
                    int(dataset_results[1]["counts"][index]),
                )
            )


def main() -> None:
    args = parse_args()
    profile = MODEL_PROFILES[args.model]
    datasets = profile["datasets"]
    output_path = args.output or Path(__file__).with_name(profile["output_name"])
    csv_output_path = args.csv_output or Path(__file__).with_name(
        profile["csv_output_name"]
    )

    metadata_by_dataset = [
        load_metadata(dataset["directory"])
        for dataset in datasets
    ]
    model_names = {metadata["model"] for metadata in metadata_by_dataset}
    activation_names = {
        metadata["activation"]
        for metadata in metadata_by_dataset
    }
    layer_counts = {
        metadata["layer_count"]
        for metadata in metadata_by_dataset
    }
    if len(model_names) != 1 or len(activation_names) != 1 or len(layer_counts) != 1:
        raise ValueError(
            "Dataset metadata must use the same model, activation, and layer count."
        )

    activation_name = activation_names.pop()
    curve_label = activation_label(activation_name)
    layer_count = layer_counts.pop()

    scanned_datasets = []
    for dataset in datasets:
        observed_min, observed_max, total_count = scan_value_range(
            dataset["directory"]
        )
        scanned_datasets.append(
            {
                **dataset,
                "observed_min": observed_min,
                "observed_max": observed_max,
                "scanned_total_count": total_count,
            }
        )
        print(
            f"{dataset['label']}: observed range "
            f"[{observed_min:g}, {observed_max:g}] across {total_count:,} values"
        )

    observed_min = min(dataset["observed_min"] for dataset in scanned_datasets)
    observed_max = max(dataset["observed_max"] for dataset in scanned_datasets)
    bin_edges = make_bin_edges(observed_min, observed_max)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    input_min = float(bin_edges[0])
    input_max = float(bin_edges[-1])

    dataset_results = []
    for dataset in scanned_datasets:
        counts, total_count, in_range_count = count_all_values(
            dataset["directory"],
            bin_edges,
        )
        if total_count != dataset["scanned_total_count"]:
            raise ValueError(
                f"Value count changed while scanning {dataset['directory']}"
            )
        if in_range_count != total_count:
            raise ValueError(
                f"Histogram omitted {total_count - in_range_count:,} values from "
                f"{dataset['directory']}"
            )

        dataset_results.append(
            {
                **dataset,
                "counts": counts,
                "total_count": total_count,
                "in_range_count": in_range_count,
                "p0_1": histogram_quantile(bin_edges, counts, 0.001),
                "median": histogram_quantile(bin_edges, counts, 0.5),
                "p99_9": histogram_quantile(bin_edges, counts, 0.999),
            }
        )
        print(
            f"{dataset['label']}: counted {total_count:,} values; "
            f"all values are inside [{input_min:g}, {input_max:g}]"
        )

    curve_inputs = torch.linspace(input_min, input_max, CURVE_POINT_COUNT)
    curve_outputs = activation_curve(curve_inputs, activation_name)

    central_min = min(result["p0_1"] for result in dataset_results)
    central_max = max(result["p99_9"] for result in dataset_results)
    central_margin = 0.1 * (central_max - central_min)
    maximum_bin_count = max(
        int(np.max(result["counts"]))
        for result in dataset_results
    )
    raw_count_formatter = make_raw_count_formatter(maximum_bin_count)

    figure = plt.figure(figsize=(15, 10))
    grid = figure.add_gridspec(
        2,
        2,
        height_ratios=(1.0, 1.15),
        width_ratios=(2.25, 1.0),
        hspace=0.32,
        wspace=0.25,
    )
    curve_axis = figure.add_subplot(grid[0, :])
    distribution_axis = figure.add_subplot(grid[1, 0])
    tails_axis = figure.add_subplot(grid[1, 1])

    curve_axis.plot(
        curve_inputs.numpy(),
        curve_outputs.numpy(),
        color="#1f77b4",
        linewidth=2.5,
        label=f"{curve_label} curve",
    )
    curve_axis.set_xlim(input_min, input_max)
    curve_axis.set_xlabel(f"{curve_label} input value")
    curve_axis.set_ylabel(f"{curve_label} output value")
    curve_axis.set_title(f"{curve_label} Curve Over the Full Observed Range")
    curve_axis.grid(alpha=0.22)

    summary_lines = []
    for dataset_result in dataset_results:
        color = dataset_result["color"]
        counts = dataset_result["counts"]
        label = dataset_result["label"]

        curve_axis.axvspan(
            dataset_result["p0_1"],
            dataset_result["p99_9"],
            color=color,
            alpha=0.14,
            label=(
                f"{label} central 99.8% "
                f"[{dataset_result['p0_1']:.2f}, {dataset_result['p99_9']:.2f}]"
            ),
        )
        curve_axis.axvline(
            dataset_result["p0_1"],
            color=color,
            linestyle="--",
            linewidth=1.2,
        )
        curve_axis.axvline(
            dataset_result["p99_9"],
            color=color,
            linestyle="--",
            linewidth=1.2,
        )

        distribution_axis.stairs(
            counts,
            bin_edges,
            color=color,
            linewidth=1.8,
            label=label,
        )
        distribution_axis.stairs(
            counts,
            bin_edges,
            color=color,
            fill=True,
            alpha=0.16,
        )
        distribution_axis.axvspan(
            dataset_result["p0_1"],
            dataset_result["p99_9"],
            color=color,
            alpha=0.07,
        )
        distribution_axis.axvline(
            dataset_result["p0_1"],
            color=color,
            linestyle="--",
            linewidth=1.2,
        )
        distribution_axis.axvline(
            dataset_result["median"],
            color=color,
            linestyle=":",
            linewidth=1.4,
        )
        distribution_axis.axvline(
            dataset_result["p99_9"],
            color=color,
            linestyle="--",
            linewidth=1.2,
        )

        nonzero = dataset_result["counts"] > 0
        tails_axis.scatter(
            bin_centers[nonzero],
            dataset_result["counts"][nonzero],
            color=color,
            s=8,
            alpha=0.75,
            linewidths=0,
            label=label,
        )

        summary_lines.append(
            f"{label}: p0.1={dataset_result['p0_1']:.2f}, "
            f"median={dataset_result['median']:.2f}, "
            f"p99.9={dataset_result['p99_9']:.2f}"
        )

    curve_axis.legend(loc="upper left")

    distribution_axis.set_xlim(
        central_min - central_margin,
        central_max + central_margin,
    )
    distribution_axis.set_xlabel(f"{curve_label} input value")
    distribution_axis.set_ylabel("Number of values per 0.05-wide bin")
    distribution_axis.set_title(
        "Central Distribution (Raw Counts; 99.8% Interval Highlighted)"
    )
    distribution_axis.yaxis.set_major_formatter(raw_count_formatter)
    distribution_axis.grid(alpha=0.2)
    distribution_axis.legend(loc="upper right")
    distribution_axis.text(
        0.02,
        0.96,
        "\n".join(summary_lines),
        transform=distribution_axis.transAxes,
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
    )

    tails_axis.set_xlim(input_min, input_max)
    tails_axis.set_xlabel(f"{curve_label} input value")
    tails_axis.set_ylabel("Number of values per 0.05-wide bin")
    tails_axis.set_title("Full Range (Non-empty Bins Only)")
    tails_axis.yaxis.set_major_formatter(raw_count_formatter)
    tails_axis.grid(alpha=0.2)
    tails_axis.legend(loc="upper right")

    figure.suptitle(
        f"{profile['model_label']} {curve_label} Input Distribution "
        f"Across All {layer_count} Layers",
        fontsize=16,
        y=0.98,
    )
    figure.text(
        0.5,
        0.015,
        (
            "All recorded values are counted without sampling. The central panel uses "
            "raw counts, as does the full-range panel. "
            "Percentiles are estimated from 0.05-wide bins."
        ),
        ha="center",
        fontsize=9,
        color="#444444",
    )
    figure.subplots_adjust(top=0.93, bottom=0.08)
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    save_bin_counts_csv(csv_output_path, bin_edges, dataset_results)

    print(f"Saved plot to: {output_path}")
    print(f"Saved bin counts to: {csv_output_path}")


if __name__ == "__main__":
    main()
