import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path
import argparse
import json


MODEL_NAME = "gpt2"


def parse_args():
    parser = argparse.ArgumentParser(description="Measure GPT-2 GELU input ranges.")
    parser.add_argument(
        "--dataset-file",
        action="append",
        required=True,
    )
    parser.add_argument(
        "--max-samples-per-dataset",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--percentile-sample-size",
        type=int,
        default=100_000,
    )
    parser.add_argument(
        "--sampling-seed",
        type=int,
        default=0,
    )
    return parser.parse_args()


def load_texts(dataset_files, max_samples_per_dataset):
    texts = []
    dataset_counts = {}

    for dataset_file in dataset_files:
        path = Path(dataset_file)
        lines = path.read_text(encoding="utf-8").splitlines()
        loaded_count = 0

        for line in lines:
            text = line.strip()

            if text:
                texts.append(text)
                loaded_count += 1

            if loaded_count >= max_samples_per_dataset:
                break

        dataset_counts[str(path)] = loaded_count
    return texts, dataset_counts


args = parse_args()
sampling_generator = torch.Generator().manual_seed(args.sampling_seed)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.eval()
captured = {}
layer_count = len(model.transformer.h)
running_min = [float("inf")] * layer_count
running_max = [float("-inf")] * layer_count
percentile_samples = [torch.empty(0, dtype=torch.float32) for _ in range(layer_count)]
percentile_priorities = [
    torch.empty(0, dtype=torch.float32) for _ in range(layer_count)
]


def update_percentile_sample(layer_index, gelu_input):
    new_values = gelu_input.detach().to("cpu").float().flatten()
    new_priorities = torch.rand(
        new_values.numel(),
        generator=sampling_generator,
    )
    combined_values = torch.cat(
        [
            percentile_samples[layer_index],
            new_values,
        ]
    )
    combined_priorities = torch.cat(
        [
            percentile_priorities[layer_index],
            new_priorities,
        ]
    )

    if combined_values.numel() > args.percentile_sample_size:
        keep_indices = torch.topk(
            combined_priorities,
            k=args.percentile_sample_size,
            largest=False,
        ).indices
        combined_values = combined_values[keep_indices]
        combined_priorities = combined_priorities[keep_indices]

    percentile_samples[layer_index] = combined_values
    percentile_priorities[layer_index] = combined_priorities


def make_capture_hook(layer_index):
    def capture_gelu_input(module, inputs):
        gelu_input = inputs[0].detach()
        captured[layer_index] = gelu_input

    return capture_gelu_input


hook_handles = []

for layer_index, block in enumerate(model.transformer.h):
    gelu = block.mlp.act
    hook = gelu.register_forward_pre_hook(make_capture_hook(layer_index))
    hook_handles.append(hook)

texts, dataset_counts = load_texts(args.dataset_file, args.max_samples_per_dataset)
total_token_count = 0
longest_sample_token_count = 0

with torch.no_grad():
    for text in texts:
        captured.clear()
        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_length,
        )
        sample_token_count = encoded["input_ids"].shape[1]
        total_token_count += sample_token_count
        longest_sample_token_count = max(
            longest_sample_token_count,
            sample_token_count,
        )
        model(**encoded)

        for layer_index in range(layer_count):
            gelu_input = captured[layer_index]

            current_min = gelu_input.min().item()
            current_max = gelu_input.max().item()

            running_min[layer_index] = min(running_min[layer_index], current_min)
            running_max[layer_index] = max(running_max[layer_index], current_max)
            update_percentile_sample(layer_index, gelu_input)

for hook_handle in hook_handles:
    hook_handle.remove()

layer_stats = []
for layer_index in range(layer_count):
    layer_min = running_min[layer_index]
    layer_max = running_max[layer_index]
    samples = percentile_samples[layer_index]
    quantile_values = torch.quantile(
        samples,
        torch.tensor([0.001, 0.999]),
    )
    p0_1 = quantile_values[0].item()
    p99_9 = quantile_values[1].item()
    layer_stats.append(
        {
            "layer": layer_index,
            "min": layer_min,
            "max": layer_max,
            "range": layer_max - layer_min,
            "sampled_value_count": samples.numel(),
            "percentiles": {
                "p0_1": p0_1,
                "p99_9": p99_9,
                "range": p99_9 - p0_1,
                "coverage": 0.998,
            },
        }
    )

dataset_stats = []
for dataset_file, sample_count in dataset_counts.items():
    dataset_stats.append(
        {
            "path": dataset_file,
            "sample_count": sample_count,
        }
    )

report = {
    "model": MODEL_NAME,
    "activation": model.config.activation_function,
    "layer_count": layer_count,
    "datasets": dataset_stats,
    "calibration": {
        "sample_count": len(texts),
        "total_token_count": total_token_count,
        "max_length": args.max_length,
        "longest_sample_token_count": longest_sample_token_count,
        "max_samples_per_dataset": args.max_samples_per_dataset,
    },
    "percentile_sampling": {
        "method": "bottom_k_random_priority",
        "sample_size_per_layer": args.percentile_sample_size,
        "seed": args.sampling_seed,
        "quantiles": [0.001, 0.999],
    },
    "layers": layer_stats,
}

args.output.parent.mkdir(
    parents=True,
    exist_ok=True,
)
args.output.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)
print("Saved JSON:", args.output)
for dataset_file, sample_count in dataset_counts.items():
    print(
        "Dataset:",
        dataset_file,
        "sample count:",
        sample_count,
    )

print("Calibration text count:", len(texts))
print("Configured max length:", args.max_length)
print("Total token count:", total_token_count)
print("Longest sample token count:", longest_sample_token_count)

for layer_stat in layer_stats:
    percentiles = layer_stat["percentiles"]

    print(
        "Layer",
        layer_stat["layer"],
        "exact",
        layer_stat["min"],
        "to",
        layer_stat["max"],
        "p0.1-p99.9",
        percentiles["p0_1"],
        "to",
        percentiles["p99_9"],
        "percentile sampled valuer count",
        layer_stat["sampled_value_count"],
    )
