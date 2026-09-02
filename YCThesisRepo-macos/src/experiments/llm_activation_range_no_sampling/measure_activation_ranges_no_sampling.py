import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path
import argparse
import json


def parse_args():
    parser = argparse.ArgumentParser(
        description="Save all LLM activation input values."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
    )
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


def get_activation_modules(model):
    model_type = model.config.model_type
    model_config = []
    if model_type == "gpt2":
        for layer_index, block in enumerate(model.transformer.h):
            model_config.append(
                (
                    layer_index,
                    f"transformer.h.{layer_index}.mlp.act",
                    block.mlp.act,
                )
            )
    elif model_type == "llama":
        for layer_index, layer in enumerate(model.model.layers):
            model_config.append(
                (
                    layer_index,
                    f"model.layers.{layer_index}.mlp.act_fn",
                    layer.mlp.act_fn,
                )
            )
    else:
        raise ValueError(f"Unsupported model type:{model_type}")
    return model_config


args = parse_args()
args.output.mkdir(
    parents=True,
    exist_ok=True,
)
tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model)
model.eval()
captured = {}
activation_layers = get_activation_modules(model)
layer_count = len(activation_layers)
metadata_path = args.output / "metadata.json"
if metadata_path.exists():
    raise FileExistsError(f"Output metadata file already exists: {metadata_path}")

all_values_paths = []
for layer_index in range(layer_count):
    layer_path = args.output / f"layer_{layer_index:02d}.bin"
    if layer_path.exists():
        raise FileExistsError(f"Output layer files already exist: {layer_path}")
    all_values_paths.append(layer_path)

all_value_counts = [0] * layer_count


def append_all_values(layer_index, activation_input):
    values = activation_input.detach().to("cpu").float().flatten()
    with all_values_paths[layer_index].open("ab") as value_file:
        values.numpy().tofile(value_file)
    all_value_counts[layer_index] += values.numel()


def make_capture_hook(layer_index):
    def capture_activation_input(module, inputs):
        activation_input = inputs[0].detach()
        captured[layer_index] = activation_input

    return capture_activation_input


hook_handles = []

for layer_index, layer_name, module in activation_layers:
    hook = module.register_forward_pre_hook(make_capture_hook(layer_index))
    hook_handles.append(hook)

texts, dataset_counts = load_texts(args.dataset_file, args.max_samples_per_dataset)
total_token_count = 0
longest_sample_token_count = 0

with torch.no_grad():
    for text_index, text in enumerate(texts, start=1):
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
            activation_input = captured[layer_index]
            append_all_values(layer_index, activation_input)

        if text_index % 10 == 0 or text_index == len(texts):
            print(f"Processed {text_index}/{len(texts)} texts")

for hook_handle in hook_handles:
    hook_handle.remove()

dataset_stats = []
for dataset_file, sample_count in dataset_counts.items():
    dataset_stats.append(
        {
            "path": dataset_file,
            "sample_count": sample_count,
        }
    )
if model.config.model_type == "gpt2":
    activation_name = model.config.activation_function
elif model.config.model_type == "llama":
    activation_name = model.config.hidden_act

layer_files = []
for layer_index, layer_name, _ in activation_layers:
    layer_files.append(
        {
            "layer_index": layer_index,
            "layer_name": layer_name,
            "file": all_values_paths[layer_index].name,
            "dtype": "float32",
            "value_count": all_value_counts[layer_index],
        }
    )

report = {
    "model": args.model,
    "activation": activation_name,
    "layer_count": layer_count,
    "datasets": dataset_stats,
    "calibration": {
        "sample_count": len(texts),
        "total_token_count": total_token_count,
        "max_length": args.max_length,
        "longest_sample_token_count": longest_sample_token_count,
        "max_samples_per_dataset": args.max_samples_per_dataset,
    },
    "layers": layer_files,
}

metadata_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)
print("Saved metadata:", metadata_path)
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
for layer_file in layer_files:
    print(
        "Layer",
        layer_file["layer_index"],
        layer_file["layer_name"],
        "saved value count",
        layer_file["value_count"],
        "file",
        layer_file["file"],
    )
