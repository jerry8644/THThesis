import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path
import argparse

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
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.eval()
captured = {}
layer_count = len(model.transformer.h)
running_min = [float("inf")] * layer_count
running_max = [float("-inf")] * layer_count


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

with torch.no_grad():
    for text in texts:
        captured.clear()
        encoded = tokenizer(text, return_tensors="pt")
        model(**encoded)

        for layer_index in range(layer_count):
            gelu_input = captured[layer_index]

            current_min = gelu_input.min().item()
            current_max = gelu_input.max().item()

            running_min[layer_index] = min(running_min[layer_index], current_min)
            running_max[layer_index] = max(running_max[layer_index], current_max)

for hook_handle in hook_handles:
    hook_handle.remove()

for dataset_file, sample_count in dataset_counts.items():
    print(
        "Dataset:",
        dataset_file,
        "sample count:",
        sample_count,
    )
print("Calibration text count:", len(texts))

for layer_index in range(layer_count):
    gelu_input = captured[layer_index]
    print(
        "Layer",
        layer_index,
        "running min",
        running_min[layer_index],
        "running max",
        running_max[layer_index],
    )
