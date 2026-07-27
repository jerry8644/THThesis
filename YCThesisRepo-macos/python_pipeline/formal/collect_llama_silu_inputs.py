from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, LlamaForCausalLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture native LLaMA gate-projection values before SiLU."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    scan = commands.add_parser("scan", help="Scan local text through every LLaMA layer.")
    scan.add_argument("--model", required=True)
    scan.add_argument("--tokenizer", required=True)
    scan.add_argument("--dataset-file", required=True)
    scan.add_argument("--max-samples", type=int, default=100000)
    scan.add_argument("--max-length", type=int, default=16)
    scan.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    scan.add_argument("--seed", type=int, default=0)
    scan.add_argument("--output", required=True)
    return parser.parse_args()


def load_texts(path: str, max_samples: int) -> list[str]:
    texts: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        texts.append(text)
        if len(texts) >= max_samples:
            break
    return texts


def run_scan(args: argparse.Namespace) -> int:
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        local_files_only=True,
    )
    model = LlamaForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.float32,
    )
    model.eval()
    model.to(device)
    model.config.use_cache = False

    current_layer_values: dict[int, torch.Tensor] = {}
    handles = []
    for layer_index, block in enumerate(model.model.layers):
        def remember_output(index: int):
            def hook(_module, _inputs, output):
                current_layer_values[index] = output.detach().cpu().float()

            return hook

        handles.append(
            block.mlp.gate_proj.register_forward_hook(remember_output(layer_index))
        )

    records: list[dict[str, Any]] = []
    try:
        with torch.no_grad():
            for sample_index, text in enumerate(
                load_texts(args.dataset_file, args.max_samples)
            ):
                current_layer_values.clear()
                encoded = tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=args.max_length,
                )
                encoded = {name: value.to(device) for name, value in encoded.items()}
                model(**encoded)

                for layer_index in sorted(current_layer_values):
                    values = current_layer_values[layer_index]
                    records.append(
                        {
                            "sample_index": sample_index,
                            "layer_index": layer_index,
                            "min": float(values.min().item()),
                            "max": float(values.max().item()),
                        }
                    )
    finally:
        for handle in handles:
            handle.remove()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps({"sample_layer_records": records}, indent=2),
        encoding="utf-8",
    )
    return 0


def main() -> int:
    args = parse_args()
    if args.command == "scan":
        return run_scan(args)
    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
