from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path
from typing import Any

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Find WikiText prompts whose single GPT-2 GELU layer has the widest input range."
    )
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--dataset-file", required=True)
    parser.add_argument("--max-samples", type=int, default=100000)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def load_texts(path: str, max_samples: int) -> list[str]:
    texts: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or (text.startswith("=") and text.endswith("=")):
            continue
        texts.append(text)
        if len(texts) >= max_samples:
            break
    return texts


def make_extreme(
    value: float,
    flat_index: int,
    shape: tuple[int, ...],
    input_ids: list[int],
    tokenizer: GPT2Tokenizer,
) -> dict[str, Any]:
    tensor_index = list(torch.unravel_index(torch.tensor(flat_index), shape))
    tensor_index = [int(x.item()) for x in tensor_index]
    token_position = tensor_index[1] if len(tensor_index) >= 2 else None
    hidden_index = tensor_index[-1] if tensor_index else None
    token_id = None
    token = None
    if token_position is not None and token_position < len(input_ids):
        token_id = int(input_ids[token_position])
        token = tokenizer.decode([token_id])
    return {
        "value": value,
        "tensor_index": tensor_index,
        "token_position": token_position,
        "hidden_index": hidden_index,
        "token_id": token_id,
        "token": token,
    }


def main() -> int:
    args = parse_args()
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    tokenizer_name = args.tokenizer or args.model
    tokenizer = GPT2Tokenizer.from_pretrained(tokenizer_name, local_files_only=args.local_files_only)
    model = GPT2LMHeadModel.from_pretrained(args.model, local_files_only=args.local_files_only)
    model.eval()
    model.to(device)
    model.config.use_cache = False

    current: dict[str, Any] = {}
    sample_layer_stats: dict[int, dict[str, Any]] = {}
    top_ranges: list[tuple[float, int, dict[str, Any]]] = []
    sequence = 0

    handles = []
    for layer_idx, block in enumerate(model.transformer.h):
        def make_hook(i: int):
            def hook_fn(module, hook_in, hook_out):
                x = hook_in[0].detach().to("cpu").float()
                local_min_tensor = x.min()
                local_max_tensor = x.max()
                local_min = float(local_min_tensor.item())
                local_max = float(local_max_tensor.item())
                input_ids = current["input_ids"]
                sample_layer_stats[i] = {
                    "layer": i,
                    "min": local_min,
                    "max": local_max,
                    "range": local_max - local_min,
                    "argmin": make_extreme(
                        local_min,
                        int(torch.argmin(x).item()),
                        tuple(x.shape),
                        input_ids,
                        tokenizer,
                    ),
                    "argmax": make_extreme(
                        local_max,
                        int(torch.argmax(x).item()),
                        tuple(x.shape),
                        input_ids,
                        tokenizer,
                    ),
                }

            return hook_fn

        handles.append(block.mlp.act.register_forward_hook(make_hook(layer_idx)))

    texts = load_texts(args.dataset_file, args.max_samples)
    token_count = 0
    try:
        with torch.no_grad():
            for idx, text in enumerate(texts):
                encoded = tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=args.max_length,
                )
                input_ids = encoded["input_ids"][0].detach().to("cpu").tolist()
                token_count += int(encoded["input_ids"].numel())
                current["input_ids"] = input_ids
                sample_layer_stats = {}
                encoded = {k: v.to(device) for k, v in encoded.items()}
                _ = model(**encoded).logits

                for layer_stat in sample_layer_stats.values():
                    sequence += 1
                    record = {
                        "sample_index": idx,
                        "layer": layer_stat["layer"],
                        "min": layer_stat["min"],
                        "max": layer_stat["max"],
                        "range": layer_stat["range"],
                        "argmin": layer_stat["argmin"],
                        "argmax": layer_stat["argmax"],
                        "token_count": len(input_ids),
                        "text": text,
                    }
                    item = (float(layer_stat["range"]), sequence, record)
                    if len(top_ranges) < args.top_n:
                        heapq.heappush(top_ranges, item)
                    elif item[0] > top_ranges[0][0]:
                        heapq.heapreplace(top_ranges, item)

                if (idx + 1) % 100 == 0:
                    print(f"[Progress] {idx + 1}/{len(texts)} samples")
    finally:
        for handle in handles:
            handle.remove()

    output = {
        "model": args.model,
        "tokenizer": tokenizer_name,
        "dataset_file": args.dataset_file,
        "max_samples": args.max_samples,
        "max_length": args.max_length,
        "sample_count": len(texts),
        "token_count": token_count,
        "top_n": args.top_n,
        "top_ranges": [
            record for _, _, record in sorted(top_ranges, key=lambda item: item[0], reverse=True)
        ],
    }

    print(json.dumps(output, indent=2))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"[Saved] {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
