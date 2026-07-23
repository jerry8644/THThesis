from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure GPT-2 GELU input ranges over a text dataset."
    )
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--dataset-file", required=True)
    parser.add_argument("--max-samples", type=int, default=100000)
    parser.add_argument("--max-length", type=int, default=64)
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

    def empty_extreme() -> dict[str, Any]:
        return {
            "value": None,
            "sample_index": None,
            "layer": None,
            "tensor_index": None,
            "token_position": None,
            "hidden_index": None,
            "token_id": None,
            "token": None,
            "text": None,
        }

    layer_stats: list[dict[str, Any]] = [
        {
            "layer": i,
            "min": float("inf"),
            "max": float("-inf"),
            "sum": 0.0,
            "sum_sq": 0.0,
            "count": 0,
            "argmin": empty_extreme(),
            "argmax": empty_extreme(),
        }
        for i in range(len(model.transformer.h))
    ]

    global_argmin = empty_extreme()
    global_argmax = empty_extreme()

    def make_extreme(value: float, layer: int, flat_index: int, shape: tuple[int, ...]) -> dict[str, Any]:
        tensor_index = list(torch.unravel_index(torch.tensor(flat_index), shape))
        tensor_index = [int(x.item()) for x in tensor_index]
        token_position = tensor_index[1] if len(tensor_index) >= 2 else None
        hidden_index = tensor_index[-1] if len(tensor_index) >= 1 else None
        token_id = None
        token = None
        input_ids = current.get("input_ids")
        if input_ids is not None and token_position is not None and token_position < len(input_ids):
            token_id = int(input_ids[token_position])
            token = tokenizer.decode([token_id])
        return {
            "value": value,
            "sample_index": current.get("sample_index"),
            "layer": layer,
            "tensor_index": tensor_index,
            "token_position": token_position,
            "hidden_index": hidden_index,
            "token_id": token_id,
            "token": token,
            "text": current.get("text"),
        }

    handles = []
    for layer_idx, block in enumerate(model.transformer.h):
        def make_hook(i: int):
            def hook_fn(module, hook_in, hook_out):
                nonlocal global_argmin, global_argmax
                x = hook_in[0].detach().to("cpu").float()
                stats = layer_stats[i]
                local_min_tensor = x.min()
                local_max_tensor = x.max()
                local_min = float(local_min_tensor.item())
                local_max = float(local_max_tensor.item())
                if local_min < float(stats["min"]):
                    stats["min"] = local_min
                    stats["argmin"] = make_extreme(
                        local_min,
                        i,
                        int(torch.argmin(x).item()),
                        tuple(x.shape),
                    )
                if local_max > float(stats["max"]):
                    stats["max"] = local_max
                    stats["argmax"] = make_extreme(
                        local_max,
                        i,
                        int(torch.argmax(x).item()),
                        tuple(x.shape),
                    )
                if global_argmin["value"] is None or local_min < float(global_argmin["value"]):
                    global_argmin = stats["argmin"]
                if global_argmax["value"] is None or local_max > float(global_argmax["value"]):
                    global_argmax = stats["argmax"]
                stats["sum"] += float(x.sum().item())
                stats["sum_sq"] += float((x * x).sum().item())
                stats["count"] += int(x.numel())

            return hook_fn

        handles.append(block.mlp.act.register_forward_hook(make_hook(layer_idx)))

    texts = load_texts(args.dataset_file, args.max_samples)
    token_count = 0
    try:
        with torch.no_grad():
            for idx, text in enumerate(texts, start=1):
                encoded = tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=args.max_length,
                )
                current["sample_index"] = idx - 1
                current["text"] = text
                current["input_ids"] = encoded["input_ids"][0].detach().to("cpu").tolist()
                token_count += int(encoded["input_ids"].numel())
                encoded = {k: v.to(device) for k, v in encoded.items()}
                _ = model(**encoded).logits
                if idx % 100 == 0:
                    print(f"[Progress] {idx}/{len(texts)} samples")
    finally:
        for handle in handles:
            handle.remove()

    for stats in layer_stats:
        count = int(stats["count"])
        mean = float(stats["sum"]) / count if count else float("nan")
        mean_sq = float(stats["sum_sq"]) / count if count else float("nan")
        variance = max(mean_sq - mean * mean, 0.0) if count else float("nan")
        stats["mean"] = mean
        stats["std"] = variance**0.5

    global_min = min(float(s["min"]) for s in layer_stats)
    global_max = max(float(s["max"]) for s in layer_stats)
    total_values = sum(int(s["count"]) for s in layer_stats)

    output = {
        "model": args.model,
        "tokenizer": tokenizer_name,
        "dataset_file": args.dataset_file,
        "max_samples": args.max_samples,
        "max_length": args.max_length,
        "sample_count": len(texts),
        "token_count": token_count,
        "total_gelu_input_values": total_values,
        "global_min": global_min,
        "global_max": global_max,
        "global_argmin": global_argmin,
        "global_argmax": global_argmax,
        "layer_stats": layer_stats,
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
