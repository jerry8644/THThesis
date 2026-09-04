from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract one GPT-2 MLP GELU input tensor for a dataset prompt/layer.")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--dataset-file", required=True)
    parser.add_argument("--sample-index", type=int, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prefix", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    tokenizer_name = args.tokenizer or args.model
    tokenizer = GPT2Tokenizer.from_pretrained(tokenizer_name, local_files_only=args.local_files_only)
    model = GPT2LMHeadModel.from_pretrained(args.model, local_files_only=args.local_files_only)
    model.eval()
    model.to(device)
    model.config.use_cache = False

    if args.layer < 0 or args.layer >= len(model.transformer.h):
        raise ValueError(f"Invalid layer {args.layer}; GPT-2 has layers 0..{len(model.transformer.h) - 1}")

    texts = load_texts(args.dataset_file, args.sample_index + 1)
    if args.sample_index >= len(texts):
        raise ValueError(f"sample_index={args.sample_index} not available after filtering dataset file.")
    text = texts[args.sample_index]

    captured: dict[str, torch.Tensor] = {}

    def hook_fn(module, hook_in, hook_out):
        captured["gelu_input"] = hook_in[0].detach().to("cpu").float()

    handle = model.transformer.h[args.layer].mlp.act.register_forward_hook(hook_fn)
    try:
        encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_length)
        input_ids = encoded["input_ids"][0].detach().to("cpu").tolist()
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            _ = model(**encoded).logits
    finally:
        handle.remove()

    if "gelu_input" not in captured:
        raise RuntimeError("GELU input was not captured.")

    tensor = captured["gelu_input"]
    array = tensor.numpy().astype(np.float32, copy=False)
    flat = array.reshape(-1)
    min_idx = int(np.argmin(flat))
    max_idx = int(np.argmax(flat))

    def make_extreme(flat_index: int) -> dict[str, Any]:
        tensor_index = [int(x) for x in np.unravel_index(flat_index, array.shape)]
        token_position = tensor_index[1] if len(tensor_index) >= 2 else None
        hidden_index = tensor_index[-1] if tensor_index else None
        token_id = None
        token = None
        if token_position is not None and token_position < len(input_ids):
            token_id = int(input_ids[token_position])
            token = tokenizer.decode([token_id])
        return {
            "value": float(flat[flat_index]),
            "flat_index": int(flat_index),
            "tensor_index": tensor_index,
            "token_position": token_position,
            "hidden_index": hidden_index,
            "token_id": token_id,
            "token": token,
        }

    prefix = args.prefix or f"wikitext2_sample_{args.sample_index}_layer_{args.layer}_gelu_input"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    npy_path = output_dir / f"{prefix}.npy"
    json_path = output_dir / f"{prefix}.json"
    metadata_path = output_dir / f"{prefix}.metadata.json"

    np.save(npy_path, flat)
    json_path.write_text(json.dumps({"input_data": [flat.astype(float).tolist()]}, indent=2), encoding="utf-8")

    metadata = {
        "model": args.model,
        "tokenizer": tokenizer_name,
        "dataset_file": args.dataset_file,
        "sample_index": args.sample_index,
        "layer": args.layer,
        "max_length": args.max_length,
        "token_count": len(input_ids),
        "tensor_shape": list(array.shape),
        "flat_value_count": int(flat.size),
        "dtype": "float32",
        "min": float(flat[min_idx]),
        "max": float(flat[max_idx]),
        "range": float(flat[max_idx] - flat[min_idx]),
        "argmin": make_extreme(min_idx),
        "argmax": make_extreme(max_idx),
        "text": text,
        "npy_path": str(npy_path),
        "json_path": str(json_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"[Saved] {npy_path}")
    print(f"[Saved] {json_path}")
    print(f"[Saved] {metadata_path}")
    print(json.dumps({k: metadata[k] for k in ("sample_index", "layer", "token_count", "tensor_shape", "flat_value_count", "min", "max", "range", "argmin", "argmax")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
