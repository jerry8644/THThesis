from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer

try:
    from formal.evaluate_gpt2_zk_gelu import (
        aggregate,
        evaluate_one_text,
        load_texts,
        parse_patch_layers,
    )
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from formal.evaluate_gpt2_zk_gelu import (
        aggregate,
        evaluate_one_text,
        load_texts,
        parse_patch_layers,
    )


class ZKTorchSimulatedGELU(torch.nn.Module):
    """Simulate ZKTorch's native Gelu basic block in PyTorch.

    ZKTorch quantizes input tensors as round(x * SF), evaluates exact-erf GELU
    on the dequantized value, then quantizes the output back with the same SF.
    GPT-2's original activation is the tanh approximation, so this module
    intentionally measures both activation-form drift and quantization drift.
    """

    def __init__(self, sf_log: int, quantize: bool = True) -> None:
        super().__init__()
        self.sf_log = int(sf_log)
        self.scale = float(1 << self.sf_log)
        self.quantize = bool(quantize)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quantize:
            x_eval = torch.round(x * self.scale) / self.scale
        else:
            x_eval = x

        y = F.gelu(x_eval, approximate="none")

        if self.quantize:
            y = torch.round(y * self.scale) / self.scale
        return y


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate GPT-2 inference drift after replacing GELU with a "
            "ZKTorch-style exact-erf GELU plus fixed-point quantization."
        )
    )
    parser.add_argument("--sf-log", type=int, default=8, help="ZKTorch scale_factor_log.")
    parser.add_argument(
        "--exact-erf-only",
        action="store_true",
        help="Disable quantization and only replace GPT-2 tanh GELU with exact-erf GELU.",
    )
    parser.add_argument("--model", default="gpt2", help="Hugging Face model id or local model directory.")
    parser.add_argument("--tokenizer", default=None, help="Tokenizer id/path. Defaults to --model.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--text", action="append", default=None, help="Text to evaluate. Can be passed multiple times.")
    parser.add_argument("--texts-file", default=None, help="UTF-8 text file, one sample per non-empty line.")
    parser.add_argument("--dataset", default=None, choices=["wikitext"], help="Optional dataset source.")
    parser.add_argument("--dataset-name", default="wikitext-2-raw-v1", help="Dataset config name for --dataset wikitext.")
    parser.add_argument("--dataset-split", default="test", help="Dataset split for --dataset.")
    parser.add_argument("--dataset-file", default=None, help="Local plain-text dataset file. One non-empty line is one sample.")
    parser.add_argument("--max-samples", type=int, default=100, help="Maximum dataset samples to evaluate.")
    parser.add_argument("--patch-layers", default="all", help="'all' or comma-separated layer indices, e.g. 0,1,2")
    parser.add_argument(
        "--baseline-activation",
        choices=["tanh", "erf"],
        default="tanh",
        help="Reference GPT-2 GELU activation. Use erf to remove tanh-vs-erf activation-form drift.",
    )
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--progress-every", type=int, default=0, help="Print progress every N samples. 0 disables.")
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    parser.add_argument("--local-files-only", action="store_true", help="Do not download model/tokenizer files.")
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

    patch_layers = parse_patch_layers(args.patch_layers, len(model.transformer.h))
    gelu = ZKTorchSimulatedGELU(sf_log=args.sf_log, quantize=not args.exact_erf_only).to(device)

    texts = load_texts(args)
    results = []
    for idx, text in enumerate(texts, start=1):
        if args.progress_every > 0 and (idx == 1 or idx % args.progress_every == 0 or idx == len(texts)):
            print(f"[Progress] Evaluating sample {idx}/{len(texts)}")
        results.append(
            evaluate_one_text(
                model,
                tokenizer,
                text,
                args.max_length,
                device,
                gelu,
                patch_layers,
                args.topk,
                args.baseline_activation,
            )
        )

    output = {
        "model": args.model,
        "tokenizer": tokenizer_name,
        "device": str(device),
        "max_length": args.max_length,
        "dataset": args.dataset,
        "dataset_name": args.dataset_name if args.dataset else None,
        "dataset_split": args.dataset_split if args.dataset else None,
        "dataset_file": args.dataset_file,
        "baseline_activation": args.baseline_activation,
        "patch_layers": patch_layers,
        "zktorch_semantics": {
            "activation": "exact-erf GELU",
            "gpt2_baseline_activation": "exact-erf GELU"
            if args.baseline_activation == "erf"
            else "tanh-approx GELU",
            "sf_log": int(args.sf_log),
            "scale_factor": int(1 << args.sf_log),
            "quantize": not args.exact_erf_only,
            "quantization_formula": "round(x * SF) / SF -> exact_gelu -> round(y * SF) / SF",
        },
        "aggregate": aggregate(results),
        "samples": results,
    }

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"[Saved] {out_path}")

    print(json.dumps(output["aggregate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
