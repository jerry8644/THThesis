from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer

try:
    from formal.zk_gelu_config import load_zk_gelu_config
    from formal.zk_simulated_gelu import ZkGeluQuantParams, ZkSimulatedGELU, compute_error_stats
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from formal.zk_gelu_config import load_zk_gelu_config
    from formal.zk_simulated_gelu import ZkGeluQuantParams, ZkSimulatedGELU, compute_error_stats


DEFAULT_TEXTS = [
    "The quick brown fox jumps over the lazy dog. ZKML is a technique for proving machine learning inference.",
    "Artificial intelligence systems use nonlinear activation functions inside neural networks.",
    "Zero knowledge proofs can verify computations while hiding private witness data.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate GPT-2 inference drift after replacing GELU with the repo's integer Hermite approximation."
    )
    parser.add_argument("--config", required=True, help="Experiment config.windows.json or config.wsl.json")
    parser.add_argument("--lut", default=None, help="Override LUT path. Defaults to python_lut_path/lut_path in config.")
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
        help="Reference GPT-2 GELU activation. Default preserves Hugging Face GPT-2 tanh-approx GELU.",
    )
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--progress-every", type=int, default=0, help="Print progress every N samples. 0 disables.")
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    parser.add_argument("--local-files-only", action="store_true", help="Do not download model/tokenizer files.")
    return parser.parse_args()


def load_texts(args: argparse.Namespace) -> List[str]:
    texts: List[str] = []
    if args.text:
        texts.extend(args.text)
    if args.texts_file:
        for line in Path(args.texts_file).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                texts.append(line)
    if args.dataset_file:
        for line in Path(args.dataset_file).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or (line.startswith("=") and line.endswith("=")):
                continue
            texts.append(line)
            if len(texts) >= args.max_samples:
                break
    if args.dataset == "wikitext":
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "The 'datasets' package is required for --dataset wikitext. "
                "Install it in your Windows conda environment with: pip install datasets"
            ) from exc

        dataset = load_dataset("wikitext", args.dataset_name, split=args.dataset_split)
        for row in dataset:
            text = str(row.get("text", "")).strip()
            # WikiText contains blank lines and section headings; skip both for this
            # sentence-level sanity evaluation.
            if not text or (text.startswith("=") and text.endswith("=")):
                continue
            texts.append(text)
            if len(texts) >= args.max_samples:
                break
    return texts or DEFAULT_TEXTS


def parse_patch_layers(value: str, layer_count: int) -> List[int]:
    if value.strip().lower() == "all":
        return list(range(layer_count))
    layers = sorted({int(x.strip()) for x in value.split(",") if x.strip()})
    for layer in layers:
        if layer < 0 or layer >= layer_count:
            raise ValueError(f"Invalid layer index {layer}; GPT-2 has layers 0..{layer_count - 1}")
    return layers


def tensor_stats(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    stats = compute_error_stats(a, b)
    return {k: (int(v) if k == "n" else float(v)) for k, v in stats.items()}


def next_token_nll(logits: torch.Tensor, input_ids: torch.Tensor) -> float:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    if shift_labels.numel() == 0:
        return float("nan")
    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="mean",
    )
    return float(loss.item())


def topk_overlap(logits_a: torch.Tensor, logits_b: torch.Tensor, k: int) -> Dict[str, float]:
    if k <= 0:
        return {"k": 0, "last_token_overlap": float("nan"), "all_position_mean_overlap": float("nan")}

    k = min(k, logits_a.size(-1))
    top_a = torch.topk(logits_a, k, dim=-1).indices
    top_b = torch.topk(logits_b, k, dim=-1).indices

    overlaps = []
    for a_row, b_row in zip(top_a.reshape(-1, k), top_b.reshape(-1, k)):
        overlaps.append(len(set(a_row.tolist()).intersection(b_row.tolist())) / k)

    last_overlap = len(set(top_a[:, -1, :].reshape(-1).tolist()).intersection(top_b[:, -1, :].reshape(-1).tolist())) / k
    return {
        "k": k,
        "last_token_overlap": float(last_overlap),
        "all_position_mean_overlap": float(sum(overlaps) / len(overlaps)) if overlaps else float("nan"),
    }


def last_token_topk(logits: torch.Tensor, tokenizer: GPT2Tokenizer, k: int) -> List[Dict[str, object]]:
    if k <= 0:
        return []

    last_logits = logits[:, -1, :].detach().to("cpu")
    probs = F.softmax(last_logits, dim=-1)
    k = min(k, last_logits.size(-1))
    values, indices = torch.topk(last_logits, k, dim=-1)

    out: List[Dict[str, object]] = []
    for rank in range(k):
        token_id = int(indices[0, rank].item())
        out.append(
            {
                "rank": rank + 1,
                "token_id": token_id,
                "token": tokenizer.decode([token_id]),
                "logit": float(values[0, rank].item()),
                "prob": float(probs[0, token_id].item()),
            }
        )
    return out


def kl_divergence(logits_base: torch.Tensor, logits_patched: torch.Tensor) -> Dict[str, float]:
    log_p = F.log_softmax(logits_base, dim=-1)
    log_q = F.log_softmax(logits_patched, dim=-1)
    p = log_p.exp()
    kl = (p * (log_p - log_q)).sum(dim=-1)
    return {
        "mean_kl": float(kl.mean().item()),
        "max_kl": float(kl.max().item()),
        "last_token_kl": float(kl[:, -1].mean().item()),
    }


def reference_gelu(x: torch.Tensor, hook_out: torch.Tensor, baseline_activation: str) -> torch.Tensor:
    if baseline_activation == "erf":
        return F.gelu(x, approximate="none")
    return hook_out


def make_zk_gelu(config: dict, lut_path: str, device: torch.device) -> ZkSimulatedGELU:
    params = ZkGeluQuantParams(
        step_size=float(int(config["scale_step"]) / int(config["scale_in"])),
        scale_value=int(config["scale_in"]),
        scale_slope=int(config["scale_coeff"]),
        scale_step=int(config["scale_step"]),
        bias=int(config["bias"]),
    )
    # remainder_bits=None matches the current full remainder witness generation.
    return ZkSimulatedGELU(lut_path=lut_path, params=params, remainder_bits=None).to(device)


def run_baseline(
    model: GPT2LMHeadModel,
    encoded: dict,
    baseline_activation: str,
) -> tuple[torch.Tensor, List[torch.Tensor]]:
    baseline_gelu: List[torch.Tensor] = [torch.empty(0)] * len(model.transformer.h)
    handles = []

    for i, block in enumerate(model.transformer.h):
        def make_hook(layer_idx: int):
            def hook_fn(module, hook_in, hook_out):
                y_ref = reference_gelu(hook_in[0], hook_out, baseline_activation)
                baseline_gelu[layer_idx] = y_ref.detach().to("cpu")
                if baseline_activation == "erf":
                    return y_ref

            return hook_fn

        handles.append(block.mlp.act.register_forward_hook(make_hook(i)))

    try:
        with torch.no_grad():
            logits = model(**encoded).logits.detach().to("cpu")
    finally:
        for handle in handles:
            handle.remove()

    return logits, baseline_gelu


def run_patched(
    model: GPT2LMHeadModel,
    encoded: dict,
    zk_gelu: ZkSimulatedGELU,
    baseline_gelu: Sequence[torch.Tensor],
    patch_layers: Sequence[int],
    baseline_activation: str,
) -> tuple[torch.Tensor, List[Dict[str, float]]]:
    layer_set = set(patch_layers)
    layer_reports: List[Dict[str, float]] = []
    handles = []

    for i, block in enumerate(model.transformer.h):
        def make_hook(layer_idx: int):
            def hook_fn(module, hook_in, hook_out):
                y_true = reference_gelu(hook_in[0], hook_out, baseline_activation)
                if layer_idx not in layer_set:
                    if baseline_activation == "erf":
                        return y_true
                    return None

                y_sim = zk_gelu(hook_in[0])

                local = tensor_stats(y_sim, y_true)
                drift = tensor_stats(y_sim.detach().to("cpu"), baseline_gelu[layer_idx])
                layer_reports.append(
                    {
                        "layer": layer_idx,
                        "local_mean_abs": local["mean_abs"],
                        "local_max_abs": local["max_abs"],
                        "local_rmse": local["rmse"],
                        "drift_mean_abs": drift["mean_abs"],
                        "drift_max_abs": drift["max_abs"],
                        "drift_rmse": drift["rmse"],
                    }
                )
                return y_sim

            return hook_fn

        handles.append(block.mlp.act.register_forward_hook(make_hook(i)))

    try:
        with torch.no_grad():
            logits = model(**encoded).logits.detach().to("cpu")
    finally:
        for handle in handles:
            handle.remove()

    layer_reports.sort(key=lambda x: int(x["layer"]))
    return logits, layer_reports


def evaluate_one_text(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    text: str,
    max_length: int,
    device: torch.device,
    zk_gelu: ZkSimulatedGELU,
    patch_layers: Sequence[int],
    topk: int,
    baseline_activation: str = "tanh",
) -> Dict[str, object]:
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    encoded = {k: v.to(device) for k, v in encoded.items()}
    input_ids_cpu = encoded["input_ids"].detach().to("cpu")

    baseline_logits, baseline_gelu = run_baseline(model, encoded, baseline_activation)
    patched_logits, layer_reports = run_patched(
        model, encoded, zk_gelu, baseline_gelu, patch_layers, baseline_activation
    )

    base_nll = next_token_nll(baseline_logits, input_ids_cpu)
    patched_nll = next_token_nll(patched_logits, input_ids_cpu)

    base_top1 = torch.argmax(baseline_logits[:, -1, :], dim=-1)
    patched_top1 = torch.argmax(patched_logits[:, -1, :], dim=-1)

    return {
        "text": text,
        "token_count": int(input_ids_cpu.shape[1]),
        "baseline_activation": baseline_activation,
        "patched_layers": list(patch_layers),
        "gelu_layer_errors": layer_reports,
        "logits_error": tensor_stats(patched_logits, baseline_logits),
        "kl_divergence": kl_divergence(baseline_logits, patched_logits),
        "topk_overlap": topk_overlap(baseline_logits, patched_logits, topk),
        "last_token_topk": {
            "baseline": last_token_topk(baseline_logits, tokenizer, topk),
            "patched": last_token_topk(patched_logits, tokenizer, topk),
        },
        "last_token_top1_match": bool(torch.equal(base_top1, patched_top1)),
        "baseline_nll": base_nll,
        "patched_nll": patched_nll,
        "delta_nll": float(patched_nll - base_nll) if not (math.isnan(base_nll) or math.isnan(patched_nll)) else float("nan"),
        "baseline_ppl": float(math.exp(base_nll)) if not math.isnan(base_nll) else float("nan"),
        "patched_ppl": float(math.exp(patched_nll)) if not math.isnan(patched_nll) else float("nan"),
    }


def aggregate(results: Sequence[Dict[str, object]]) -> Dict[str, float]:
    def values(key: str) -> List[float]:
        out = []
        for item in results:
            value = item
            for part in key.split("."):
                value = value[part]  # type: ignore[index]
            numeric = float(value)
            if not math.isnan(numeric):
                out.append(numeric)
        return out

    def mean(xs: Sequence[float]) -> float:
        return float(sum(xs) / len(xs)) if xs else float("nan")

    top1 = [1.0 if bool(item["last_token_top1_match"]) else 0.0 for item in results]
    weighted_baseline_nll = 0.0
    weighted_patched_nll = 0.0
    next_token_count = 0
    for item in results:
        token_count = int(item["token_count"])
        base_nll = float(item["baseline_nll"])
        patched_nll = float(item["patched_nll"])
        if token_count <= 1 or math.isnan(base_nll) or math.isnan(patched_nll):
            continue
        label_count = token_count - 1
        weighted_baseline_nll += base_nll * label_count
        weighted_patched_nll += patched_nll * label_count
        next_token_count += label_count

    token_weighted_baseline_nll = (
        weighted_baseline_nll / next_token_count if next_token_count else float("nan")
    )
    token_weighted_patched_nll = (
        weighted_patched_nll / next_token_count if next_token_count else float("nan")
    )

    return {
        "sample_count": len(results),
        "valid_nll_sample_count": len(values("baseline_nll")),
        "next_token_count": next_token_count,
        "mean_logits_max_abs": mean(values("logits_error.max_abs")),
        "mean_logits_mean_abs": mean(values("logits_error.mean_abs")),
        "mean_kl": mean(values("kl_divergence.mean_kl")),
        "mean_last_token_kl": mean(values("kl_divergence.last_token_kl")),
        "mean_topk_overlap": mean(values("topk_overlap.all_position_mean_overlap")),
        "last_token_top1_match_rate": mean(top1),
        "mean_baseline_nll": mean(values("baseline_nll")),
        "mean_patched_nll": mean(values("patched_nll")),
        "mean_delta_nll": mean(values("delta_nll")),
        "mean_baseline_ppl": mean(values("baseline_ppl")),
        "mean_patched_ppl": mean(values("patched_ppl")),
        "token_weighted_baseline_nll": token_weighted_baseline_nll,
        "token_weighted_patched_nll": token_weighted_patched_nll,
        "token_weighted_delta_nll": token_weighted_patched_nll - token_weighted_baseline_nll,
        "token_weighted_baseline_ppl": math.exp(token_weighted_baseline_nll)
        if not math.isnan(token_weighted_baseline_nll)
        else float("nan"),
        "token_weighted_patched_ppl": math.exp(token_weighted_patched_nll)
        if not math.isnan(token_weighted_patched_nll)
        else float("nan"),
    }


def main() -> int:
    args = parse_args()
    config = load_zk_gelu_config(args.config)
    lut_path = args.lut or config.get("python_lut_path") or config.get("lut_path")
    if not lut_path:
        raise ValueError("No LUT path found. Pass --lut or set python_lut_path/lut_path in config.")

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    tokenizer_name = args.tokenizer or args.model
    tokenizer = GPT2Tokenizer.from_pretrained(tokenizer_name, local_files_only=args.local_files_only)
    model = GPT2LMHeadModel.from_pretrained(args.model, local_files_only=args.local_files_only)
    model.eval()
    model.to(device)
    model.config.use_cache = False

    patch_layers = parse_patch_layers(args.patch_layers, len(model.transformer.h))
    zk_gelu = make_zk_gelu(config, lut_path, device)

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
                zk_gelu,
                patch_layers,
                args.topk,
                args.baseline_activation,
            )
        )

    output = {
        "config_path": args.config,
        "lut_path": str(lut_path),
        "model": args.model,
        "tokenizer": tokenizer_name,
        "device": str(device),
        "max_length": args.max_length,
        "dataset": args.dataset,
        "dataset_name": args.dataset_name if args.dataset else None,
        "dataset_split": args.dataset_split if args.dataset else None,
        "dataset_file": args.dataset_file,
        "baseline_activation": args.baseline_activation,
        "target_activation": config.get("target_activation") or config.get("activation") or "tanh",
        "patched_activation": "hermite_lut",
        "patch_layers": patch_layers,
        "quant_params": {
            "scale_in": int(config["scale_in"]),
            "scale_step": int(config["scale_step"]),
            "scale_coeff": int(config["scale_coeff"]),
            "bias": int(config["bias"]),
            "step_size": float(int(config["scale_step"]) / int(config["scale_in"])),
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
