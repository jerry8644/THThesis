from __future__ import annotations

import argparse
import hashlib
from importlib import metadata as importlib_metadata
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, LlamaForCausalLM


SCHEMA_VERSION = 1
CANONICAL_MODEL_ID = "meta-llama/Llama-2-7b-hf"
CANONICAL_DATASET_ID = "wikitext"
CANONICAL_DATASET_CONFIG = "wikitext-2-raw-v1"
CANONICAL_SPLIT = "test"
HOOK_DESCRIPTION = "mlp.gate_proj output (pre-SiLU)"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture native LLaMA gate-projection values before SiLU."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    scan = commands.add_parser(
        "scan",
        help="Scan local text through every LLaMA layer.",
    )
    scan.add_argument("--model", default=CANONICAL_MODEL_ID)
    scan.add_argument("--tokenizer", default=None)
    scan.add_argument("--dataset-file", required=True)
    scan.add_argument("--dataset-id", default=CANONICAL_DATASET_ID)
    scan.add_argument(
        "--dataset-config",
        default=CANONICAL_DATASET_CONFIG,
    )
    scan.add_argument("--split", default=CANONICAL_SPLIT)
    scan.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Development-only limit. Omit or use 0 to scan every sample.",
    )
    scan.add_argument("--max-length", type=int, default=16)
    scan.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    scan.add_argument("--seed", type=int, default=0)
    scan.add_argument("--output", required=True)

    extract = commands.add_parser(
        "extract",
        help="Replay and save the deterministic widest-range tensor.",
    )
    extract.add_argument("--scan", required=True)
    extract.add_argument("--output", required=True)
    extract.add_argument("--metadata-output", required=True)
    extract.add_argument("--device", choices=["cpu", "mps"], default=None)
    extract.add_argument("--tolerance", type=float, default=1e-5)

    return parser.parse_args(argv)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _package_version(name: str) -> str:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return "not-installed"


def load_text_entries(path: str, max_samples: int = 0) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for source_line_index, line in enumerate(lines):
        text = line.strip()
        if not text:
            continue
        entries.append(
            {
                "filtered_sample_index": len(entries),
                "source_line_index": source_line_index,
                "text": text,
            }
        )
        if max_samples > 0 and len(entries) >= max_samples:
            break
    return entries


def select_widest_record(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("Cannot select a widest-range record from an empty scan")
    return min(
        records,
        key=lambda record: (
            -float(record["range"]),
            int(record["filtered_sample_index"]),
            int(record["layer_index"]),
        ),
    )


def _set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _load_model_and_tokenizer(
    model_reference: str,
    tokenizer_reference: str,
    device_name: str,
):
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_reference,
        local_files_only=True,
    )
    model_kwargs: dict[str, Any] = {
        "local_files_only": True,
        "dtype": torch.float32,
        "low_cpu_mem_usage": True,
    }
    if device_name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
        model_kwargs["device_map"] = {"": "mps"}

    model = LlamaForCausalLM.from_pretrained(
        model_reference,
        **model_kwargs,
    )
    if device_name == "cpu":
        model.to(torch.device("cpu"))
    model.eval()
    model.config.use_cache = False
    return model, tokenizer


def _model_metadata(
    requested_model: str,
    requested_tokenizer: str,
    model,
    tokenizer,
) -> dict[str, Any]:
    model_config = model.config.to_dict()
    model_revision = getattr(model.config, "_commit_hash", None)
    tokenizer_revision = getattr(tokenizer, "init_kwargs", {}).get(
        "_commit_hash"
    )
    tokenizer_revision_source = "tokenizer metadata"
    if tokenizer_revision is None and requested_tokenizer == requested_model:
        tokenizer_revision = model_revision
        tokenizer_revision_source = (
            "model revision fallback (same repository)"
        )
    return {
        "requested_id": requested_model,
        "resolved_revision": model_revision,
        "config_sha256": sha256_json(model_config),
        "config": model_config,
        "tokenizer_requested_id": requested_tokenizer,
        "tokenizer_resolved_revision": tokenizer_revision,
        "tokenizer_revision_source": tokenizer_revision_source,
        "local_files_only": True,
    }


def _environment_metadata(device: str, seed: int) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": _package_version("datasets"),
        "numpy": np.__version__,
        "os": platform.platform(),
        "device": device,
        "seed": seed,
    }


def run_scan(args: argparse.Namespace) -> int:
    scan_started = time.perf_counter()
    if args.max_length != 16 and args.model == CANONICAL_MODEL_ID:
        raise ValueError("Canonical LLaMA scan requires --max-length 16")

    _set_deterministic_seed(args.seed)
    tokenizer_reference = args.tokenizer or args.model
    device = torch.device(args.device)
    model, tokenizer = _load_model_and_tokenizer(
        args.model,
        tokenizer_reference,
        args.device,
    )

    current_layer_values: dict[int, torch.Tensor] = {}
    handles = []
    for layer_index, block in enumerate(model.model.layers):

        def remember_output(index: int):
            def hook(_module, _inputs, output):
                current_layer_values[index] = (
                    output.detach().cpu().to(torch.float32)
                )

            return hook

        handles.append(
            block.mlp.gate_proj.register_forward_hook(
                remember_output(layer_index)
            )
        )

    entries = load_text_entries(args.dataset_file, args.max_samples)
    if not entries:
        raise ValueError("Dataset contains no non-whitespace samples")

    records: list[dict[str, Any]] = []
    sample_metadata: list[dict[str, Any]] = []
    try:
        with torch.inference_mode():
            for entry in entries:
                current_layer_values.clear()
                encoded = tokenizer(
                    entry["text"],
                    return_tensors="pt",
                    truncation=True,
                    max_length=args.max_length,
                )
                token_ids = encoded["input_ids"][0].tolist()
                attention_mask_tensor = encoded.get(
                    "attention_mask",
                    torch.ones_like(encoded["input_ids"]),
                )
                attention_mask = attention_mask_tensor[0].tolist()
                sample_metadata.append(
                    {
                        "filtered_sample_index": entry[
                            "filtered_sample_index"
                        ],
                        "source_line_index": entry["source_line_index"],
                        "text_sha256": hashlib.sha256(
                            entry["text"].encode("utf-8")
                        ).hexdigest(),
                        "token_ids": token_ids,
                        "attention_mask": attention_mask,
                        "effective_token_count": int(sum(attention_mask)),
                    }
                )
                encoded = {
                    name: value.to(device)
                    for name, value in encoded.items()
                }
                model.model(**encoded)

                if len(current_layer_values) != len(model.model.layers):
                    raise RuntimeError(
                        "Hook did not visit every configured LLaMA layer: "
                        f"expected {len(model.model.layers)}, "
                        f"captured {len(current_layer_values)}"
                    )

                for layer_index in range(len(model.model.layers)):
                    values = current_layer_values[layer_index]
                    minimum = float(values.min().item())
                    maximum = float(values.max().item())
                    records.append(
                        {
                            "filtered_sample_index": entry[
                                "filtered_sample_index"
                            ],
                            "source_line_index": entry[
                                "source_line_index"
                            ],
                            "layer_index": layer_index,
                            "hook_location": (
                                f"model.layers[{layer_index}]."
                                f"{HOOK_DESCRIPTION}"
                            ),
                            "tensor_shape": list(values.shape),
                            "flattened_count": int(values.numel()),
                            "saved_dtype": "float32",
                            "min": minimum,
                            "max": maximum,
                            "range": maximum - minimum,
                        }
                    )
                completed = int(entry["filtered_sample_index"]) + 1
                if completed == 1 or completed % 100 == 0:
                    elapsed = time.perf_counter() - scan_started
                    print(
                        f"Scanned {completed}/{len(entries)} samples "
                        f"across {len(model.model.layers)} layers "
                        f"({elapsed:.1f}s elapsed)",
                        flush=True,
                    )
    finally:
        for handle in handles:
            handle.remove()

    selection = dict(select_widest_record(records))
    scan = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "llama_pre_silu_scan",
        "model": _model_metadata(
            args.model,
            tokenizer_reference,
            model,
            tokenizer,
        ),
        "dataset": {
            "id": args.dataset_id,
            "configuration": args.dataset_config,
            "split": args.split,
            "source_file": args.dataset_file,
            "source_file_sha256": sha256_file(args.dataset_file),
            "filtering_rule": (
                "preserve file order; each non-whitespace line is one sample"
            ),
            "usable_sample_count": len(
                load_text_entries(args.dataset_file, 0)
            ),
            "scanned_sample_count": len(entries),
        },
        "execution": {
            "max_length": args.max_length,
            "dtype": "float32",
            "device": args.device,
            "seed": args.seed,
            "layer_count": len(model.model.layers),
            "hook": HOOK_DESCRIPTION,
            "scan_duration_seconds": time.perf_counter() - scan_started,
        },
        "environment": _environment_metadata(args.device, args.seed),
        "samples": sample_metadata,
        "sample_layer_records": records,
        "global_extrema": {
            "minimum": min(record["min"] for record in records),
            "maximum": max(record["max"] for record in records),
        },
        "selection": {
            **selection,
            "selection_rule": (
                "largest max-min; ties use lowest filtered sample index, "
                "then lowest layer index"
            ),
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(scan, indent=2),
        encoding="utf-8",
    )
    return 0


def _selected_text(scan: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    dataset_path = scan["dataset"]["source_file"]
    observed_sha256 = sha256_file(dataset_path)
    expected_sha256 = scan["dataset"]["source_file_sha256"]
    if observed_sha256 != expected_sha256:
        raise ValueError(
            "Dataset SHA-256 changed between scan and extraction"
        )

    selected_sample = int(scan["selection"]["filtered_sample_index"])
    entries = load_text_entries(dataset_path, 0)
    if selected_sample >= len(entries):
        raise ValueError("Selected sample is missing from the dataset")
    entry = entries[selected_sample]
    if int(entry["source_line_index"]) != int(
        scan["selection"]["source_line_index"]
    ):
        raise ValueError("Selected source line changed between scan and extract")
    sample_metadata = scan["samples"][selected_sample]
    return entry["text"], sample_metadata


def run_extract(args: argparse.Namespace) -> int:
    scan_path = Path(args.scan)
    scan = json.loads(scan_path.read_text(encoding="utf-8-sig"))
    if scan.get("artifact_kind") != "llama_pre_silu_scan":
        raise ValueError("Input is not a LLaMA pre-SiLU scan artifact")

    device_name = args.device or scan["execution"]["device"]
    _set_deterministic_seed(int(scan["execution"]["seed"]))
    model, tokenizer = _load_model_and_tokenizer(
        scan["model"]["requested_id"],
        scan["model"]["tokenizer_requested_id"],
        device_name,
    )
    selected_layer = int(scan["selection"]["layer_index"])
    if selected_layer >= len(model.model.layers):
        raise ValueError("Selected layer is outside the loaded model")

    text, expected_sample_metadata = _selected_text(scan)
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=int(scan["execution"]["max_length"]),
    )
    token_ids = encoded["input_ids"][0].tolist()
    attention_mask = encoded.get(
        "attention_mask",
        torch.ones_like(encoded["input_ids"]),
    )[0].tolist()
    if token_ids != expected_sample_metadata["token_ids"]:
        raise ValueError("Token IDs changed between scan and extraction")
    if attention_mask != expected_sample_metadata["attention_mask"]:
        raise ValueError("Attention mask changed between scan and extraction")

    captured: dict[str, torch.Tensor] = {}

    def remember_selected_output(_module, _inputs, output):
        captured["values"] = output.detach().cpu().to(torch.float32)

    handle = (
        model.model.layers[selected_layer]
        .mlp.gate_proj.register_forward_hook(remember_selected_output)
    )
    try:
        device = torch.device(device_name)
        encoded = {
            name: value.to(device)
            for name, value in encoded.items()
        }
        with torch.inference_mode():
            model.model(**encoded)
    finally:
        handle.remove()

    values = captured["values"].numpy().astype(np.float32, copy=False)
    observed_min = float(values.min())
    observed_max = float(values.max())
    expected_min = float(scan["selection"]["min"])
    expected_max = float(scan["selection"]["max"])
    minimum_matches = abs(observed_min - expected_min) <= args.tolerance
    maximum_matches = abs(observed_max - expected_max) <= args.tolerance
    if not minimum_matches or not maximum_matches:
        raise ValueError(
            "Replayed extrema differ from the scan record beyond tolerance: "
            f"expected ({expected_min}, {expected_max}), "
            f"observed ({observed_min}, {observed_max}), "
            f"tolerance {args.tolerance}"
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, values.reshape(-1))

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "llama_pre_silu_tensor",
        "model_id": scan["model"]["requested_id"],
        "model_revision": scan["model"]["resolved_revision"],
        "dataset_id": scan["dataset"]["id"],
        "dataset_configuration": scan["dataset"]["configuration"],
        "dataset_split": scan["dataset"]["split"],
        "dataset_sha256": scan["dataset"]["source_file_sha256"],
        "selected_filtered_sample_index": int(
            scan["selection"]["filtered_sample_index"]
        ),
        "selected_source_line_index": int(
            scan["selection"]["source_line_index"]
        ),
        "selected_layer_index": selected_layer,
        "hook_location": scan["selection"]["hook_location"],
        "original_tensor_shape": list(values.shape),
        "flattened_count": int(values.size),
        "saved_dtype": "float32",
        "token_ids": token_ids,
        "attention_mask": attention_mask,
        "effective_token_count": int(sum(attention_mask)),
        "device": device_name,
        "extrema_validation": {
            "expected_min": expected_min,
            "expected_max": expected_max,
            "observed_min": observed_min,
            "observed_max": observed_max,
            "absolute_tolerance": args.tolerance,
            "passed": minimum_matches and maximum_matches,
        },
        "scan_sha256": sha256_file(scan_path),
        "input_sha256": sha256_file(output_path),
    }
    metadata_path = Path(args.metadata_output)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "scan":
        return run_scan(args)
    if args.command == "extract":
        return run_extract(args)
    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
