#!/usr/bin/env python3
"""Resumably scan every formal evaluation gate-projection value."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import torch

try:
    from .derive_silu_experiment import (
        smallest_symmetric_power_of_two,
    )
    from .evaluate_llama_swiglu import (
        CANONICAL_MODEL_ID,
        _encode,
        _load_model_and_tokenizer,
        _model_metadata,
        _set_seed,
    )
    from .evaluation_manifests import load_manifest
    from .model_evaluation_results import (
        sha256_json,
        write_json,
    )
except ImportError:
    from derive_silu_experiment import smallest_symmetric_power_of_two
    from evaluate_llama_swiglu import (
        CANONICAL_MODEL_ID,
        _encode,
        _load_model_and_tokenizer,
        _model_metadata,
        _set_seed,
    )
    from evaluation_manifests import load_manifest
    from model_evaluation_results import sha256_json, write_json


SCHEMA_VERSION = "silu-evaluation-domain-scan-v1"
RECORD_SCHEMA_VERSION = "silu-domain-scan-record-v1"


def _scan_inputs(
    manifests: list[tuple[Path, dict[str, Any]]],
) -> list[dict[str, Any]]:
    inputs: list[dict[str, Any]] = []
    for manifest_path, manifest in manifests:
        for sample in manifest["samples"]:
            inputs.append(
                {
                    "manifest_path": manifest_path.as_posix(),
                    "manifest_sha256": manifest["manifest_sha256"],
                    "corpus_id": manifest["corpus_id"],
                    "manifest_index": sample["manifest_index"],
                    "sample_id": sample["sample_id"],
                    "text": sample["text"],
                    "text_sha256": sample["text_sha256"],
                    "protocol": "primary_right_truncated",
                    "truncation_side": "right",
                    "max_length": int(manifest["max_length"]),
                }
            )
            if manifest["corpus_id"] == "lambada1000":
                inputs.append(
                    {
                        "manifest_path": manifest_path.as_posix(),
                        "manifest_sha256": manifest["manifest_sha256"],
                        "corpus_id": manifest["corpus_id"],
                        "manifest_index": sample["manifest_index"],
                        "sample_id": sample["sample_id"],
                        "text": sample["text"],
                        "text_sha256": sample["text_sha256"],
                        "protocol": "lambada_task_left_truncated",
                        "truncation_side": "left",
                        "max_length": int(manifest["max_length"]),
                    }
                )
    return inputs


def _finish_record(record: dict[str, Any]) -> dict[str, Any]:
    unsigned = dict(record)
    unsigned.pop("record_sha256", None)
    record["record_sha256"] = sha256_json(unsigned)
    return record


def _load_checkpoint(
    path: Path,
    *,
    scan_identity: str,
    inputs: list[dict[str, Any]],
    existing_domain: list[float],
) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        record = json.loads(line)
        unsigned = dict(record)
        observed_hash = unsigned.pop("record_sha256", None)
        if observed_hash != sha256_json(unsigned):
            raise ValueError(
                f"domain scan checkpoint hash mismatch at line {line_number}"
            )
        if record.get("scan_identity") != scan_identity:
            raise ValueError("domain scan checkpoint identity mismatch")
        index = len(records)
        if index >= len(inputs):
            raise ValueError("domain scan checkpoint has extra records")
        expected = inputs[index]
        for key in ("sample_id", "text_sha256", "protocol"):
            if record.get(key) != expected[key]:
                raise ValueError(
                    f"domain scan checkpoint {key} mismatch"
                )
        low, high = map(float, existing_domain)
        for layer in record["layers"]:
            if "out_of_domain_value_count" in layer:
                continue
            # Older all-covered checkpoints can be upgraded exactly because
            # their extrema prove every scalar lies inside the domain.
            if (
                float(layer["minimum"]) < low
                or float(layer["maximum"]) >= high
            ):
                raise ValueError(
                    "legacy domain checkpoint with violations must be rerun"
                )
            layer["below_domain_value_count"] = 0
            layer["at_or_above_domain_value_count"] = 0
            layer["out_of_domain_value_count"] = 0
            layer["in_domain_value_count"] = int(layer["value_count"])
        records.append(record)
    return records


def _aggregate_scan(
    records: list[dict[str, Any]],
    *,
    metadata: dict[str, Any],
    existing_domain: list[float],
) -> dict[str, Any]:
    layer_records = [
        layer
        for record in records
        for layer in record["layers"]
    ]
    if not layer_records:
        raise ValueError("domain scan contains no layer values")
    minimum = min(float(layer["minimum"]) for layer in layer_records)
    maximum = max(float(layer["maximum"]) for layer in layer_records)
    if not minimum <= maximum:
        raise ValueError("invalid scan extrema")
    radius = smallest_symmetric_power_of_two(minimum, maximum)
    low, high = map(float, existing_domain)
    total_values = sum(int(layer["value_count"]) for layer in layer_records)
    in_domain_values = sum(
        int(layer["in_domain_value_count"]) for layer in layer_records
    )
    out_of_domain_values = sum(
        int(layer["out_of_domain_value_count"]) for layer in layer_records
    )
    if in_domain_values + out_of_domain_values != total_values:
        raise ValueError("domain coverage counts do not add up")
    covered = out_of_domain_values == 0
    affected_inputs = {
        int(layer["scan_input_index"])
        for layer in layer_records
        if int(layer["out_of_domain_value_count"]) > 0
    }
    affected_layer_records = sum(
        int(layer["out_of_domain_value_count"]) > 0
        for layer in layer_records
    )
    affected_layers = sorted(
        {
            (
                str(layer["corpus_id"]),
                str(layer["protocol"]),
                int(layer["layer_index"]),
            )
            for layer in layer_records
            if int(layer["out_of_domain_value_count"]) > 0
        }
    )
    widest = max(
        layer_records,
        key=lambda layer: (
            float(layer["maximum"]) - float(layer["minimum"]),
            -int(layer["scan_input_index"]),
            -int(layer["layer_index"]),
        ),
    )
    grouped: dict[str, dict[str, Any]] = {}
    for layer in layer_records:
        key = (
            f"{layer['corpus_id']}::{layer['protocol']}::"
            f"{layer['layer_index']}"
        )
        aggregate = grouped.setdefault(
            key,
            {
                "corpus_id": layer["corpus_id"],
                "protocol": layer["protocol"],
                "layer_index": layer["layer_index"],
                "minimum": layer["minimum"],
                "maximum": layer["maximum"],
                "value_count": 0,
                "in_domain_value_count": 0,
                "out_of_domain_value_count": 0,
            },
        )
        aggregate["minimum"] = min(
            float(aggregate["minimum"]),
            float(layer["minimum"]),
        )
        aggregate["maximum"] = max(
            float(aggregate["maximum"]),
            float(layer["maximum"]),
        )
        aggregate["value_count"] += int(layer["value_count"])
        aggregate["in_domain_value_count"] += int(
            layer["in_domain_value_count"]
        )
        aggregate["out_of_domain_value_count"] += int(
            layer["out_of_domain_value_count"]
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "llama_silu_formal_evaluation_domain_scan",
        "scan_identity": metadata["scan_identity"],
        "model": metadata["model"],
        "manifests": metadata["manifests"],
        "execution": {
            "dtype": "float32",
            "hook": "model.layers[*].mlp.gate_proj output (pre-SiLU)",
            "layer_count": metadata["model"]["layer_count"],
            "scan_input_count": len(records),
            "sample_layer_record_count": len(layer_records),
            "protocols": [
                "primary_right_truncated",
                "lambada_task_left_truncated",
            ],
        },
        "global_extrema": {
            "minimum": minimum,
            "maximum": maximum,
        },
        "coverage": {
            "existing_domain": [low, high],
            "covered": covered,
            "total_value_count": total_values,
            "in_domain_value_count": in_domain_values,
            "out_of_domain_value_count": out_of_domain_values,
            "violation_count": out_of_domain_values,
            "coverage_ratio": in_domain_values / total_values,
            "affected_scan_input_count": len(affected_inputs),
            "affected_scan_input_indices": sorted(affected_inputs),
            "affected_layer_record_count": affected_layer_records,
            "affected_layers": [
                {
                    "corpus_id": corpus,
                    "protocol": protocol,
                    "layer_index": layer,
                }
                for corpus, protocol, layer in affected_layers
            ],
            "final_shared_domain": [-radius, radius],
            "final_domain_covered": True,
            "final_domain_coverage_ratio": 1.0,
            "final_domain_out_of_domain_value_count": 0,
            "derivation": (
                "smallest symmetric power-of-two interval containing "
                "every scanned evaluation value"
            ),
        },
        "selection": {
            key: widest[key]
            for key in (
                "scan_input_index",
                "corpus_id",
                "protocol",
                "manifest_index",
                "sample_id",
                "layer_index",
                "minimum",
                "maximum",
                "value_count",
                "tensor_shape",
            )
        },
        "grouped_layer_extrema": list(grouped.values()),
        "records_sha256": sha256_json(records),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Scan every primary and LAMBADA-task input before creating "
            "Hermite evaluation configs."
        )
    )
    parser.add_argument(
        "--manifest",
        action="append",
        required=True,
        help="Repeat for WikiText-2 and LAMBADA manifests.",
    )
    parser.add_argument("--model", default=CANONICAL_MODEL_ID)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--existing-domain",
        nargs=2,
        type=float,
        default=[-128.0, 128.0],
    )
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    _set_seed(args.seed)
    manifests = [
        (Path(path), load_manifest(path)) for path in args.manifest
    ]
    inputs = _scan_inputs(manifests)
    tokenizer_reference = args.tokenizer or args.model
    model, tokenizer = _load_model_and_tokenizer(
        args.model,
        tokenizer_reference,
        args.device,
    )
    model_metadata = _model_metadata(
        args.model,
        tokenizer_reference,
        model,
        tokenizer,
    )
    identity = {
        "model": model_metadata,
        "manifests": [
            {
                "path": path.as_posix(),
                "corpus_id": manifest["corpus_id"],
                "manifest_sha256": manifest["manifest_sha256"],
            }
            for path, manifest in manifests
        ],
        "input_count": len(inputs),
        "dtype": "float32",
        "hook": "all layer gate_proj outputs",
    }
    metadata = {
        "schema_version": "silu-domain-scan-metadata-v1",
        "scan_identity": sha256_json(identity),
        "model": model_metadata,
        "manifests": identity["manifests"],
    }
    output_path = Path(args.output)
    checkpoint_path = output_path.with_suffix(
        output_path.suffix + ".records.jsonl"
    )
    metadata_path = output_path.with_suffix(
        output_path.suffix + ".metadata.json"
    )
    if metadata_path.is_file():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing.get("scan_identity") != metadata["scan_identity"]:
            raise ValueError("existing domain scan metadata mismatch")
    else:
        write_json(metadata_path, metadata)
    records = _load_checkpoint(
        checkpoint_path,
        scan_identity=metadata["scan_identity"],
        inputs=inputs,
        existing_domain=args.existing_domain,
    )
    print(
        f"[Resume] {len(records)}/{len(inputs)} scan inputs complete"
    )
    current: dict[int, dict[str, Any]] = {}
    handles = []
    for layer_index, layer in enumerate(model.model.layers):

        def hook(index: int):
            def remember(_module, _inputs, output):
                values = output.detach().to(dtype=torch.float32)
                below_count = int(
                    torch.count_nonzero(values < low).item()
                )
                above_count = int(
                    torch.count_nonzero(values >= high).item()
                )
                value_count = int(values.numel())
                current[index] = {
                    "minimum": float(values.min().item()),
                    "maximum": float(values.max().item()),
                    "value_count": value_count,
                    "tensor_shape": list(values.shape),
                    "below_domain_value_count": below_count,
                    "at_or_above_domain_value_count": above_count,
                    "out_of_domain_value_count": (
                        below_count + above_count
                    ),
                    "in_domain_value_count": (
                        value_count - below_count - above_count
                    ),
                }

            return remember

        handles.append(
            layer.mlp.gate_proj.register_forward_hook(hook(layer_index))
        )
    device = torch.device(args.device)
    low, high = map(float, args.existing_domain)
    try:
        with checkpoint_path.open("a", encoding="utf-8") as handle:
            for scan_index in range(len(records), len(inputs)):
                item = inputs[scan_index]
                current.clear()
                encoded = _encode(
                    tokenizer,
                    item["text"],
                    max_length=item["max_length"],
                    truncation_side=item["truncation_side"],
                    device=device,
                )
                with torch.inference_mode():
                    model(**encoded, use_cache=False)
                if len(current) != len(model.model.layers):
                    raise RuntimeError(
                        "domain scan did not visit every model layer"
                    )
                layers = []
                for layer_index in range(len(model.model.layers)):
                    observation = current[layer_index]
                    layers.append(
                        {
                            **observation,
                            "scan_input_index": scan_index,
                            "corpus_id": item["corpus_id"],
                            "protocol": item["protocol"],
                            "manifest_index": item["manifest_index"],
                            "sample_id": item["sample_id"],
                            "layer_index": layer_index,
                            "below_existing_domain": (
                                int(observation["minimum"] < low)
                            ),
                            "at_or_above_existing_domain": (
                                int(observation["maximum"] >= high)
                            ),
                        }
                    )
                record = _finish_record(
                    {
                        "schema_version": RECORD_SCHEMA_VERSION,
                        "scan_identity": metadata["scan_identity"],
                        "scan_input_index": scan_index,
                        "corpus_id": item["corpus_id"],
                        "protocol": item["protocol"],
                        "manifest_index": item["manifest_index"],
                        "sample_id": item["sample_id"],
                        "text_sha256": item["text_sha256"],
                        "input_ids_sha256": sha256_json(
                            encoded["input_ids"][0]
                            .detach()
                            .to("cpu")
                            .tolist()
                        ),
                        "token_count": int(
                            encoded["input_ids"].shape[1]
                        ),
                        "layers": layers,
                    }
                )
                handle.write(
                    json.dumps(
                        record,
                        separators=(",", ":"),
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
                handle.flush()
                os.fsync(handle.fileno())
                records.append(record)
                if (
                    args.progress_every > 0
                    and (
                        (scan_index + 1) % args.progress_every == 0
                        or scan_index + 1 == len(inputs)
                    )
                ):
                    print(
                        f"[Progress] {scan_index + 1}/{len(inputs)}"
                    )
    finally:
        for handle in handles:
            handle.remove()
    result = _aggregate_scan(
        records,
        metadata=metadata,
        existing_domain=args.existing_domain,
    )
    result["execution"]["wall_time_seconds"] = (
        time.perf_counter() - started
    )
    write_json(output_path, result)
    print(
        json.dumps(
            {
                "output": output_path.as_posix(),
                "global_extrema": result["global_extrema"],
                "coverage": result["coverage"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
