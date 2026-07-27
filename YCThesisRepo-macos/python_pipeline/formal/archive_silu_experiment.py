#!/usr/bin/env python3
"""Validate and summarize a completed canonical SiLU proof bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

try:
    from .zk_activation_config import load_zk_activation_config
except ImportError:
    from zk_activation_config import load_zk_activation_config


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_hash(path: Path, expected: str, label: str) -> str:
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(
            f"{label} SHA-256 mismatch: expected {expected}, observed {observed}"
        )
    return observed


def artifact_record(root: Path, path: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(root).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def build_run_summary(
    experiment_dir: str | Path,
    *,
    measured_stage_seconds: dict[str, float] | None = None,
) -> dict[str, Any]:
    root = Path(experiment_dir)
    proof_dir = root / "proof"
    paths = {
        "scan": root / "scan.json",
        "input": root / "input.npy",
        "input_metadata": root / "input.metadata.json",
        "config": root / "config.macos.json",
        "lut": root / "lut.json",
        "witness": root / "witness.json",
        "approximation_metadata": root / "approximation_metadata.json",
        "mock_prover_metadata": root / "mock_prover_metadata.json",
        "params": proof_dir / "params.bin",
        "verification_key": proof_dir / "vk.bin",
        "proof": proof_dir / "proof.bin",
        "public_instances": proof_dir / "public_instances.json",
        "proof_metadata": proof_dir / "proof_metadata.json",
        "verify_metadata": proof_dir / "verify_metadata.json",
    }
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise ValueError(f"Missing canonical artifacts: {', '.join(missing)}")

    scan = load_json(paths["scan"])
    input_metadata = load_json(paths["input_metadata"])
    config = load_zk_activation_config(paths["config"])
    approximation = load_json(paths["approximation_metadata"])
    mock = load_json(paths["mock_prover_metadata"])
    proof = load_json(paths["proof_metadata"])
    verify = load_json(paths["verify_metadata"])

    require(
        scan.get("artifact_kind") == "llama_pre_silu_scan",
        "scan artifact kind is not llama_pre_silu_scan",
    )
    scanned_samples = int(scan["dataset"]["scanned_sample_count"])
    usable_samples = int(scan["dataset"]["usable_sample_count"])
    layer_count = int(scan["execution"]["layer_count"])
    record_count = len(scan["sample_layer_records"])
    require(
        scanned_samples == usable_samples == 2891,
        "canonical scan must include all 2,891 usable samples",
    )
    require(layer_count == 32, "canonical scan must include all 32 layers")
    require(
        record_count == scanned_samples * layer_count,
        "scan record count does not equal sample_count × layer_count",
    )
    require(
        input_metadata["scan_sha256"] == sha256_file(paths["scan"]),
        "input metadata does not refer to the current scan",
    )
    verify_hash(
        paths["input"],
        input_metadata["input_sha256"],
        "input tensor",
    )
    require(
        input_metadata["extrema_validation"]["passed"] is True,
        "input replay extrema validation did not pass",
    )
    selected_count = int(input_metadata["flattened_count"])
    require(selected_count == 176128, "unexpected selected tensor size")

    require(
        config["target_activation"] == "silu",
        "canonical target activation must be SiLU",
    )
    require(config["budget"] == 32768, "canonical budget must be 32,768")
    require(config["layout"] == "packed4", "canonical layout must be packed4")
    require(
        int(config["sample_count"]) == selected_count,
        "config sample_count does not match extracted tensor",
    )
    require(
        config["derivation"]["observed_global_extrema"]
        == scan["global_extrema"],
        "config was not derived from the current scan extrema",
    )

    metric_names = (
        "max_abs_error",
        "mean_abs_error",
        "median_abs_error",
        "p95_abs_error",
        "p99_abs_error",
        "rmse",
    )
    require(
        all(name in approximation for name in metric_names),
        "approximation metadata is missing required error metrics",
    )
    require(
        approximation["target_activation"] == "silu",
        "approximation metadata does not target SiLU",
    )
    guard = approximation["engineering_error_guard"]
    require(guard["passed"] is True, "engineering error guard did not pass")
    require(
        guard["classification"] == "non-research engineering guard",
        "engineering guard is missing its non-research classification",
    )

    require(mock["verify_succeeded"] is True, "MockProver did not pass")
    require(
        proof["sanity_verification_succeeded"] is True,
        "prover sanity check failed",
    )
    require(
        verify["verification_succeeded"] is True,
        "independent production verifier did not pass",
    )
    circuit_stages = (
        (mock, "MockProver"),
        (proof, "prover"),
        (verify, "verifier"),
    )
    for metadata, label in circuit_stages:
        require(metadata["activation"] == "silu", f"{label} activation is not SiLU")
        require(metadata["layout"] == "packed4", f"{label} layout is not packed4")
    mock_k = int(mock["k"])
    require(
        int(proof["k"]) == mock_k and int(verify["k"]) == mock_k,
        "MockProver, prover, and verifier disagree on k",
    )
    required_rows = int(mock["required_rows"])
    actual_rows = int(mock["actual_rows"])
    require(
        actual_rows == 1 << mock_k,
        "MockProver actual_rows does not equal 2^k",
    )
    require(
        required_rows <= actual_rows,
        "MockProver required rows exceed the selected k",
    )
    require(
        mock_k == 0 or required_rows > 1 << (mock_k - 1),
        "MockProver k is larger than the minimum required size",
    )

    require(
        int(proof["original_witness_count"]) == selected_count,
        "proof witness count does not match input tensor",
    )
    require(
        int(proof["public_input_count"])
        == int(proof["public_output_count"])
        == selected_count,
        "proof public instance counts do not match input tensor",
    )
    require(
        int(verify["public_input_count"])
        == int(verify["public_output_count"])
        == selected_count,
        "verifier public instance counts do not match input tensor",
    )

    prover_hashes = {
        "config": (paths["config"], proof["config_sha256"]),
        "lut": (paths["lut"], proof["lut_sha256"]),
        "witness": (paths["witness"], proof["witness_sha256"]),
        "params": (paths["params"], proof["params_sha256"]),
        "verification_key": (
            paths["verification_key"],
            proof["vk_sha256"],
        ),
        "proof": (paths["proof"], proof["proof_sha256"]),
        "public_instances": (
            paths["public_instances"],
            proof["public_instances_sha256"],
        ),
    }
    for name, (path, expected) in prover_hashes.items():
        verify_hash(path, expected, f"prover {name}")

    verifier_hash_fields = {
        "config": "config_sha256",
        "params": "params_sha256",
        "verification_key": "vk_sha256",
        "proof": "proof_sha256",
        "public_instances": "public_instances_sha256",
    }
    for name, field in verifier_hash_fields.items():
        require(
            verify[field] == proof[field],
            f"verifier and prover disagree on {name} SHA-256",
        )

    artifacts = {
        name: artifact_record(root, path)
        for name, path in paths.items()
    }
    summary = {
        "schema_version": 1,
        "artifact_kind": "canonical_silu_engineering_run_summary",
        "status": "complete",
        "scope": {
            "repository_issues": [2, 3, 4, 5, 6, 7, 8],
            "claim": (
                "standalone activation-level engineering evaluation; "
                "not end-to-end LLaMA task accuracy"
            ),
        },
        "source": {
            "model_id": scan["model"]["requested_id"],
            "model_revision": scan["model"]["resolved_revision"],
            "model_config_sha256": scan["model"]["config_sha256"],
            "tokenizer_id": scan["model"]["tokenizer_requested_id"],
            "tokenizer_revision": scan["model"][
                "tokenizer_resolved_revision"
            ],
            "tokenizer_revision_source": scan["model"][
                "tokenizer_revision_source"
            ],
            "dataset_id": scan["dataset"]["id"],
            "dataset_configuration": scan["dataset"]["configuration"],
            "dataset_split": scan["dataset"]["split"],
            "dataset_sha256": scan["dataset"]["source_file_sha256"],
            "usable_samples": usable_samples,
            "scanned_samples": scanned_samples,
            "layers": layer_count,
            "sample_layer_records": record_count,
            "tokens_per_sample": scan["execution"]["max_length"],
            "dtype": scan["execution"]["dtype"],
            "hook": scan["execution"]["hook"],
        },
        "selection": {
            "global_extrema": scan["global_extrema"],
            "filtered_sample_index": input_metadata[
                "selected_filtered_sample_index"
            ],
            "source_line_index": input_metadata["selected_source_line_index"],
            "layer_index": input_metadata["selected_layer_index"],
            "original_tensor_shape": input_metadata["original_tensor_shape"],
            "flattened_count": selected_count,
            "input_sha256": input_metadata["input_sha256"],
            "replay_validation": input_metadata["extrema_validation"],
        },
        "fixed_point": {
            key: config[key]
            for key in (
                "input_range",
                "budget",
                "layout",
                "packed_slots",
                "scale_in",
                "scale_step",
                "scale_coeff",
                "bias",
                "step_size",
            )
        },
        "approximation_quality": {
            "target_activation": "silu",
            "metrics": {
                name: approximation[name] for name in metric_names
            },
            "engineering_error_guard": guard,
        },
        "circuit": {
            key: mock[key]
            for key in (
                "layout",
                "packed_slots",
                "k",
                "actual_rows",
                "required_rows",
                "lut_rows",
                "range_table_rows",
                "witness_count",
                "packed_witness_rows",
            )
        },
        "proof": {
            "sanity_verification_succeeded": True,
            "params_source": proof["params_source"],
            "timings_ms": {
                key: proof[key]
                for key in (
                    "params_time_ms",
                    "keygen_time_ms",
                    "proof_time_ms",
                    "sanity_verify_time_ms",
                    "total_time_ms",
                )
            },
            "sizes_bytes": {
                key: proof[key]
                for key in (
                    "proof_size_bytes",
                    "params_size_bytes",
                    "vk_size_bytes",
                    "public_instances_size_bytes",
                )
            },
        },
        "independent_verification": {
            "succeeded": True,
            "verify_time_ms": verify["verify_time_ms"],
            "artifact_hashes": {
                name: verify[field]
                for name, field in verifier_hash_fields.items()
            },
        },
        "measured_stage_seconds": measured_stage_seconds or {},
        "artifacts": artifacts,
        "storage_policy": {
            "git_ignored_regenerable_large_artifacts": [
                "lut.json",
                "witness.json",
                "proof/",
            ],
            "tracked_reproduction_and_result_artifacts": [
                "README.md",
                "scan.json",
                "input.npy",
                "input.metadata.json",
                "config.macos.json",
                "approximation_metadata.json",
                "mock_prover_metadata.json",
                "run_summary.json",
            ],
        },
    }
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate and archive a canonical SiLU proof bundle."
    )
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--output")
    parser.add_argument("--extract-seconds", type=float)
    parser.add_argument("--lut-seconds", type=float)
    parser.add_argument("--witness-seconds", type=float)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    measured = {
        key: value
        for key, value in {
            "extract": args.extract_seconds,
            "lut_generation": args.lut_seconds,
            "witness_generation": args.witness_seconds,
        }.items()
        if value is not None
    }
    summary = build_run_summary(
        args.experiment_dir,
        measured_stage_seconds=measured,
    )
    output = (
        Path(args.output)
        if args.output
        else Path(args.experiment_dir) / "run_summary.json"
    )
    output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Canonical SiLU bundle validation passed: {output}")
    print("Production proof: succeeded")
    print("Independent verification: succeeded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
