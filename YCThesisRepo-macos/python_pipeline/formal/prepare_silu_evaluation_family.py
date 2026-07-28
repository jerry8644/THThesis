#!/usr/bin/env python3
"""Generate a shared-domain three-budget SiLU experiment family."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np

try:
    from .activation_spec import resolve_activation
    from .derive_silu_experiment import build_silu_config
    from .gen_activation_params import generate_lut, validate_lut
    from .hermite_batch_evaluator import (
        CircuitFaithfulHermiteEvaluator,
    )
    from .model_evaluation_results import (
        sha256_file,
        write_json,
    )
except ImportError:
    from activation_spec import resolve_activation
    from derive_silu_experiment import build_silu_config
    from gen_activation_params import generate_lut, validate_lut
    from hermite_batch_evaluator import CircuitFaithfulHermiteEvaluator
    from model_evaluation_results import sha256_file, write_json


BUDGETS = (512, 8192, 32768)


def _project_path(path: Path, project_root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _exact_silu(values: np.ndarray) -> np.ndarray:
    values64 = np.asarray(values, dtype=np.float64)
    positive = values64 >= 0
    sigmoid = np.empty_like(values64)
    sigmoid[positive] = 1.0 / (1.0 + np.exp(-values64[positive]))
    exp_values = np.exp(values64[~positive])
    sigmoid[~positive] = exp_values / (1.0 + exp_values)
    return values64 * sigmoid


def _write_witness(
    path: Path,
    values: np.ndarray,
    config: dict[str, Any],
    lut: list[dict[str, Any]],
    evaluator: CircuitFaithfulHermiteEvaluator,
) -> dict[str, Any]:
    flat = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    fixed = evaluator.evaluate_fixed(flat)
    scale_in = int(config["scale_in"])
    scale_step = int(config["scale_step"])
    bias = int(config["bias"])
    quantized = np.rint(
        flat.astype(np.float64) * scale_in
    ).astype(np.int64)
    shifted = quantized + bias
    indices = shifted // scale_step
    offsets = shifted % scale_step
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("[")
        for position in range(flat.size):
            if position:
                handle.write(",")
            row = lut[int(indices[position])]
            witness = {
                "input_original": float(flat[position]),
                "input_int": int(quantized[position]),
                "index": int(indices[position]),
                "offset": int(offsets[position]),
                "v_l": int(row["fixed_val_l"]),
                "m_l": int(row["fixed_slope_l"]),
                "v_r": int(row["fixed_val_r"]),
                "m_r": int(row["fixed_slope_r"]),
                "hermite_output_int": int(
                    fixed.output_int[position]
                ),
                "hermite_remainder_int": int(
                    fixed.remainder_int[position]
                ),
                "simulated_output": float(fixed.output[position]),
            }
            handle.write(
                json.dumps(
                    witness,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            )
        handle.write("]\n")
    exact = _exact_silu(flat)
    error = np.abs(
        fixed.output.astype(np.float64) - exact
    )
    maximum = float(np.max(error))
    return {
        "schema_version": "silu-approximation-metadata-v2",
        "target_activation": "silu",
        "sample_count": int(flat.size),
        "input_range": config["input_range"],
        "budget": int(config["budget"]),
        "scale_in": scale_in,
        "scale_step": scale_step,
        "scale_coeff": int(config["scale_coeff"]),
        "bias": bias,
        "step_size": float(config["step_size"]),
        "max_abs_error": maximum,
        "mean_abs_error": float(np.mean(error)),
        "median_abs_error": float(np.median(error)),
        "p95_abs_error": float(np.percentile(error, 95)),
        "p99_abs_error": float(np.percentile(error, 99)),
        "p999_abs_error": float(np.percentile(error, 99.9)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "engineering_error_guard": {
            "threshold": 0.01,
            "passed": maximum < 0.01,
            "classification": "non-research engineering guard",
        },
    }


def prepare_family(
    domain_scan_path: Path,
    proof_input_path: Path,
    proof_input_metadata_path: Path,
    output_root: Path,
    *,
    project_root: Path,
) -> dict[str, Any]:
    domain_scan = json.loads(
        domain_scan_path.read_text(encoding="utf-8")
    )
    if (
        domain_scan.get("artifact_kind")
        != "llama_silu_formal_evaluation_domain_scan"
    ):
        raise ValueError("domain scan has the wrong artifact_kind")
    execution = domain_scan.get("execution", {})
    if (
        int(execution.get("scan_input_count", -1)) != 4185
        or int(execution.get("layer_count", -1)) != 32
        or int(execution.get("sample_layer_record_count", -1)) != 133920
    ):
        raise ValueError("domain scan does not cover the full evaluation suite")
    manifests = domain_scan.get("manifests", [])
    if {
        item.get("corpus_id") for item in manifests
    } != {"wikitext2", "lambada1000"}:
        raise ValueError("domain scan has the wrong evaluation manifests")
    coverage = domain_scan.get("coverage", {})
    if (
        not coverage.get("final_domain_covered")
        or int(
            coverage.get("final_domain_out_of_domain_value_count", -1)
        )
        != 0
        or float(coverage.get("final_domain_coverage_ratio", 0.0)) != 1.0
    ):
        raise ValueError("domain scan does not prove complete value coverage")
    final_domain = domain_scan["coverage"]["final_shared_domain"]
    minimum = float(domain_scan["global_extrema"]["minimum"])
    maximum = float(domain_scan["global_extrema"]["maximum"])
    if minimum < final_domain[0] or maximum >= final_domain[1]:
        raise ValueError("derived domain does not cover scan extrema")
    proof_values = np.load(proof_input_path).astype(
        np.float32,
        copy=False,
    )
    if proof_values.size == 0:
        raise ValueError("proof input tensor is empty")
    proof_metadata = json.loads(
        proof_input_metadata_path.read_text(encoding="utf-8")
    )
    if proof_metadata.get("input_sha256") != sha256_file(
        proof_input_path
    ):
        raise ValueError("proof input metadata SHA-256 mismatch")

    output_root.mkdir(parents=True, exist_ok=True)
    experiments: list[dict[str, Any]] = []
    for budget in BUDGETS:
        started = time.perf_counter()
        experiment = output_root / f"budget{budget}_packed4"
        experiment.mkdir(parents=True, exist_ok=True)
        input_path = experiment / "input.npy"
        input_metadata_path = experiment / "input.metadata.json"
        shutil.copy2(proof_input_path, input_path)
        shutil.copy2(proof_input_metadata_path, input_metadata_path)
        relative_experiment = Path(
            _project_path(experiment, project_root)
        )
        relative_input = _project_path(input_path, project_root)
        config = build_silu_config(
            domain_scan,
            experiment_id=(
                f"llama2_7b_silu_evaluation_budget{budget}_packed4"
            ),
            input_path=relative_input,
            experiment_dir=relative_experiment,
            source_scan_path=_project_path(
                domain_scan_path,
                project_root,
            ),
            budget=budget,
            sample_count=int(proof_values.size),
        )
        config_path = experiment / "config.macos.json"
        write_json(config_path, config)
        activation = resolve_activation("silu", config)
        lut = generate_lut(config, activation)
        validate_lut(lut, config, activation)
        lut_path = experiment / "lut.json"
        write_json(lut_path, lut)
        evaluator = CircuitFaithfulHermiteEvaluator(config, lut)
        approximation = _write_witness(
            experiment / "witness.json",
            proof_values,
            config,
            lut,
            evaluator,
        )
        approximation.update(
            {
                "config_path": _project_path(
                    config_path,
                    project_root,
                ),
                "lut_path": _project_path(lut_path, project_root),
                "input_path": relative_input,
                "witness_path": _project_path(
                    experiment / "witness.json",
                    project_root,
                ),
                "source_domain_scan_sha256": sha256_file(
                    domain_scan_path
                ),
                "proof_input_sha256": sha256_file(input_path),
            }
        )
        write_json(
            experiment / "approximation_metadata.json",
            approximation,
        )
        experiments.append(
            {
                "budget": budget,
                "experiment_dir": _project_path(
                    experiment,
                    project_root,
                ),
                "config_path": _project_path(
                    config_path,
                    project_root,
                ),
                "config_sha256": sha256_file(config_path),
                "lut_sha256": sha256_file(lut_path),
                "witness_sha256": sha256_file(
                    experiment / "witness.json"
                ),
                "input_sha256": sha256_file(input_path),
                "approximation": approximation,
                "generation_seconds": time.perf_counter() - started,
            }
        )
    family = {
        "schema_version": "silu-evaluation-family-v1",
        "artifact_kind": "silu_shared_domain_three_budget_family",
        "budgets": list(BUDGETS),
        "shared_domain": final_domain,
        "evaluation_global_extrema": {
            "minimum": minimum,
            "maximum": maximum,
        },
        "evaluation_domain_coverage": True,
        "evaluation_scan_identity": domain_scan["scan_identity"],
        "evaluation_manifests": manifests,
        "evaluation_coverage": coverage,
        "domain_scan_path": _project_path(
            domain_scan_path,
            project_root,
        ),
        "domain_scan_sha256": sha256_file(domain_scan_path),
        "proof_input_source": _project_path(
            proof_input_path,
            project_root,
        ),
        "proof_input_sha256": sha256_file(proof_input_path),
        "proof_input_count": int(proof_values.size),
        "proof_scope": "standalone SiLU only",
        "experiments": experiments,
    }
    write_json(output_root / "evaluation_family.json", family)
    return family


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate 512/8192/32768 SiLU configs, LUTs, and witnesses "
            "from one full-evaluation domain scan."
        )
    )
    parser.add_argument("--domain-scan", required=True)
    parser.add_argument("--proof-input", required=True)
    parser.add_argument("--proof-input-metadata", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument(
        "--project-root",
        default=Path(__file__).resolve().parents[2],
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    family = prepare_family(
        Path(args.domain_scan),
        Path(args.proof_input),
        Path(args.proof_input_metadata),
        Path(args.output_root),
        project_root=Path(args.project_root),
    )
    print(
        json.dumps(
            {
                "output": (
                    Path(args.output_root) / "evaluation_family.json"
                ).as_posix(),
                "shared_domain": family["shared_domain"],
                "budgets": family["budgets"],
                "proof_input_count": family["proof_input_count"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
