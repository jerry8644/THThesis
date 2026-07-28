"""Matched proof-cost aggregation over the existing production proof seam."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Callable

import numpy as np

try:
    from .matched_study_protocol import canonical_json_bytes
except ImportError:
    from matched_study_protocol import canonical_json_bytes


ACTIVATIONS = ("gelu_erf", "silu")


def interleaved_schedule(
    budgets: list[int],
    warm_repetitions: int,
) -> list[dict[str, Any]]:
    rows = []
    for budget in budgets:
        for repetition in range(warm_repetitions + 1):
            order = ACTIVATIONS if repetition % 2 == 0 else ACTIVATIONS[::-1]
            for activation in order:
                rows.append(
                    {
                        "budget": budget,
                        "activation": activation,
                        "repetition": repetition,
                        "temperature": "cold" if repetition == 0 else "warm",
                    }
                )
    return rows


def run_matched_proof_cost(
    protocol: dict[str, Any],
    identity: str,
    output_dir: Path,
    *,
    executor: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> None:
    schedule = interleaved_schedule(
        protocol["budgets"],
        int(protocol["proof_cost"]["warm_repetitions"]),
    )
    mode = protocol["proof_cost"].get("mode", "fixture")
    if mode not in {"fixture", "production"}:
        raise ValueError("proof_cost mode must be fixture or production")
    if mode == "production" and executor is None:
        executor = _production_executor(protocol, identity, output_dir)
    records = []
    setup_costs = {}
    for row in schedule:
        if executor is not None:
            measured = executor(row)
        else:
            # Fixture mode exercises ordering and aggregation. Production
            # protocols provide an executor backed by run_silu_proof_matrix.
            activation_factor = 1.02 if row["activation"] == "gelu_erf" else 1.0
            measured = {
                "lut_seconds": row["budget"] / 1_000_000,
                "witness_seconds": 0.01 * activation_factor,
                "keygen_seconds": 0.02,
                "prove_seconds": (
                    0.05 * activation_factor
                    + row["budget"] / 10_000_000
                ),
                "verify_seconds": 0.005,
                "peak_rss_bytes": 64_000_000 + row["budget"] * 32,
                "proof_bytes": 4096 + row["budget"] // 8,
                "independent_verifier": "passed",
                "measurement_source": "fixture",
            }
        measured = dict(measured)
        setup_key = f"{row['activation']}|{row['budget']}"
        if int(row["repetition"]) == 0:
            setup_costs[setup_key] = {
                "lut_seconds": measured["lut_seconds"],
                "witness_seconds": measured["witness_seconds"],
                "lut_timing_source": (
                    "controlled activation LUT generation"
                ),
                "witness_timing_source": (
                    "one setup generation before proof repetitions"
                ),
            }
            measured["lut_generation_performed_for_record"] = True
            measured["witness_generation_performed_for_record"] = True
        else:
            measured["lut_seconds"] = 0.0
            measured["witness_seconds"] = 0.0
            measured["lut_generation_performed_for_record"] = False
            measured["witness_generation_performed_for_record"] = False
            measured["setup_reused_from"] = setup_key + "|cold"
        records.append({**row, **measured})
    aggregates = {}
    for budget in protocol["budgets"]:
        for activation in ACTIVATIONS:
            key = f"{activation}|{budget}"
            warm = [
                row
                for row in records
                if row["budget"] == budget
                and row["activation"] == activation
                and row["temperature"] == "warm"
            ]
            values = np.asarray(
                [row["prove_seconds"] for row in warm], dtype=np.float64
            )
            prove_q1, prove_q3 = np.percentile(values, [25, 75])
            keygen_values = np.asarray(
                [row["keygen_seconds"] for row in warm],
                dtype=np.float64,
            )
            verify_values = np.asarray(
                [row["verify_seconds"] for row in warm],
                dtype=np.float64,
            )
            total_values = keygen_values + values + verify_values
            aggregates[key] = {
                "warm_count": len(warm),
                "warm_prove_values_seconds": [
                    float(value) for value in values
                ],
                "warm_prove_median_seconds": float(np.median(values)),
                "warm_prove_q1_seconds": float(prove_q1),
                "warm_prove_q3_seconds": float(prove_q3),
                "warm_prove_iqr_seconds": float(prove_q3 - prove_q1),
                "warm_prove_min_seconds": float(np.min(values)),
                "warm_prove_max_seconds": float(np.max(values)),
                "warm_keygen_median_seconds": float(
                    np.median(keygen_values)
                ),
                "warm_keygen_iqr_seconds": float(
                    np.percentile(keygen_values, 75)
                    - np.percentile(keygen_values, 25)
                ),
                "warm_verify_median_seconds": float(
                    np.median(verify_values)
                ),
                "warm_verify_iqr_seconds": float(
                    np.percentile(verify_values, 75)
                    - np.percentile(verify_values, 25)
                ),
                "warm_total_prover_median_seconds": float(
                    np.median(total_values)
                ),
                "warm_total_prover_iqr_seconds": float(
                    np.percentile(total_values, 75)
                    - np.percentile(total_values, 25)
                ),
                "warm_peak_rss_median_bytes": float(
                    np.median([row["peak_rss_bytes"] for row in warm])
                ),
                "params_bytes_median": float(
                    np.median(
                        [row.get("params_bytes", 0) for row in warm]
                    )
                ),
                "vk_bytes_median": float(
                    np.median([row.get("vk_bytes", 0) for row in warm])
                ),
                "proof_bytes_median": float(
                    np.median([row["proof_bytes"] for row in warm])
                ),
                "public_instances_bytes_median": float(
                    np.median(
                        [
                            row.get("public_instances_bytes", 0)
                            for row in warm
                        ]
                    )
                ),
            }
    result = {
        "schema_version": "matched-proof-cost-v1",
        "protocol_sha256": identity,
        "layout": protocol["proof_cost"]["layout"],
        "schedule": schedule,
        "records": records,
        "setup_costs": setup_costs,
        "aggregates": aggregates,
        "production_boundary": "run_silu_proof_matrix.py",
        "measurement_mode": mode,
    }
    root = output_dir / "proof_cost"
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_bytes(canonical_json_bytes(result))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _proof_implementation_identity(project_root: Path) -> dict[str, Any]:
    paths = [
        project_root / "rust_halo2/Cargo.toml",
        project_root / "rust_halo2/Cargo.lock",
        project_root
        / "rust_halo2/scripts/update_constants_from_config.py",
        project_root / "python_pipeline/formal/activation_spec.py",
        project_root / "python_pipeline/formal/gen_activation_params.py",
        project_root / "python_pipeline/formal/gen_witness_remainder.py",
        project_root / "python_pipeline/formal/model_evaluation_results.py",
        project_root / "python_pipeline/formal/zk_gelu_config.py",
        project_root / "python_pipeline/formal/run_silu_proof_matrix.py",
        Path(__file__).resolve(),
    ]
    paths.extend(sorted((project_root / "rust_halo2/src").rglob("*.rs")))
    hashes = {
        path.relative_to(project_root).as_posix(): _sha256(path)
        for path in paths
    }
    return {
        "schema_version": "proof-implementation-identity-v1",
        "files": hashes,
        "sha256": hashlib.sha256(
            canonical_json_bytes(hashes)
        ).hexdigest(),
    }


def _command_version(*command: str) -> str:
    completed = subprocess.run(
        list(command),
        capture_output=True,
        text=True,
        check=True,
    )
    return (completed.stdout or completed.stderr).strip()


def _compiled_prover_identity(project_root: Path) -> dict[str, Any] | None:
    files = {}
    for name in (
        "mock_prover_packed4",
        "production_prover_packed4",
        "production_verify_packed4",
    ):
        path = project_root / "rust_halo2/target/release" / name
        if not path.is_file():
            return None
        files[name] = _sha256(path)
    return {
        "schema_version": "compiled-proof-boundary-v1",
        "files": files,
        "sha256": hashlib.sha256(
            canonical_json_bytes(files)
        ).hexdigest(),
    }


def _production_executor(
    protocol: dict[str, Any],
    identity: str,
    output_dir: Path,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    try:
        from .gen_witness_remainder import main as generate_witness
        from .run_silu_proof_matrix import run_proof_experiment
    except ImportError:
        from gen_witness_remainder import main as generate_witness
        from run_silu_proof_matrix import run_proof_experiment

    project_root = Path(__file__).resolve().parents[2]
    root = output_dir / "proof_cost" / "production"
    root.mkdir(parents=True, exist_ok=True)
    input_count = int(protocol["proof_cost"].get("input_count", 4096))
    if input_count <= 0:
        raise ValueError("proof_cost input_count must be positive")
    shared_input = root / "shared_input.npy"
    if shared_input.is_file():
        existing = np.load(shared_input, allow_pickle=False)
        if existing.shape != (input_count,):
            raise ValueError(
                "existing matched proof input count does not match protocol"
            )
    else:
        generator = np.random.default_rng(
            int(protocol["proof_cost"].get("input_seed", 20260728))
        )
        values = generator.normal(0.0, 3.0, size=input_count).astype(np.float32)
        np.save(shared_input, values, allow_pickle=False)
    input_sha256 = _sha256(shared_input)
    prepared: dict[tuple[str, int], dict[str, Any]] = {}
    for activation in ACTIVATIONS:
        for budget in protocol["budgets"]:
            source = (
                output_dir
                / "controlled_activation"
                / activation
                / f"budget{budget}"
            )
            arm = root / activation / f"budget{budget}"
            arm.mkdir(parents=True, exist_ok=True)
            lut_path = arm / "lut.json"
            shutil.copyfile(source / "lut.json", lut_path)
            config = json.loads(
                (source / "config.json").read_text(encoding="utf-8")
            )
            controlled_summary = json.loads(
                (source / "summary.json").read_text(encoding="utf-8")
            )
            config_path = arm / "config.json"
            witness_path = arm / "witness.json"
            metadata_path = arm / "approximation_metadata.json"
            config.update(
                {
                    "experiment_id": (
                        f"matched-proof-{activation}-budget{budget}"
                    ),
                    "lut_path": lut_path.as_posix(),
                    "input_path": shared_input.as_posix(),
                    "witness_path": witness_path.as_posix(),
                    "approximation_metadata_path": metadata_path.as_posix(),
                }
            )
            config_path.write_bytes(canonical_json_bytes(config))
            started = time.perf_counter()
            generate_witness(
                [
                    "--config",
                    config_path.as_posix(),
                    "--lut",
                    lut_path.as_posix(),
                    "--input",
                    shared_input.as_posix(),
                    "--output",
                    witness_path.as_posix(),
                    "--metadata-output",
                    metadata_path.as_posix(),
                ]
            )
            prepared[(activation, budget)] = {
                "config": config_path,
                "lut": lut_path,
                "witness": witness_path,
                "witness_seconds": time.perf_counter() - started,
                "lut_seconds": float(
                    controlled_summary["generation_seconds"]
                ),
                "input_sha256": input_sha256,
            }
    original_constants = (project_root / "rust_halo2/src/lib.rs").read_bytes()
    proof_implementation = _proof_implementation_identity(project_root)

    def execute(row: dict[str, Any]) -> dict[str, Any]:
        activation = row["activation"]
        budget = int(row["budget"])
        arm = prepared[(activation, budget)]
        experiment_dir = (
            root
            / "runs"
            / f"repetition{int(row['repetition']):02d}"
            / activation
            / f"budget{budget}"
        )
        measurement_path = experiment_dir / "measurement.json"
        def current_run_identity() -> dict[str, Any]:
            return {
            "schema_version": "matched-proof-run-identity-v2",
            "activation": activation,
            "budget": budget,
            "repetition": int(row["repetition"]),
            "input_sha256": arm["input_sha256"],
            "config_sha256": _sha256(arm["config"]),
            "lut_sha256": _sha256(arm["lut"]),
            "witness_sha256": _sha256(arm["witness"]),
            "proof_implementation": proof_implementation,
            "build": protocol["proof_cost"].get(
                "build", "cargo release"
            ),
            "toolchain": {
                "cargo": _command_version("cargo", "--version"),
                "rustc": _command_version("rustc", "--version"),
            },
            "compiled_prover": _compiled_prover_identity(project_root),
            }

        run_identity = current_run_identity()
        if measurement_path.is_file():
            cached = json.loads(
                measurement_path.read_text(encoding="utf-8")
            )
            cached_artifacts = cached.get("proof_artifacts", {})
            artifacts_valid = set(cached_artifacts) == {
                "params",
                "vk",
                "proof",
                "public_instances",
            } and all(
                Path(artifact["path"]).is_file()
                and _sha256(Path(artifact["path"]))
                == artifact["sha256"]
                for artifact in cached_artifacts.values()
            )
            if (
                cached.get("run_identity") == run_identity
                and artifacts_valid
            ):
                return cached
        try:
            result = run_proof_experiment(
                arm["config"],
                experiment_dir,
                project_root=project_root,
                force=True,
            )
        finally:
            (project_root / "rust_halo2/src/lib.rs").write_bytes(
                original_constants
            )
        run_identity = current_run_identity()
        if run_identity["compiled_prover"] is None:
            raise ValueError("compiled proof boundary identity is missing")
        timings = result["production_proof"]["timings_ms"]
        sizes = result["production_proof"]["sizes_bytes"]
        proof_paths = {
            "params": experiment_dir / "proof" / "params.bin",
            "vk": experiment_dir / "proof" / "vk.bin",
            "proof": experiment_dir / "proof" / "proof.bin",
            "public_instances": (
                experiment_dir / "proof" / "public_instances.json"
            ),
        }
        proof_artifacts = {
            name: {
                "path": path.resolve().as_posix(),
                "sha256": result["artifact_hashes"][name],
            }
            for name, path in proof_paths.items()
        }
        if any(
            not Path(artifact["path"]).is_file()
            or _sha256(Path(artifact["path"])) != artifact["sha256"]
            for artifact in proof_artifacts.values()
        ):
            raise ValueError("verified proof artifact hash mismatch")
        measurement = {
            "run_identity": run_identity,
            "lut_seconds": arm["lut_seconds"],
            "witness_seconds": arm["witness_seconds"],
            "keygen_seconds": timings["keygen_time_ms"] / 1000.0,
            "prove_seconds": timings["proof_time_ms"] / 1000.0,
            "verify_seconds": (
                result["independent_verification"]["verify_time_ms"]
                / 1000.0
            ),
            "peak_rss_bytes": int(
                result["external_command_seconds"]["production_prover"][
                    "peak_process_rss_bytes"
                ]
            ),
            "proof_bytes": sizes["proof_size_bytes"],
            "params_bytes": sizes["params_size_bytes"],
            "vk_bytes": sizes["vk_size_bytes"],
            "public_instances_bytes": sizes["public_instances_size_bytes"],
            "input_sha256": arm["input_sha256"],
            "config_sha256": _sha256(arm["config"]),
            "lut_sha256": _sha256(arm["lut"]),
            "witness_sha256": _sha256(arm["witness"]),
            "independent_verifier": "passed",
            "measurement_source": "production",
            "proof_artifacts": proof_artifacts,
        }
        measurement_path.write_bytes(canonical_json_bytes(measurement))
        return measurement

    return execute
