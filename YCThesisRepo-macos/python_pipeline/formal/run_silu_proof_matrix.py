#!/usr/bin/env python3
"""Run and validate the three-budget standalone-SiLU proof matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import psutil

try:
    from .model_evaluation_results import (
        sha256_file,
        write_json,
    )
except ImportError:
    from model_evaluation_results import sha256_file, write_json


EXPECTED_BUDGETS = (512, 8192, 32768)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _run_logged(
    command: list[str],
    *,
    cwd: Path,
    log_path: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=cwd,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        monitored = psutil.Process(process.pid)
        peak_rss = 0
        while process.poll() is None:
            processes = [monitored]
            try:
                processes.extend(monitored.children(recursive=True))
            except psutil.Error:
                pass
            for child in processes:
                try:
                    peak_rss = max(
                        peak_rss,
                        int(child.memory_info().rss),
                    )
                except psutil.Error:
                    pass
            time.sleep(0.1)
        return_code = process.wait()
        log.write(f"[exit {return_code}]\n")
    if return_code:
        raise RuntimeError(
            f"command failed with exit {return_code}; "
            f"see {log_path}"
        )
    return {
        "wall_time_seconds": time.perf_counter() - started,
        "peak_process_rss_bytes": peak_rss,
        "peak_measurement": (
            "maximum RSS of the launcher or one observed child process"
        ),
    }


def _verify_hash(
    path: Path,
    expected: str,
    label: str,
) -> str:
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(
            f"{label} SHA-256 mismatch: expected {expected}, "
            f"observed {observed}"
        )
    return observed


def _validate_completed_proof(
    project_root: Path,
    experiment: dict[str, Any],
    *,
    expected_activation: str = "silu",
) -> dict[str, Any]:
    experiment_dir = project_root / experiment["experiment_dir"]
    config_path = project_root / experiment["config_path"]
    proof_dir = experiment_dir / "proof"
    paths = {
        "mock": experiment_dir / "mock_prover_metadata.json",
        "proof_metadata": proof_dir / "proof_metadata.json",
        "verify_metadata": proof_dir / "verify_metadata.json",
        "params": proof_dir / "params.bin",
        "vk": proof_dir / "vk.bin",
        "proof": proof_dir / "proof.bin",
        "public_instances": proof_dir / "public_instances.json",
    }
    missing = [
        name for name, path in paths.items() if not path.is_file()
    ]
    if missing:
        raise ValueError(
            f"budget {experiment['budget']} missing proof artifacts: "
            + ", ".join(missing)
        )
    mock = _load_json(paths["mock"])
    proof = _load_json(paths["proof_metadata"])
    verify = _load_json(paths["verify_metadata"])
    if not mock.get("verify_succeeded"):
        raise ValueError("MockProver did not succeed")
    if not proof.get("sanity_verification_succeeded"):
        raise ValueError("production prover sanity verification failed")
    if not verify.get("verification_succeeded"):
        raise ValueError("independent verification failed")
    if {
        mock.get("activation"),
        proof.get("activation"),
        verify.get("activation"),
    } != {expected_activation}:
        raise ValueError(
            "proof stages do not all target "
            f"{expected_activation}"
        )
    if {
        mock.get("layout"),
        proof.get("layout"),
        verify.get("layout"),
    } != {"packed4"}:
        raise ValueError("proof stages do not all use packed4")
    if int(mock["k"]) != int(proof["k"]) or int(proof["k"]) != int(
        verify["k"]
    ):
        raise ValueError("proof stages disagree on circuit k")
    hashes = {
        "config": (
            config_path,
            proof["config_sha256"],
        ),
        "lut": (
            project_root / proof["lut_path"],
            proof["lut_sha256"],
        ),
        "witness": (
            project_root / proof["witness_path"],
            proof["witness_sha256"],
        ),
        "params": (paths["params"], proof["params_sha256"]),
        "vk": (paths["vk"], proof["vk_sha256"]),
        "proof": (paths["proof"], proof["proof_sha256"]),
        "public_instances": (
            paths["public_instances"],
            proof["public_instances_sha256"],
        ),
    }
    observed_hashes = {
        name: _verify_hash(path, expected, name)
        for name, (path, expected) in hashes.items()
    }
    for field in (
        "config_sha256",
        "params_sha256",
        "vk_sha256",
        "proof_sha256",
        "public_instances_sha256",
    ):
        if verify[field] != proof[field]:
            raise ValueError(
                f"prover and verifier disagree on {field}"
            )
    return {
        "budget": int(experiment["budget"]),
        "status": "complete",
        "mock_prover": {
            "succeeded": True,
            "elapsed_ms": int(mock["elapsed_ms"]),
            "k": int(mock["k"]),
            "required_rows": int(mock["required_rows"]),
            "actual_rows": int(mock["actual_rows"]),
            "witness_count": int(mock["witness_count"]),
        },
        "production_proof": {
            "sanity_verification_succeeded": True,
            "params_source": proof["params_source"],
            "timings_ms": {
                key: int(proof[key])
                for key in (
                    "params_time_ms",
                    "keygen_time_ms",
                    "proof_time_ms",
                    "sanity_verify_time_ms",
                    "total_time_ms",
                )
            },
            "sizes_bytes": {
                key: int(proof[key])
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
            "verify_time_ms": int(verify["verify_time_ms"]),
        },
        "artifact_hashes": observed_hashes,
        "claim_scope": f"standalone {expected_activation} only",
    }


def run_proof_experiment(
    config_path: Path,
    experiment_dir: Path,
    *,
    project_root: Path,
    cargo: str = "cargo",
    force: bool = False,
) -> dict[str, Any]:
    """Run the existing packed4 proof boundary for one activation config."""

    config = _load_json(config_path)
    target = config.get("target_activation", config.get("activation"))
    expected_activation = {
        "gelu": "gelu_erf",
        "erf": "gelu_erf",
        "exact": "gelu_erf",
        "exact_erf": "gelu_erf",
    }.get(str(target), str(target))
    experiment_dir.mkdir(parents=True, exist_ok=True)
    proof_dir = experiment_dir / "proof"
    log_path = experiment_dir / "proof_matrix.log"
    experiment = {
        "budget": int(config["budget"]),
        "experiment_dir": experiment_dir.as_posix(),
        "config_path": config_path.as_posix(),
    }
    if not force:
        try:
            return _validate_completed_proof(
                project_root,
                experiment,
                expected_activation=expected_activation,
            )
        except (OSError, KeyError, TypeError, ValueError):
            pass
    commands = {}
    commands["constant_sync"] = _run_logged(
        [
            sys.executable,
            "rust_halo2/scripts/update_constants_from_config.py",
            config_path.as_posix(),
            "--lib",
            "rust_halo2/src/lib.rs",
        ],
        cwd=project_root,
        log_path=log_path,
    )
    commands["mock_prover"] = _run_logged(
        [
            cargo,
            "run",
            "--release",
            "--manifest-path",
            "rust_halo2/Cargo.toml",
            "--bin",
            "mock_prover_packed4",
            "--",
            config_path.as_posix(),
            (experiment_dir / "mock_prover_metadata.json").as_posix(),
        ],
        cwd=project_root,
        log_path=log_path,
    )
    commands["production_prover"] = _run_logged(
        [
            cargo,
            "run",
            "--release",
            "--manifest-path",
            "rust_halo2/Cargo.toml",
            "--bin",
            "production_prover_packed4",
            "--",
            config_path.as_posix(),
            proof_dir.as_posix(),
        ],
        cwd=project_root,
        log_path=log_path,
    )
    commands["independent_verifier"] = _run_logged(
        [
            cargo,
            "run",
            "--release",
            "--manifest-path",
            "rust_halo2/Cargo.toml",
            "--bin",
            "production_verify_packed4",
            "--",
            config_path.as_posix(),
            proof_dir.as_posix(),
        ],
        cwd=project_root,
        log_path=log_path,
    )
    result = _validate_completed_proof(
        project_root,
        experiment,
        expected_activation=expected_activation,
    )
    result["external_command_seconds"] = commands
    return result


def _already_complete(
    project_root: Path,
    experiment: dict[str, Any],
) -> bool:
    try:
        _validate_completed_proof(project_root, experiment)
    except (OSError, KeyError, TypeError, ValueError):
        return False
    return True


def _run_matrix_once(
    family_path: Path,
    output_path: Path,
    *,
    project_root: Path,
    cargo: str,
) -> dict[str, Any]:
    family = _load_json(family_path)
    if tuple(family.get("budgets", [])) != EXPECTED_BUDGETS:
        raise ValueError("evaluation family has the wrong budget matrix")
    experiments = family["experiments"]
    if tuple(int(item["budget"]) for item in experiments) != EXPECTED_BUDGETS:
        raise ValueError("evaluation experiments are not ordered 512/8192/32768")
    commands: dict[str, dict[str, Any]] = {}
    if output_path.is_file():
        previous = _load_json(output_path)
        for result in previous.get("results", []):
            commands[str(result["budget"])] = result.get(
                "external_command_seconds",
                {},
            )
    for experiment in experiments:
        budget = int(experiment["budget"])
        config_path = project_root / experiment["config_path"]
        experiment_dir = project_root / experiment["experiment_dir"]
        proof_dir = experiment_dir / "proof"
        log_path = experiment_dir / "proof_matrix.log"
        commands.setdefault(str(budget), {})
        if _already_complete(project_root, experiment):
            print(f"[Resume] budget {budget} proof already complete")
            continue
        commands[str(budget)]["constant_sync"] = _run_logged(
            [
                sys.executable,
                "rust_halo2/scripts/update_constants_from_config.py",
                config_path.as_posix(),
                "--lib",
                "rust_halo2/src/lib.rs",
            ],
            cwd=project_root,
            log_path=log_path,
        )
        commands[str(budget)]["mock_prover"] = _run_logged(
            [
                cargo,
                "run",
                "--release",
                "--manifest-path",
                "rust_halo2/Cargo.toml",
                "--bin",
                "mock_prover_packed4",
                "--",
                config_path.as_posix(),
                (experiment_dir / "mock_prover_metadata.json").as_posix(),
            ],
            cwd=project_root,
            log_path=log_path,
        )
        commands[str(budget)]["production_prover"] = _run_logged(
            [
                cargo,
                "run",
                "--release",
                "--manifest-path",
                "rust_halo2/Cargo.toml",
                "--bin",
                "production_prover_packed4",
                "--",
                config_path.as_posix(),
                proof_dir.as_posix(),
            ],
            cwd=project_root,
            log_path=log_path,
        )
        commands[str(budget)]["independent_verifier"] = (
            _run_logged(
                [
                    cargo,
                    "run",
                    "--release",
                    "--manifest-path",
                    "rust_halo2/Cargo.toml",
                    "--bin",
                    "production_verify_packed4",
                    "--",
                    config_path.as_posix(),
                    proof_dir.as_posix(),
                ],
                cwd=project_root,
                log_path=log_path,
            )
        )
        _validate_completed_proof(project_root, experiment)
    results = [
        _validate_completed_proof(project_root, experiment)
        for experiment in experiments
    ]
    for result in results:
        result["external_command_seconds"] = commands.get(
            str(result["budget"]),
            {},
        )
    matrix = {
        "schema_version": "standalone-silu-proof-matrix-v1",
        "status": "complete",
        "family_path": family_path.as_posix(),
        "family_sha256": sha256_file(family_path),
        "budgets": list(EXPECTED_BUDGETS),
        "proof_scope": (
            "standalone SiLU only; no proof claim for SwiGLU, "
            "projections, attention, or full-model inference"
        ),
        "results": results,
    }
    write_json(output_path, matrix)
    return matrix


def run_matrix(
    family_path: Path,
    output_path: Path,
    *,
    project_root: Path,
    cargo: str,
) -> dict[str, Any]:
    family = _load_json(family_path)
    experiments = family.get("experiments", [])
    if not experiments:
        raise ValueError("evaluation family has no experiments")
    final_config = project_root / experiments[-1]["config_path"]
    final_log = (
        project_root
        / experiments[-1]["experiment_dir"]
        / "proof_matrix.log"
    )
    try:
        return _run_matrix_once(
            family_path,
            output_path,
            project_root=project_root,
            cargo=cargo,
        )
    finally:
        _run_logged(
            [
                sys.executable,
                "rust_halo2/scripts/update_constants_from_config.py",
                final_config.as_posix(),
                "--lib",
                "rust_halo2/src/lib.rs",
            ],
            cwd=project_root,
            log_path=final_log,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run MockProver, production prover, and a separate verifier "
            "for all three evaluation budgets."
        )
    )
    parser.add_argument("--family", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--project-root",
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument("--cargo", default="cargo")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    matrix = run_matrix(
        Path(args.family),
        Path(args.output),
        project_root=Path(args.project_root),
        cargo=args.cargo,
    )
    print(
        json.dumps(
            {
                "output": Path(args.output).as_posix(),
                "status": matrix["status"],
                "budgets": matrix["budgets"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
