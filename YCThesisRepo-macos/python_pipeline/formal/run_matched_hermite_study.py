#!/usr/bin/env python3
"""Run resumable stages of the matched GPT-2/LLaMA Hermite study."""

from __future__ import annotations

import argparse
import hashlib
from importlib import metadata as importlib_metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

try:
    from .assemble_matched_study import run_assemble_matched_study
    from .budget_frontier import run_budget_frontier
    from .controlled_activation_comparison import (
        run_controlled_activation_comparison,
    )
    from .factorial_mlp_study import run_factorial_mlp_study
    from .matched_study_protocol import (
        STAGES,
        canonical_json_bytes,
        load_protocol,
        protocol_sha256,
    )
    from .matched_model_stage import run_matched_model_stage
    from .matched_proof_cost import run_matched_proof_cost
    from .signed_bias_analysis import run_signed_bias_analysis
    from .up_branch_analysis import run_up_branch_analysis
except ImportError:
    from assemble_matched_study import run_assemble_matched_study
    from budget_frontier import run_budget_frontier
    from controlled_activation_comparison import (
        run_controlled_activation_comparison,
    )
    from factorial_mlp_study import run_factorial_mlp_study
    from matched_study_protocol import (
        STAGES,
        canonical_json_bytes,
        load_protocol,
        protocol_sha256,
    )
    from matched_model_stage import run_matched_model_stage
    from matched_proof_cost import run_matched_proof_cost
    from signed_bias_analysis import run_signed_bias_analysis
    from up_branch_analysis import run_up_branch_analysis


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(canonical_json_bytes(value))
    temporary.replace(path)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _version(distribution: str) -> str | None:
    try:
        return importlib_metadata.version(distribution)
    except importlib_metadata.PackageNotFoundError:
        return None


def _command_version(*command: str) -> str | None:
    completed = subprocess.run(
        list(command),
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return None
    return (completed.stdout or completed.stderr).strip() or None


def _compiled_prover_identity(project_root: Path) -> dict[str, Any]:
    binaries = {}
    for name in (
        "mock_prover_packed4",
        "production_prover_packed4",
        "production_verify_packed4",
    ):
        path = project_root / "rust_halo2/target/release" / name
        binaries[name] = (
            {
                "path": path.relative_to(project_root).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            if path.is_file()
            else None
        )
    return binaries


def _total_memory_bytes() -> int | None:
    try:
        import psutil

        return int(psutil.virtual_memory().total)
    except (ImportError, AttributeError):
        return None


def _provenance(protocol: dict[str, Any], identity: str) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[2]
    source_relatives = {
        relative
        for values in STAGE_IMPLEMENTATIONS.values()
        for relative in values
    }
    source_relatives.update(
        path.relative_to(project_root).as_posix()
        for path in (project_root / "rust_halo2/src").rglob("*.rs")
    )
    source_paths = tuple(
        project_root / relative for relative in sorted(source_relatives)
    )

    def git_output(*arguments: str) -> str | None:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=project_root,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip() if completed.returncode == 0 else None

    source_hashes = {
        path.relative_to(project_root).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in source_paths
    }
    git_status = git_output("status", "--porcelain=v1")
    return {
        "schema_version": "matched-hermite-study-provenance-v2",
        "study_id": protocol["study_id"],
        "protocol_sha256": identity,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "torch": _version("torch"),
            "transformers": _version("transformers"),
            "datasets": _version("datasets"),
            "numpy": _version("numpy"),
            "psutil": _version("psutil"),
            "huggingface_hub": _version("huggingface-hub"),
            "cargo": _command_version("cargo", "--version"),
            "rustc": _command_version("rustc", "--version"),
            "proof_build_mode": protocol.get("proof_cost", {}).get(
                "build", "cargo release"
            ),
            "cpu_count": os.cpu_count(),
            "processor": platform.processor(),
            "total_memory_bytes": _total_memory_bytes(),
            "process_environment": {
                key: os.environ.get(key)
                for key in (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "RAYON_NUM_THREADS",
                    "PYTORCH_ENABLE_MPS_FALLBACK",
                )
            },
            "compiled_prover": _compiled_prover_identity(project_root),
        },
        "source": {
            "git_head": git_output("rev-parse", "HEAD"),
            "git_dirty": bool(git_status),
            "git_status_sha256": (
                hashlib.sha256(
                    (git_status or "").encode("utf-8")
                ).hexdigest()
            ),
            "files": source_hashes,
        },
    }


def _prepare(
    protocol: dict[str, Any],
    identity: str,
    output_dir: Path,
) -> None:
    _write_json(output_dir / "protocol.json", protocol)
    _write_json(
        output_dir / "provenance.json",
        _provenance(protocol, identity),
    )


def _factorial_and_up_branch(
    protocol: dict[str, Any],
    identity: str,
    output_dir: Path,
) -> None:
    run_factorial_mlp_study(protocol, identity, output_dir)
    run_up_branch_analysis(protocol, identity, output_dir)


STAGE_HANDLERS = {
    "prepare": _prepare,
    "controlled_activation": run_controlled_activation_comparison,
    "model_evaluation": run_matched_model_stage,
    "factorial_mlp": _factorial_and_up_branch,
    "signed_bias": run_signed_bias_analysis,
    "proof_cost": run_matched_proof_cost,
    "budget_frontier": run_budget_frontier,
    "assemble": run_assemble_matched_study,
}

STAGE_ARTIFACTS = {
    "prepare": ("protocol.json", "provenance.json"),
    "controlled_activation": ("controlled_activation/summary.json",),
    "model_evaluation": (
        "model_evaluation/summary.json",
        "model_evaluation/signed_bias_records.json",
    ),
    "factorial_mlp": (
        "factorial_mlp/summary.json",
        "up_branch/summary.json",
    ),
    "signed_bias": ("signed_bias/summary.json",),
    "proof_cost": ("proof_cost/summary.json",),
    "budget_frontier": ("budget_frontier/summary.json",),
    "assemble": (
        "bundle/summary.json",
        "bundle/REPORT.zh-TW.md",
    ),
}

STAGE_IMPLEMENTATIONS = {
    "prepare": (
        "python_pipeline/formal/run_matched_hermite_study.py",
        "python_pipeline/formal/matched_study_protocol.py",
        "python_pipeline/formal/assemble_matched_study.py",
        "python_pipeline/formal/activation_spec.py",
        "python_pipeline/formal/budget_frontier.py",
        "python_pipeline/formal/capture_llama_up_branch.py",
        "python_pipeline/formal/controlled_activation_comparison.py",
        "python_pipeline/formal/cross_model_metrics.py",
        "python_pipeline/formal/evaluate_llama_swiglu.py",
        "python_pipeline/formal/evaluation_manifests.py",
        "python_pipeline/formal/evaluation_metrics.py",
        "python_pipeline/formal/factorial_mlp_study.py",
        "python_pipeline/formal/gen_activation_params.py",
        "python_pipeline/formal/gen_witness_remainder.py",
        "python_pipeline/formal/hermite_batch_evaluator.py",
        "python_pipeline/formal/matched_gpt2_evaluator.py",
        "python_pipeline/formal/matched_model_stage.py",
        "python_pipeline/formal/matched_proof_cost.py",
        "python_pipeline/formal/model_evaluation_results.py",
        "python_pipeline/formal/research_result_invariance.py",
        "python_pipeline/formal/run_silu_proof_matrix.py",
        "python_pipeline/formal/signed_bias_analysis.py",
        "python_pipeline/formal/up_branch_analysis.py",
        "python_pipeline/formal/zk_activation_config.py",
        "python_pipeline/formal/zk_gelu_config.py",
        "python_pipeline/native/hermite_eval.cpp",
        "rust_halo2/Cargo.toml",
        "rust_halo2/Cargo.lock",
        "rust_halo2/scripts/update_constants_from_config.py",
    ),
    "controlled_activation": (
        "python_pipeline/formal/controlled_activation_comparison.py",
        "python_pipeline/formal/hermite_batch_evaluator.py",
        "python_pipeline/formal/gen_activation_params.py",
        "python_pipeline/formal/activation_spec.py",
        "python_pipeline/formal/evaluation_metrics.py",
        "python_pipeline/formal/zk_activation_config.py",
        "python_pipeline/formal/zk_gelu_config.py",
        "python_pipeline/native/hermite_eval.cpp",
    ),
    "model_evaluation": (
        "python_pipeline/formal/matched_model_stage.py",
        "python_pipeline/formal/matched_gpt2_evaluator.py",
        "python_pipeline/formal/capture_llama_up_branch.py",
        "python_pipeline/formal/evaluate_llama_swiglu.py",
        "python_pipeline/formal/cross_model_metrics.py",
        "python_pipeline/formal/evaluation_metrics.py",
        "python_pipeline/formal/evaluation_manifests.py",
        "python_pipeline/formal/hermite_batch_evaluator.py",
        "python_pipeline/formal/model_evaluation_results.py",
        "python_pipeline/formal/research_result_invariance.py",
        "python_pipeline/formal/activation_spec.py",
        "python_pipeline/formal/gen_activation_params.py",
        "python_pipeline/formal/zk_activation_config.py",
        "python_pipeline/formal/zk_gelu_config.py",
        "python_pipeline/native/hermite_eval.cpp",
    ),
    "factorial_mlp": (
        "python_pipeline/formal/factorial_mlp_study.py",
        "python_pipeline/formal/up_branch_analysis.py",
        "python_pipeline/formal/capture_llama_up_branch.py",
        "python_pipeline/formal/evaluate_llama_swiglu.py",
        "python_pipeline/formal/evaluation_manifests.py",
        "python_pipeline/formal/evaluation_metrics.py",
        "python_pipeline/formal/hermite_batch_evaluator.py",
        "python_pipeline/formal/model_evaluation_results.py",
        "python_pipeline/formal/research_result_invariance.py",
        "python_pipeline/formal/activation_spec.py",
        "python_pipeline/formal/gen_activation_params.py",
        "python_pipeline/formal/zk_activation_config.py",
        "python_pipeline/formal/zk_gelu_config.py",
        "python_pipeline/native/hermite_eval.cpp",
    ),
    "signed_bias": (
        "python_pipeline/formal/signed_bias_analysis.py",
    ),
    "proof_cost": (
        "python_pipeline/formal/matched_proof_cost.py",
        "python_pipeline/formal/run_silu_proof_matrix.py",
        "python_pipeline/formal/activation_spec.py",
        "python_pipeline/formal/gen_activation_params.py",
        "python_pipeline/formal/gen_witness_remainder.py",
        "python_pipeline/formal/model_evaluation_results.py",
        "python_pipeline/formal/zk_gelu_config.py",
        "rust_halo2/Cargo.toml",
        "rust_halo2/Cargo.lock",
        "rust_halo2/scripts/update_constants_from_config.py",
    ),
    "budget_frontier": (
        "python_pipeline/formal/budget_frontier.py",
    ),
    "assemble": (
        "python_pipeline/formal/assemble_matched_study.py",
    ),
}

STAGE_UPSTREAM_ARTIFACTS = {
    "prepare": (),
    "controlled_activation": ("protocol.json",),
    "model_evaluation": (
        "protocol.json",
        "controlled_activation/summary.json",
    ),
    "factorial_mlp": (
        "protocol.json",
        "controlled_activation/summary.json",
    ),
    "signed_bias": (
        "protocol.json",
        "model_evaluation/summary.json",
        "model_evaluation/signed_bias_records.json",
    ),
    "proof_cost": (
        "protocol.json",
        "controlled_activation/summary.json",
    ),
    "budget_frontier": (
        "protocol.json",
        "controlled_activation/summary.json",
        "model_evaluation/summary.json",
        "proof_cost/summary.json",
    ),
    "assemble": (
        "protocol.json",
        *tuple(STAGE_ARTIFACTS[stage][0] for stage in (
            "controlled_activation",
            "model_evaluation",
            "factorial_mlp",
            "signed_bias",
            "proof_cost",
            "budget_frontier",
        )),
        "up_branch/summary.json",
    ),
}

STAGE_UPSTREAM_STAGES = {
    "prepare": (),
    "controlled_activation": ("prepare",),
    "model_evaluation": ("controlled_activation",),
    "factorial_mlp": ("controlled_activation",),
    "signed_bias": ("model_evaluation",),
    "proof_cost": ("controlled_activation",),
    "budget_frontier": (
        "controlled_activation",
        "model_evaluation",
        "proof_cost",
    ),
    "assemble": (
        "controlled_activation",
        "model_evaluation",
        "factorial_mlp",
        "signed_bias",
        "proof_cost",
        "budget_frontier",
    ),
}


def _artifact_identity(
    stage: str,
    output_dir: Path,
) -> dict[str, str]:
    identity = {}
    project_root = Path(__file__).resolve().parents[2]
    relatives = list(STAGE_ARTIFACTS[stage])
    if stage == "controlled_activation":
        relatives.extend(
            path.relative_to(output_dir).as_posix()
            for path in sorted(
                (output_dir / "controlled_activation").glob(
                    "*/budget*/*.json"
                )
            )
        )
    elif stage == "model_evaluation":
        relatives.extend(
            path.relative_to(output_dir).as_posix()
            for path in sorted(
                (output_dir / "model_evaluation").glob("*.jsonl")
            )
        )
        identity_path = (
            output_dir / "model_evaluation" / "gpt2-run-identity.json"
        )
        if identity_path.is_file():
            relatives.append(
                identity_path.relative_to(output_dir).as_posix()
            )
    elif stage == "proof_cost":
        measurement_paths = sorted(
            (output_dir / "proof_cost").glob("**/measurement.json")
        )
        relatives.extend(
            path.relative_to(output_dir).as_posix()
            for path in measurement_paths
        )
        for measurement_path in measurement_paths:
            measurement = _load_json(measurement_path)
            for artifact in measurement.get(
                "proof_artifacts", {}
            ).values():
                artifact_path = Path(artifact["path"])
                if not artifact_path.is_file():
                    raise ValueError(
                        f"proof artifact is missing: {artifact_path}"
                    )
                observed = hashlib.sha256(
                    artifact_path.read_bytes()
                ).hexdigest()
                if observed != artifact["sha256"]:
                    raise ValueError(
                        f"proof artifact hash mismatch: {artifact_path}"
                    )
                identity[
                    f"external:{artifact_path.as_posix()}"
                ] = observed
    elif stage == "assemble":
        for directory in ("bundle/charts", "bundle/data"):
            relatives.extend(
                path.relative_to(output_dir).as_posix()
                for path in sorted((output_dir / directory).glob("*"))
                if path.is_file()
            )
        raw_index_path = (
            output_dir / "bundle/data/raw_artifact_index.json"
        )
        raw_index = _load_json(raw_index_path)
        raw_dir = output_dir / "bundle/raw"
        expected_links = raw_index.get("links", {})
        observed_names = {
            path.name for path in raw_dir.iterdir() if path.is_symlink()
        }
        if observed_names != set(expected_links):
            raise ValueError("bundle raw symlink set mismatch")
        for name, expected_target in sorted(expected_links.items()):
            link = raw_dir / name
            if (
                not link.is_symlink()
                or os.readlink(link) != expected_target
                or not link.resolve().exists()
            ):
                raise ValueError(
                    f"bundle raw symlink target mismatch: {link}"
                )
            binding = {
                "link": link.relative_to(output_dir).as_posix(),
                "target": expected_target,
                "resolved": link.resolve().as_posix(),
            }
            identity[f"symlink:{binding['link']}"] = hashlib.sha256(
                canonical_json_bytes(binding)
            ).hexdigest()
    for relative in dict.fromkeys(relatives):
        path = output_dir / relative
        if not path.is_file():
            raise ValueError(
                f"completed stage artifact is missing: {relative}"
            )
        identity[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.suffix == ".json":
            payload = _load_json(path)
            observed = (
                payload.get("protocol_sha256")
                if isinstance(payload, dict)
                else None
            )
            if observed is not None:
                protocol_path = output_dir / "protocol.json"
                expected = protocol_sha256(_load_json(protocol_path))
                if observed != expected:
                    raise ValueError(
                        f"artifact protocol identity mismatch: {relative}"
                    )
    if stage == "model_evaluation":
        summary = _load_json(output_dir / "model_evaluation/summary.json")
        for cell in summary.get("cells", []):
            source_value = cell.get("source_path")
            if source_value:
                source = Path(source_value)
                if not source.is_absolute():
                    source = Path(__file__).resolve().parents[2] / source
                key = f"external:{source.as_posix()}"
                if not source.is_file():
                    raise ValueError(
                        f"bound model source is missing: {source}"
                    )
                identity[key] = hashlib.sha256(
                    source.read_bytes()
                ).hexdigest()
            artifacts_value = cell.get("source_artifacts_path")
            if artifacts_value:
                artifact_manifest = Path(artifacts_value)
                if not artifact_manifest.is_absolute():
                    artifact_manifest = (
                        Path(__file__).resolve().parents[2]
                        / artifact_manifest
                    )
                manifest_payload = _load_json(artifact_manifest)
                identity[
                    f"external:{artifact_manifest.as_posix()}"
                ] = hashlib.sha256(
                    artifact_manifest.read_bytes()
                ).hexdigest()
                for artifact in manifest_payload.get("artifacts", []):
                    artifact_path = (
                        artifact_manifest.parent / artifact["path"]
                    )
                    observed_hash = hashlib.sha256(
                        artifact_path.read_bytes()
                    ).hexdigest()
                    if observed_hash != artifact["sha256"]:
                        raise ValueError(
                            f"bound LLaMA artifact hash mismatch: "
                            f"{artifact_path}"
                        )
                    identity[
                        f"external:{artifact_path.as_posix()}"
                    ] = observed_hash
        for metadata_value in summary.get(
            "llama_signed_activation_sources", {}
        ).values():
            metadata_path = Path(metadata_value)
            if not metadata_path.is_absolute():
                metadata_path = (
                    Path(__file__).resolve().parents[2] / metadata_path
                )
            metadata = _load_json(metadata_path)
            records_path = Path(metadata["records_path"])
            if not records_path.is_absolute():
                records_path = (
                    Path(__file__).resolve().parents[2] / records_path
                )
            run_identity_path = Path(metadata["run_identity_path"])
            if not run_identity_path.is_absolute():
                run_identity_path = (
                    Path(__file__).resolve().parents[2]
                    / run_identity_path
                )
            for bound_path in (
                metadata_path,
                records_path,
                run_identity_path,
            ):
                identity[
                    f"external:{bound_path.as_posix()}"
                ] = hashlib.sha256(
                    bound_path.read_bytes()
                ).hexdigest()
    if stage == "factorial_mlp":
        up_summary = _load_json(output_dir / "up_branch/summary.json")
        trace_values = up_summary.get("trace_paths", {})
        if not trace_values:
            legacy_trace = up_summary.get("trace_metadata", {}).get(
                "trace_path"
            )
            trace_values = (
                {"legacy": legacy_trace} if legacy_trace else {}
            )
        for corpus_id, trace_value in sorted(trace_values.items()):
            trace = Path(trace_value)
            if not trace.is_absolute():
                trace = Path(__file__).resolve().parents[2] / trace
            if not trace.is_file():
                raise ValueError("bound up-branch trace is missing")
            identity[
                f"external:{corpus_id}:{trace.as_posix()}"
            ] = hashlib.sha256(
                trace.read_bytes()
            ).hexdigest()
            for bound_path in (
                trace.with_name("real_trace_metadata.json"),
                trace.with_name("capture_run_identity.json"),
            ):
                if not bound_path.is_file():
                    raise ValueError(
                        f"bound up-branch identity is missing: {bound_path}"
                    )
                identity[
                    f"external:{bound_path.as_posix()}"
                ] = hashlib.sha256(
                    bound_path.read_bytes()
                ).hexdigest()
    implementation_paths = [
        project_root / relative
        for relative in STAGE_IMPLEMENTATIONS[stage]
    ]
    if stage in {"prepare", "proof_cost"}:
        implementation_paths.extend(
            sorted((project_root / "rust_halo2/src").rglob("*.rs"))
        )
    for path in implementation_paths:
        relative = path.relative_to(project_root).as_posix()
        identity[f"implementation:{relative}"] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    for relative in STAGE_UPSTREAM_ARTIFACTS[stage]:
        path = output_dir / relative
        if not path.is_file():
            raise ValueError(
                f"stage upstream artifact is missing: {relative}"
            )
        identity[f"upstream:{relative}"] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    for upstream_stage in STAGE_UPSTREAM_STAGES[stage]:
        for key, value in _artifact_identity(
            upstream_stage, output_dir
        ).items():
            identity[f"upstream-stage:{upstream_stage}:{key}"] = value
    return identity


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one stage of the matched Hermite study."
    )
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--stage", choices=STAGES, required=True)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    protocol = load_protocol(args.protocol)
    if args.stage not in protocol["stages"]:
        raise ValueError(
            f"stage {args.stage} is not enabled by the protocol"
        )
    identity = protocol_sha256(protocol)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    status_path = output_dir / "stage_status.json"
    status = (
        _load_json(status_path)
        if status_path.is_file()
        else {
            "schema_version": "matched-hermite-study-status-v1",
            "study_id": protocol["study_id"],
            "protocol_sha256": identity,
            "stages": {},
        }
    )
    if status.get("protocol_sha256") != identity:
        raise ValueError(
            "protocol identity mismatch for existing result root"
        )
    for upstream_stage in STAGE_UPSTREAM_STAGES[args.stage]:
        upstream_status = status["stages"].get(upstream_stage, {})
        if upstream_status.get("status") != "complete":
            raise ValueError(
                f"upstream stage is not complete: {upstream_stage}"
            )
        observed_upstream = _artifact_identity(
            upstream_stage, output_dir
        )
        if upstream_status.get("artifacts") != observed_upstream:
            raise ValueError(
                f"upstream stage identity mismatch: {upstream_stage}"
            )
    existing = status["stages"].get(args.stage)
    if existing and existing.get("status") == "complete":
        observed_artifacts = _artifact_identity(args.stage, output_dir)
        if existing.get("artifacts") == observed_artifacts:
            print(f"[Resume] {args.stage} already complete")
            return 0
        prior_artifacts = existing.get("artifacts", {})
        protected_keys = {
            key
            for key in set(prior_artifacts) | set(observed_artifacts)
            if not key.startswith("implementation:")
            and not key.startswith("upstream:")
            and not key.startswith("upstream-stage:")
        }
        if any(
            prior_artifacts.get(key) != observed_artifacts.get(key)
            for key in protected_keys
        ):
            raise ValueError(
                f"completed stage identity mismatch: {args.stage}"
            )
        print(
            f"[Invalidate] {args.stage} implementation or upstream "
            "identity changed; rebuilding"
        )
    handler = STAGE_HANDLERS.get(args.stage)
    if handler is None:
        raise ValueError(f"stage {args.stage} is not implemented")
    started = time.perf_counter()
    status["stages"][args.stage] = {
        "status": "running",
        "pid": os.getpid(),
    }
    _write_json(status_path, status)
    try:
        handler(protocol, identity, output_dir)
    except Exception as error:
        status["stages"][args.stage] = {
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
        }
        _write_json(status_path, status)
        raise
    status["stages"][args.stage] = {
        "status": "complete",
        "wall_time_seconds": time.perf_counter() - started,
        "artifacts": _artifact_identity(args.stage, output_dir),
    }
    _write_json(status_path, status)
    print(
        json.dumps(
            {
                "study_id": protocol["study_id"],
                "protocol_sha256": identity,
                "stage": args.stage,
                "status": "complete",
                "output_dir": output_dir.as_posix(),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
