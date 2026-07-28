#!/usr/bin/env python3
"""Paired performance qualification for the LLaMA evaluation paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
from typing import Any

try:
    from .evaluate_llama_swiglu import FORMAL_IMPLEMENTATION_PATHS
    from .evaluation_manifests import load_manifest
    from .model_evaluation_results import (
        sha256_file,
        sha256_json,
        write_json,
    )
    from .research_result_invariance import compare_result_directories
except ImportError:
    from evaluate_llama_swiglu import FORMAL_IMPLEMENTATION_PATHS
    from evaluation_manifests import load_manifest
    from model_evaluation_results import sha256_file, sha256_json, write_json
    from research_result_invariance import compare_result_directories


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_COMMAND = (
    PROJECT_ROOT / "python_pipeline" / "formal" / "evaluate_llama_swiglu.py"
)
EXPECTED_CORPORA = {"wikitext2", "lambada1000"}
EXPECTED_BUDGETS = {"512", "8192", "32768"}
SCHEMA_VERSION = "silu-swiglu-performance-qualification-v1"


def _bootstrap_median_ci(
    values: list[float],
    *,
    repetitions: int,
    random_source: random.Random,
) -> list[float]:
    estimates = []
    for _ in range(repetitions):
        sample = [
            values[random_source.randrange(len(values))]
            for _item in values
        ]
        estimates.append(float(statistics.median(sample)))
    estimates.sort()
    lower = int(0.025 * (len(estimates) - 1))
    upper = int(0.975 * (len(estimates) - 1))
    return [estimates[lower], estimates[upper]]


def _effect(
    pairs: list[dict[str, float]],
    *,
    bootstrap_repetitions: int,
    random_source: random.Random,
) -> dict[str, Any]:
    speedups = [
        float(pair["reference_seconds"]) / float(pair["candidate_seconds"])
        for pair in pairs
    ]
    reductions = [
        (
            1.0
            - float(pair["candidate_seconds"])
            / float(pair["reference_seconds"])
        )
        * 100.0
        for pair in pairs
    ]
    return {
        "pair_count": len(pairs),
        "median_reference_seconds": float(
            statistics.median(
                float(pair["reference_seconds"]) for pair in pairs
            )
        ),
        "median_candidate_seconds": float(
            statistics.median(
                float(pair["candidate_seconds"]) for pair in pairs
            )
        ),
        "median_speedup": float(statistics.median(speedups)),
        "speedup_ci95": _bootstrap_median_ci(
            speedups,
            repetitions=bootstrap_repetitions,
            random_source=random_source,
        ),
        "median_wall_time_reduction_percent": float(
            statistics.median(reductions)
        ),
        "wall_time_reduction_percent_ci95": _bootstrap_median_ci(
            reductions,
            repetitions=bootstrap_repetitions,
            random_source=random_source,
        ),
    }


def summarize_paired_trials(
    trials: list[dict[str, Any]],
    *,
    bootstrap_repetitions: int = 10_000,
    seed: int = 20260728,
) -> dict[str, Any]:
    if not trials:
        raise ValueError("performance qualification requires paired trials")
    if bootstrap_repetitions <= 0:
        raise ValueError("bootstrap repetitions must be positive")
    corpora = {str(trial.get("corpus_id")) for trial in trials}
    if corpora != EXPECTED_CORPORA:
        raise ValueError(
            "performance qualification requires both formal corpora"
        )
    seen = set()
    for trial in trials:
        identity = (str(trial["corpus_id"]), int(trial["trial"]))
        if identity in seen:
            raise ValueError("duplicate corpus/trial pair")
        seen.add(identity)
        if trial.get("research_result_invariance") is not True:
            raise ValueError(
                "every performance trial must pass research-result invariance"
            )
        if set(trial.get("budgets", {})) != EXPECTED_BUDGETS:
            raise ValueError(
                "every performance trial must contain three formal budgets"
            )
        for pair in [
            trial,
            *trial["budgets"].values(),
        ]:
            if (
                float(pair["reference_seconds"]) <= 0
                or float(pair["candidate_seconds"]) <= 0
            ):
                raise ValueError("performance timings must be positive")
    random_source = random.Random(seed)
    overall_pairs = [
        {
            "reference_seconds": float(trial["reference_seconds"]),
            "candidate_seconds": float(trial["candidate_seconds"]),
        }
        for trial in trials
    ]
    per_corpus = {
        corpus: _effect(
            [
                {
                    "reference_seconds": float(
                        trial["reference_seconds"]
                    ),
                    "candidate_seconds": float(
                        trial["candidate_seconds"]
                    ),
                }
                for trial in trials
                if trial["corpus_id"] == corpus
            ],
            bootstrap_repetitions=bootstrap_repetitions,
            random_source=random_source,
        )
        for corpus in sorted(EXPECTED_CORPORA)
    }
    per_budget = {
        budget: _effect(
            [
                {
                    "reference_seconds": float(
                        trial["budgets"][budget]["reference_seconds"]
                    ),
                    "candidate_seconds": float(
                        trial["budgets"][budget]["candidate_seconds"]
                    ),
                }
                for trial in trials
            ],
            bootstrap_repetitions=bootstrap_repetitions,
            random_source=random_source,
        )
        for budget in sorted(EXPECTED_BUDGETS, key=int)
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "claim_scope": "execution cost only",
        "research_result_use_prohibited": True,
        "corpora": sorted(EXPECTED_CORPORA),
        "budgets": sorted(EXPECTED_BUDGETS, key=int),
        "pair_count": len(trials),
        "bootstrap": {
            "method": "paired nonparametric bootstrap of the median",
            "repetitions": bootstrap_repetitions,
            "seed": seed,
        },
        "overall": _effect(
            overall_pairs,
            bootstrap_repetitions=bootstrap_repetitions,
            random_source=random_source,
        ),
        "per_corpus": per_corpus,
        "per_budget": per_budget,
        "trials": trials,
    }


def _run_evaluation(
    *,
    manifest: Path,
    configs: list[Path],
    model: str,
    tokenizer: str | None,
    device: str,
    max_samples: int,
    activation_path: str,
    workers: int,
    output_dir: Path,
    warmup: bool,
) -> dict[str, Any]:
    summary_path = output_dir / "summary.json"
    if summary_path.is_file():
        metadata = json.loads(
            (output_dir / "run_metadata.json").read_text(encoding="utf-8")
        )
        identity = metadata.get("formal_run_identity", {})
        expected_implementation = {
            path.relative_to(PROJECT_ROOT).as_posix(): sha256_file(path)
            for path in FORMAL_IMPLEMENTATION_PATHS
        }
        if (
            identity.get("workers") != workers
            or identity.get("evaluator_mode") != activation_path
            or identity.get("warmup") is not warmup
            or identity.get("implementation_sha256")
            != expected_implementation
        ):
            raise ValueError(
                "existing qualification run identity mismatch; "
                "use a new output directory"
            )
    else:
        command = [
            sys.executable,
            str(EVALUATION_COMMAND),
            "--manifest",
            str(manifest),
            "--model",
            model,
            "--device",
            device,
            "--output-dir",
            str(output_dir),
            "--max-samples",
            str(max_samples),
            "--progress-every",
            "0",
            "--activation-path",
            activation_path,
            "--workers",
            str(workers),
        ]
        if warmup:
            command.append("--warmup")
        if tokenizer:
            command.extend(["--tokenizer", tokenizer])
        for config in configs:
            command.extend(["--config", str(config)])
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "performance evaluation failed:\n"
                f"{completed.stdout}\n{completed.stderr}"
            )
    return json.loads(summary_path.read_text(encoding="utf-8"))


def run_qualification(args: argparse.Namespace) -> dict[str, Any]:
    if args.trials <= 0 or args.max_samples <= 0:
        raise ValueError("trials and max-samples must be positive")
    manifests: dict[str, Path] = {}
    workload = {}
    for value in args.manifest:
        path = Path(value)
        manifest = load_manifest(path)
        corpus_id = str(manifest["corpus_id"])
        if corpus_id in manifests:
            raise ValueError(f"duplicate manifest corpus: {corpus_id}")
        manifests[corpus_id] = path
        selected = manifest["samples"][: args.max_samples]
        if len(selected) != args.max_samples:
            raise ValueError(
                f"manifest {corpus_id} has too few qualification samples"
            )
        workload[corpus_id] = {
            "manifest_sha256": manifest["manifest_sha256"],
            "sample_ids": [sample["sample_id"] for sample in selected],
            "sample_text_sha256": [
                sample["text_sha256"] for sample in selected
            ],
        }
    if set(manifests) != EXPECTED_CORPORA:
        raise ValueError(
            "qualification runner requires WikiText-2 and LAMBADA manifests"
        )
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    configs = [Path(value) for value in args.config]
    run_records = []
    for trial_index in range(args.trials):
        for corpus_id in sorted(manifests):
            paths = ["witness-compatible", "model"]
            if (trial_index + (corpus_id == "wikitext2")) % 2:
                paths.reverse()
            summaries = {}
            directories = {}
            for activation_path in paths:
                workers = 1 if activation_path == "witness-compatible" else 8
                result_dir = (
                    output_root
                    / "runs"
                    / f"trial-{trial_index:02d}"
                    / corpus_id
                    / activation_path
                )
                directories[activation_path] = result_dir
                summaries[activation_path] = _run_evaluation(
                    manifest=manifests[corpus_id],
                    configs=configs,
                    model=args.model,
                    tokenizer=args.tokenizer,
                    device=args.device,
                    max_samples=args.max_samples,
                    activation_path=activation_path,
                    workers=workers,
                    output_dir=result_dir,
                    warmup=True,
                )
            invariance = compare_result_directories(
                directories["witness-compatible"],
                directories["model"],
            )
            if not invariance["passed"]:
                raise RuntimeError(
                    "performance pair failed research-result invariance: "
                    f"{invariance['mismatch']}"
                )
            reference = summaries["witness-compatible"]
            candidate = summaries["model"]
            record = {
                "corpus_id": corpus_id,
                "trial": trial_index,
                "execution_order": paths,
                "reference_seconds": float(
                    reference["execution"]["wall_time_seconds"]
                ),
                "candidate_seconds": float(
                    candidate["execution"]["wall_time_seconds"]
                ),
                "budgets": {
                    budget: {
                        "reference_seconds": float(
                            reference["arms"][budget]["runtime_seconds"]
                        ),
                        "candidate_seconds": float(
                            candidate["arms"][budget]["runtime_seconds"]
                        ),
                    }
                    for budget in sorted(EXPECTED_BUDGETS, key=int)
                },
                "research_result_invariance": True,
            }
            run_records.append(record)
            write_json(output_root / "trials.json", run_records)
    report = summarize_paired_trials(
        run_records,
        bootstrap_repetitions=args.bootstrap_repetitions,
        seed=args.seed,
    )
    report["workload"] = workload
    report["workload_sha256"] = sha256_json(workload)
    write_json(output_root / "qualification_report.json", report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run paired, warmed LLaMA/SwiGLU performance qualification. "
            "Outputs are Execution Cost Data only."
        )
    )
    parser.add_argument(
        "--manifest",
        action="append",
        required=True,
        help="Repeat for WikiText-2 and LAMBADA.",
    )
    parser.add_argument(
        "--config",
        action="append",
        required=True,
        help="Repeat for budgets 512, 8192, and 32768.",
    )
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--tokenizer")
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--max-samples", type=int, default=1)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--output-dir", required=True)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    report = run_qualification(args)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
