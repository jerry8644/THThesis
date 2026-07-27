#!/usr/bin/env python3
"""PROTOTYPE — disposable estimator for THThesis GitHub issues #2–#8.

Question: given the repository as it exists on this Mac, how much wall-clock
time should Codex need to complete the approved SiLU activation-level port?

Run all probes:
    .venv/bin/python .scratch/prototype_silu_issue_estimator.py --run-all

Run interactively:
    .venv/bin/python .scratch/prototype_silu_issue_estimator.py

This prototype only reads files and runs existing validation/preflight
commands. It does not edit production code, download models, or create proofs.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv/bin/python"


@dataclass
class Probe:
    status: str = "not-run"
    seconds: float | None = None
    detail: str = ""


@dataclass
class State:
    files: Probe = field(default_factory=Probe)
    python_tests: Probe = field(default_factory=Probe)
    rust_fmt: Probe = field(default_factory=Probe)
    rust_tests: Probe = field(default_factory=Probe)
    llama_preflight: Probe = field(default_factory=Probe)


EXPECTED_NEW = {
    2: [
        "python_pipeline/formal/activation_spec.py",
        "python_pipeline/formal/gen_activation_params.py",
        "python_pipeline/tests/test_activation_spec.py",
        "python_pipeline/tests/test_hermite_artifacts.py",
    ],
    3: [
        "python_pipeline/formal/collect_llama_silu_inputs.py",
        "python_pipeline/tests/test_llama_silu_capture.py",
    ],
    4: [
        "python_pipeline/formal/zk_activation_config.py",
        "python_pipeline/formal/derive_silu_experiment.py",
        "python_pipeline/tests/test_experiment_config.py",
    ],
}

REUSABLE = {
    2: [
        "python_pipeline/formal/gen_gelu_params.py",
        "python_pipeline/formal/gen_witness_remainder.py",
    ],
    4: [
        "python_pipeline/formal/zk_gelu_config.py",
        "scripts/new_canonical_experiment.py",
    ],
    5: [
        "rust_halo2/src/lib.rs",
        "rust_halo2/src/circuits/full_circuit_packed2.rs",
        "rust_halo2/src/bin/production_prover_packed4.rs",
        "rust_halo2/src/bin/production_verify_packed4.rs",
    ],
}


def run_command(command: list[str], timeout: int) -> Probe:
    started = time.monotonic()
    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        seconds = time.monotonic() - started
        combined = "\n".join(part for part in (result.stdout, result.stderr) if part)
        tail = "\n".join(combined.strip().splitlines()[-8:])
        return Probe(
            status="pass" if result.returncode == 0 else "fail",
            seconds=round(seconds, 2),
            detail=f"exit={result.returncode}\n{tail}".strip(),
        )
    except subprocess.TimeoutExpired:
        return Probe(
            status="timeout",
            seconds=round(time.monotonic() - started, 2),
            detail=f"timeout after {timeout}s",
        )
    except FileNotFoundError as exc:
        return Probe(
            status="unavailable",
            seconds=round(time.monotonic() - started, 2),
            detail=f"missing executable: {exc.filename}",
        )


def probe_files(_: State) -> Probe:
    report: dict[str, object] = {"expected_new": {}, "reusable": {}}
    for issue, paths in EXPECTED_NEW.items():
        report["expected_new"][str(issue)] = {
            "present": sum((ROOT / path).is_file() for path in paths),
            "total": len(paths),
            "missing": [path for path in paths if not (ROOT / path).is_file()],
        }
    for issue, paths in REUSABLE.items():
        report["reusable"][str(issue)] = {
            "present": sum((ROOT / path).is_file() for path in paths),
            "total": len(paths),
        }
    return Probe(status="pass", seconds=0.0, detail=json.dumps(report, indent=2))


def probe_python_tests(_: State) -> Probe:
    return run_command(
        [
            str(PYTHON),
            "-m",
            "unittest",
            "discover",
            "-s",
            "python_pipeline/tests",
            "-p",
            "test_*.py",
        ],
        timeout=300,
    )


def probe_rust_fmt(_: State) -> Probe:
    return run_command(
        [
            "cargo",
            "fmt",
            "--check",
            "--manifest-path",
            "rust_halo2/Cargo.toml",
        ],
        timeout=300,
    )


def probe_rust_tests(_: State) -> Probe:
    return run_command(
        [
            "cargo",
            "test",
            "--release",
            "--manifest-path",
            "rust_halo2/Cargo.toml",
        ],
        timeout=1200,
    )


def probe_llama(_: State) -> Probe:
    code = """
import json
result = {}
for name in ("numpy", "torch", "transformers", "datasets"):
    try:
        module = __import__(name)
        result[name] = getattr(module, "__version__", "unknown")
    except Exception as exc:
        result[name] = "missing:" + type(exc).__name__
try:
    from transformers import AutoConfig
    AutoConfig.from_pretrained("meta-llama/Llama-2-7b-hf", local_files_only=True)
    result["checkpoint"] = "available-locally"
except Exception as exc:
    result["checkpoint"] = "unavailable:" + type(exc).__name__
print(json.dumps(result, sort_keys=True))
"""
    return run_command([str(PYTHON), "-c", code], timeout=120)


ACTIONS: dict[str, tuple[str, Callable[[State], Probe]]] = {
    "f": ("files", probe_files),
    "p": ("python_tests", probe_python_tests),
    "m": ("rust_fmt", probe_rust_fmt),
    "r": ("rust_tests", probe_rust_tests),
    "l": ("llama_preflight", probe_llama),
}


def estimate(state: State) -> dict[str, object]:
    # Coding ranges are calibrated to the concrete acceptance criteria and
    # discounted only where an existing reusable boundary was observed.
    issue_hours = {
        "2": [3.0, 5.0],
        "3": [4.0, 7.0],
        "4": [3.0, 5.0],
        "5": [3.0, 6.0],
        "6": [2.0, 8.0],
        "7": [2.0, 5.0],
        "8": [2.0, 10.0],
    }
    if state.llama_preflight.status == "pass" and "available-locally" not in state.llama_preflight.detail:
        issue_hours["6"] = [3.0, 12.0]
    if state.rust_tests.status != "pass":
        issue_hours["5"][1] += 2.0
        issue_hours["8"][1] += 2.0
    totals = [sum(v[index] for v in issue_hours.values()) for index in (0, 1)]
    return {
        "issue_hours": issue_hours,
        "total_wall_clock_hours": totals,
        "interpretation": "includes Codex implementation, debugging, and canonical compute",
    }


def render(state: State) -> None:
    os.system("clear")
    print("\033[1mPROTOTYPE — SiLU Issue #2–#8 estimator\033[0m")
    print("\033[2mRead-only probes; no downloads or production artifacts.\033[0m\n")
    for name in ("files", "python_tests", "rust_fmt", "rust_tests", "llama_preflight"):
        probe = getattr(state, name)
        elapsed = "-" if probe.seconds is None else f"{probe.seconds:.2f}s"
        print(f"\033[1m{name:17}\033[0m {probe.status:8} {elapsed}")
    print("\n\033[1mEstimate\033[0m")
    print(json.dumps(estimate(state), indent=2))
    print("\n[f] files  [p] Python tests  [m] Rust fmt  [r] Rust tests")
    print("[l] LLaMA preflight  [a] all  [q] quit")


def dispatch(state: State, key: str) -> State:
    keys = list(ACTIONS) if key == "a" else [key]
    for action_key in keys:
        if action_key not in ACTIONS:
            continue
        field_name, action = ACTIONS[action_key]
        setattr(state, field_name, action(state))
    return state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-all", action="store_true")
    args = parser.parse_args()
    state = State()
    if args.run_all:
        dispatch(state, "a")
        print(json.dumps({"state": asdict(state), "estimate": estimate(state)}, indent=2))
        return
    while True:
        render(state)
        key = input("> ").strip().lower()
        if key == "q":
            return
        dispatch(state, key)


if __name__ == "__main__":
    main()
