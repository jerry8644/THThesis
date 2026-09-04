#!/usr/bin/env python3
"""Run the ZKTorch WikiText-2 sf8 cold/warm experiment without shell scripts."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


EXPERIMENT_RELATIVE = Path("experiments/wikitext2_sample120_layer2_gelu")
CONFIG_NAME = "config_gelu_wikitext2_sf8.yaml"
CACHE_RELATIVE = Path("layer_setup/8_15_14")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ZKTorch sf8 with cold/warm timing and saved logs."
    )
    parser.add_argument("--zktorch-root", required=True, help="Path to the ZKTorch repository root.")
    parser.add_argument("--run", choices=["cold", "warm", "both"], default="both")
    parser.add_argument(
        "--allow-existing-cache",
        action="store_true",
        help="Allow a requested cold run even when the known sf8 layer cache already exists.",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Skip the untimed release build performed before the experiment.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate and print commands only.")
    return parser.parse_args()


def build_zktorch(root: Path, cargo: str, dry_run: bool) -> None:
    command = [cargo, "build", "--release", "--bin", "zk_torch", "--features", "fold"]
    print(f"[build] cwd: {root}")
    print(f"[build] command: {' '.join(command)}")
    if dry_run:
        return
    subprocess.run(command, cwd=root, check=True)


def run_once(root: Path, label: str, cargo: str, dry_run: bool) -> None:
    experiment_dir = root / EXPERIMENT_RELATIVE
    config = experiment_dir / CONFIG_NAME
    suffix = "" if label == "cold" else "_warm"
    log_path = experiment_dir / f"gelu_wikitext2_sample120_layer2_sf8{suffix}_run.log"
    time_path = experiment_dir / f"gelu_wikitext2_sample120_layer2_sf8{suffix}_time.txt"
    metadata_path = experiment_dir / f"gelu_wikitext2_sample120_layer2_sf8{suffix}_runner_metadata.json"

    cargo_command = [
        cargo,
        "run",
        "--release",
        "--bin",
        "zk_torch",
        "--features",
        "fold",
        "--",
        str(config.relative_to(root)),
    ]

    use_gnu_time = sys.platform.startswith("linux") and Path("/usr/bin/time").is_file()
    command = (
        ["/usr/bin/time", "-v", "-o", str(time_path), *cargo_command]
        if use_gnu_time
        else cargo_command
    )

    print(f"[{label}] cwd: {root}")
    print(f"[{label}] command: {' '.join(command)}")
    print(f"[{label}] log: {log_path}")
    if dry_run:
        return

    environment = os.environ.copy()
    environment["RUST_LOG"] = "debug"
    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()

    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=root,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log_file.write(line)
        return_code = process.wait()

    wall_seconds = time.perf_counter() - started
    metadata = {
        "run": label,
        "started_at_utc": started_at.isoformat(),
        "wall_time_seconds": wall_seconds,
        "return_code": return_code,
        "platform": platform.platform(),
        "python": sys.version,
        "used_gnu_time_v": use_gnu_time,
        "command": command,
        "log_path": str(log_path),
        "external_time_path": str(time_path) if use_gnu_time else None,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    if not use_gnu_time:
        time_path.write_text(
            "GNU /usr/bin/time -v was unavailable.\n"
            f"python_wall_time_seconds={wall_seconds:.6f}\n",
            encoding="utf-8",
        )

    print(f"[{label}] wall time: {wall_seconds:.3f} s")
    print(f"[{label}] metadata: {metadata_path}")
    if return_code != 0:
        raise SystemExit(f"ZKTorch {label} run failed with exit code {return_code}")


def main() -> int:
    args = parse_args()
    root = Path(args.zktorch_root).expanduser().resolve()
    config = root / EXPERIMENT_RELATIVE / CONFIG_NAME
    challenge = root / "challenge_0018"
    cache = root / CACHE_RELATIVE

    if not (root / "Cargo.toml").is_file():
        raise SystemExit(f"Not a ZKTorch repository root: {root}")
    if not config.is_file():
        raise SystemExit(
            f"Missing sf8 config: {config}\n"
            "Run scripts/install_zktorch_experiment.py first."
        )
    if not challenge.is_file() and not args.dry_run:
        raise SystemExit(
            f"Missing challenge: {challenge}\n"
            "Run scripts/generate_zktorch_challenge.py first."
        )

    cargo = shutil.which("cargo")
    if cargo is None:
        if args.dry_run:
            cargo = "cargo"
            print("[Warning] cargo was not found in PATH; dry-run will print the expected command.")
        else:
            raise SystemExit(
                "cargo was not found in PATH. Open a Rust-enabled Linux/WSL terminal or load the Rust environment first."
            )

    if args.run in {"cold", "both"} and cache.exists() and not args.allow_existing_cache:
        raise SystemExit(
            f"The sf8 layer cache already exists: {cache}\n"
            "This would not be a clean cold run. Use a clean ZKTorch clone, or pass "
            "--allow-existing-cache if the label is intentional."
        )

    if not args.skip_build:
        try:
            build_zktorch(root, cargo, args.dry_run)
        except subprocess.CalledProcessError as exc:
            raise SystemExit(f"ZKTorch release build failed with exit code {exc.returncode}") from exc

    labels = ["cold", "warm"] if args.run == "both" else [args.run]
    for label in labels:
        if label == "warm" and not cache.exists() and not args.dry_run:
            print(f"[Warning] Expected warm cache not found: {cache}")
        run_once(root, label, cargo, args.dry_run)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
