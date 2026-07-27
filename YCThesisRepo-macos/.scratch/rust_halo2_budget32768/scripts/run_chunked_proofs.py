#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run prover/verifier for chunked witness configs."
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to chunks_<N>/chunk_manifest.json.",
    )
    parser.add_argument(
        "--mode",
        choices=["prover", "verify", "both"],
        default="both",
        help="Run prover, verifier, or both.",
    )
    parser.add_argument(
        "--second-prover-run",
        action="store_true",
        help="Run each prover twice so generated/reused params records are both produced.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )
    return parser.parse_args()


def run_command(command: str, dry_run: bool) -> None:
    print(command)
    if not dry_run:
        subprocess.run(command, shell=True, check=True)


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for chunk in manifest["chunks"]:
        print(
            f"\n=== chunk {chunk['chunk_index']} "
            f"({chunk['sample_count']} samples) ==="
        )
        if args.mode in {"prover", "both"}:
            run_command(chunk["prover_command"], args.dry_run)
            if args.second_prover_run:
                run_command(chunk["prover_command"], args.dry_run)
        if args.mode in {"verify", "both"}:
            run_command(chunk["verifier_command"], args.dry_run)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
