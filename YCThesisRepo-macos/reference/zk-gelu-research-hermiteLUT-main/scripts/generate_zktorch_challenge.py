#!/usr/bin/env python3
"""Generate the powers-of-tau challenge required by the ZKTorch sf7/sf8 runs."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate challenge_0018 with snarkjs for a ZKTorch clone."
    )
    parser.add_argument("--zktorch-root", required=True, help="Path to the ZKTorch repository root.")
    parser.add_argument("--snarkjs", default="snarkjs", help="snarkjs executable name or path.")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> int:
    args = parse_args()
    zktorch_root = Path(args.zktorch_root).expanduser().resolve()
    if not (zktorch_root / "Cargo.toml").is_file():
        raise SystemExit(f"Not a ZKTorch repository root: {zktorch_root}")

    snarkjs = shutil.which(args.snarkjs)
    if snarkjs is None:
        raise SystemExit(
            "snarkjs was not found in PATH. Install Node.js, then run: npm install -g snarkjs"
        )

    output = zktorch_root / "challenge_0018"
    if output.exists():
        raise SystemExit(
            f"Refusing to overwrite existing file: {output}\n"
            "Move or rename it first if a new challenge is required."
        )

    free_gib = shutil.disk_usage(zktorch_root).free / (1024**3)
    print(f"Available disk space: {free_gib:.2f} GiB")
    print("Keep at least 1 GiB free for the challenge and intermediate ptau files.")

    work_dir = Path(tempfile.mkdtemp(prefix=".ptau_pow18_", dir=zktorch_root))
    first_ptau = work_dir / "pot18_0000.ptau"
    contributed_ptau = work_dir / "pot18_0001.ptau"

    run([snarkjs, "powersoftau", "new", "bn128", "18", str(first_ptau), "-v"])
    run(
        [
            snarkjs,
            "powersoftau",
            "contribute",
            str(first_ptau),
            str(contributed_ptau),
            "--name=zk-torch-gelu-wikitext2-sf8",
            "-v",
            "-e=zk-torch-gelu-wikitext2-sf8",
        ]
    )
    run([snarkjs, "powersoftau", "export", "challenge", str(contributed_ptau), str(output)])

    print(f"Generated: {output}")
    print(f"Size: {output.stat().st_size} bytes")
    print(f"SHA-256: {sha256(output)}")
    print(f"Intermediate files remain in: {work_dir}")
    print("They may be removed after challenge_0018 has been validated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
