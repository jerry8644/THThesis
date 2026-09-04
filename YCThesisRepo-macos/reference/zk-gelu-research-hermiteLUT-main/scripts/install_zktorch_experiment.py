#!/usr/bin/env python3
"""Install the bundled WikiText-2 GELU experiment into a ZKTorch clone."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


KSTRING_VERSION = "2.0.2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy the handover's ZKTorch experiment bundle into a ZKTorch repository."
    )
    parser.add_argument("--zktorch-root", required=True, help="Path to the ZKTorch repository root.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing bundle files.")
    parser.add_argument(
        "--skip-dependency-pin",
        action="store_true",
        help="Do not pin the Rust dependency version used by the original experiment.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    handover_root = Path(__file__).resolve().parents[1]
    bundle_root = handover_root / "zktorch_experiment" / "bundle"
    target_root = Path(args.zktorch_root).expanduser().resolve()

    if not (target_root / "Cargo.toml").is_file():
        raise SystemExit(f"Not a ZKTorch repository root: {target_root}")

    copied = 0
    for source in sorted(path for path in bundle_root.rglob("*") if path.is_file()):
        relative = source.relative_to(bundle_root)
        target = target_root / relative
        if target.exists() and not args.overwrite:
            raise SystemExit(
                f"Target already exists: {target}. Re-run with --overwrite to replace bundle files."
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied += 1

    print(f"Installed {copied} files into: {target_root}")

    if not args.skip_dependency_pin:
        print(f"Pinning kstring to the verified version {KSTRING_VERSION}...")
        try:
            subprocess.run(
                ["cargo", "update", "-p", "kstring", "--precise", KSTRING_VERSION],
                cwd=target_root,
                check=True,
            )
        except FileNotFoundError as exc:
            raise SystemExit(
                "cargo was not found. Run this installer in the Linux/WSL environment "
                "where ZKTorch will be built."
            ) from exc
        except subprocess.CalledProcessError as exc:
            raise SystemExit("Failed to pin the ZKTorch Rust dependencies.") from exc

    print("Next: provide challenge_0018, then run the sf8 cold/warm runner.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
