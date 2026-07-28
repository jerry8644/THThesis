#!/usr/bin/env python3
import argparse
import re
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python_pipeline.formal.zk_activation_config import (  # noqa: E402
    load_zk_activation_config,
)


CONSTANT_PATTERNS = {
    "scale_in": r"pub const SCALE_IN: u64 = \d+;",
    "scale_step": r"pub const SCALE_STEP: u64 = \d+;",
    "bias": r"pub const BIAS: u64 = \d+;",
    "scale_coeff": r"pub const SCALE_COEFF: u64 = \d+;",
}

CONSTANT_NAMES = {
    "scale_in": "SCALE_IN",
    "scale_step": "SCALE_STEP",
    "bias": "BIAS",
    "scale_coeff": "SCALE_COEFF",
}


def replace_constant(content, config_key, value):
    const_name = CONSTANT_NAMES[config_key]
    pattern = CONSTANT_PATTERNS[config_key]
    replacement = f"pub const {const_name}: u64 = {int(value)};"
    content, count = re.subn(pattern, replacement, content, count=1)
    if count != 1:
        raise RuntimeError(f"failed to update {const_name}; pattern not found or duplicated")
    return content


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Validate a canonical activation config and synchronize the compiled "
            "activation/Hermite circuit constants."
        )
    )
    parser.add_argument("config", help="Path to the canonical activation config")
    parser.add_argument(
        "--lib",
        default="src/lib.rs",
        help="Path to Rust lib.rs. Default: src/lib.rs",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only check whether constants already match config; do not write files.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    lib_path = Path(args.lib)

    if not config_path.is_file():
        raise SystemExit(f"config not found: {config_path}")
    if not lib_path.is_file():
        raise SystemExit(f"lib.rs not found: {lib_path}")

    try:
        config = load_zk_activation_config(config_path)
        if config["target_activation"] not in {"silu", "gelu_erf"}:
            raise ValueError(
                "constant synchronization requires target_activation "
                "silu or gelu_erf"
            )
        if config["budget"] not in {512, 8192, 32768}:
            raise ValueError(
                "budget must be one of the evaluation budgets: "
                "512, 8192, 32768"
            )
        if config["layout"] != "packed4":
            raise ValueError("layout must be packed4")
    except ValueError as error:
        raise SystemExit(f"invalid activation config: {error}") from error
    original = lib_path.read_text(encoding="utf-8")
    updated = original

    for key in CONSTANT_NAMES:
        if key not in config:
            raise SystemExit(f"missing config key: {key}")
        updated = replace_constant(updated, key, config[key])

    if args.check:
        if updated == original:
            print("Rust constants already match config.")
            return
        raise SystemExit("Rust constants do not match config.")

    if updated != original:
        lib_path.write_text(updated, encoding="utf-8")
        print(f"Updated constants in {lib_path}")
    else:
        print(f"No changes needed in {lib_path}")

    print(f"SCALE_IN:    {int(config['scale_in'])}")
    print(f"SCALE_STEP:  {int(config['scale_step'])}")
    print(f"BIAS:        {int(config['bias'])}")
    print(f"SCALE_COEFF: {int(config['scale_coeff'])}")


if __name__ == "__main__":
    main()
