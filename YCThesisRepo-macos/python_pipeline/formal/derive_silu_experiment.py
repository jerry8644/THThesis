#!/usr/bin/env python3
"""Derive the canonical SiLU fixed-point config from scan extrema."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

try:
    from .zk_activation_config import validate_activation_config
except ImportError:
    from zk_activation_config import validate_activation_config


CANONICAL_BUDGET = 32768
CANONICAL_LAYOUT = "packed4"


def normalize_path(path: str | Path) -> str:
    return str(path).replace("\\", "/")


def smallest_symmetric_power_of_two(
    minimum: float,
    maximum: float,
) -> int:
    values = (float(minimum), float(maximum))
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Observed extrema must be finite")
    if values[0] > values[1]:
        raise ValueError("Observed minimum must not exceed maximum")
    bound = max(abs(values[0]), abs(values[1]), 1.0)
    exponent = math.ceil(math.log2(bound))
    radius = 2**exponent
    # The LUT domain is [-R, R): its negative endpoint is included but the
    # positive endpoint is not. An observed value exactly equal to +R
    # therefore requires the next radius.
    if values[1] >= radius:
        radius *= 2
    return radius


def build_silu_config(
    scan: dict[str, Any],
    *,
    experiment_id: str,
    input_path: str | Path,
    experiment_dir: str | Path,
    source_scan_path: str | Path | None = None,
    budget: int = CANONICAL_BUDGET,
    sample_count: int | str | None = None,
) -> dict[str, Any]:
    try:
        minimum = float(scan["global_extrema"]["minimum"])
        maximum = float(scan["global_extrema"]["maximum"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "scan must contain numeric global_extrema.minimum and maximum"
        ) from error

    radius = smallest_symmetric_power_of_two(minimum, maximum)
    width = 2 * radius
    budget = int(budget)
    if budget <= 0 or budget & (budget - 1):
        raise ValueError("budget must be a positive power of two")
    scale_squared = budget**2
    if scale_squared % width:
        raise ValueError(
            "The selected domain does not yield an integral scale_in"
        )

    scale_in = scale_squared // width
    directory = Path(experiment_dir)
    artifact_path = lambda name: normalize_path(directory / name)
    selection = scan.get("selection", {})
    config = {
        "schema_version": "zk-activation-config-v1",
        "experiment_id": experiment_id,
        "activation": "silu",
        "target_activation": "silu",
        "approximation": "cubic_hermite",
        "budget": budget,
        "layout": CANONICAL_LAYOUT,
        "packed_slots": 4,
        "input_range": [-radius, radius],
        "domain_width": width,
        "scale_in": scale_in,
        "scale_step": budget,
        "scale_coeff": scale_squared,
        "bias": radius * scale_in,
        "step_size": budget / scale_in,
        "lut_path": artifact_path("lut.json"),
        "witness_path": artifact_path("witness.json"),
        "python_lut_path": artifact_path("lut.json"),
        "python_witness_path": artifact_path("witness.json"),
        "approximation_metadata_path": artifact_path(
            "approximation_metadata.json"
        ),
        "input_path": normalize_path(input_path),
        "expected_output_path": None,
        "sample_count": (
            sample_count
            if sample_count is not None
            else selection.get("flattened_count", "all")
        ),
        "source_scan_path": (
            normalize_path(source_scan_path)
            if source_scan_path is not None
            else None
        ),
        "source_selection": selection,
        "derivation": {
            "observed_global_extrema": {
                "minimum": minimum,
                "maximum": maximum,
            },
            "symmetric_radius": radius,
            "formulae": {
                "domain": "[-R, R], smallest power-of-two R containing extrema",
                "scale_in": "budget^2 / (2 * R)",
                "scale_step": "budget",
                "scale_coeff": "budget^2",
                "bias": "R * scale_in",
                "step_size": "scale_step / scale_in",
            },
        },
    }
    return validate_activation_config(config)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Turn a LLaMA pre-SiLU scan into the canonical budget-32768 "
            "packed4 experiment config."
        )
    )
    parser.add_argument("--scan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--input-path")
    parser.add_argument(
        "--budget",
        type=int,
        default=CANONICAL_BUDGET,
    )
    parser.add_argument("--sample-count", type=int)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    scan_path = Path(args.scan)
    output_path = Path(args.output)
    experiment_dir = output_path.parent
    input_path = args.input_path or experiment_dir / "input.npy"
    with scan_path.open("r", encoding="utf-8") as handle:
        scan = json.load(handle)
    config = build_silu_config(
        scan,
        experiment_id=args.experiment_id,
        input_path=input_path,
        experiment_dir=experiment_dir,
        source_scan_path=scan_path,
        budget=args.budget,
        sample_count=args.sample_count,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Derived SiLU config: {output_path}")
    print(
        f"Observed extrema: [{scan['global_extrema']['minimum']}, "
        f"{scan['global_extrema']['maximum']}]"
    )
    print(f"Shared evaluation domain: {config['input_range']}")
    print(f"Budget/layout: {config['budget']}/{config['layout']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
