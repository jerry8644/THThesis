"""Backward-compatible GELU entry point for generic activation LUT generation."""

import argparse
import json
import sys
from pathlib import Path

try:
    from formal.activation_spec import resolve_activation
    from formal.gen_activation_params import generate_lut, validate_lut
    from formal.zk_gelu_config import load_zk_gelu_config
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from formal.activation_spec import resolve_activation
    from formal.gen_activation_params import generate_lut, validate_lut
    from formal.zk_gelu_config import load_zk_gelu_config


def _resolve_legacy_gelu_name(cli_activation, config):
    name = (
        cli_activation
        or config.get("target_activation")
        or config.get("activation")
        or "tanh"
    )
    normalized = str(name).strip().lower()
    if normalized == "gelu":
        return "tanh"
    return normalized


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--activation", choices=["tanh", "erf"], default=None)
    args = parser.parse_args(argv)

    config = load_zk_gelu_config(args.config)
    activation_spec = resolve_activation(
        _resolve_legacy_gelu_name(args.activation, config),
        config,
    )
    if activation_spec.id not in {"gelu_erf", "gelu_tanh"}:
        raise ValueError(
            "gen_gelu_params.py only supports GELU compatibility aliases. "
            "Use gen_activation_params.py for SiLU."
        )

    lut = generate_lut(config, activation_spec)
    validate_lut(lut, config, activation_spec)

    output_path = Path(
        args.output
        or config.get("python_lut_path")
        or config.get("lut_path", "formal/table/new_gelu_lut_0.25.json")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(lut, output_file, indent=2)

    print(
        f"[Saved] {activation_spec.id} LUT: {output_path} "
        f"({len(lut)} rows)"
    )


if __name__ == "__main__":
    main()
