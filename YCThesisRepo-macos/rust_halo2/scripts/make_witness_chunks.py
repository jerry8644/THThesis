#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split an experiment witness.json into chunked witness/config folders."
    )
    parser.add_argument(
        "--experiment",
        default="experiments/gelu_step_0_25_scale_2_14_coeff_2_24_n_all",
        help="Experiment directory relative to the zk_wsl_project root.",
    )
    parser.add_argument(
        "--chunk-counts",
        nargs="+",
        type=int,
        default=[2, 4, 8],
        help="Chunk counts to generate, e.g. --chunk-counts 2 4 8.",
    )
    parser.add_argument(
        "--output-subdir",
        default="chunks",
        help="Subdirectory under the experiment directory for chunked outputs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing chunk witness/config files.",
    )
    return parser.parse_args()


def write_json(path: Path, data: Any, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass --overwrite to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def split_bounds(total: int, chunks: int) -> list[tuple[int, int]]:
    base = total // chunks
    remainder = total % chunks
    bounds = []
    start = 0
    for i in range(chunks):
        size = base + (1 if i < remainder else 0)
        end = start + size
        bounds.append((start, end))
        start = end
    return bounds


def main() -> int:
    args = parse_args()
    experiment_dir = Path(args.experiment)
    config_path = experiment_dir / "config.wsl.json"
    if not config_path.exists():
        raise FileNotFoundError(config_path)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    witness_path = Path(config["witness_path"])
    if not witness_path.exists():
        witness_path = experiment_dir / "witness.json"
    witness = json.loads(witness_path.read_text(encoding="utf-8"))

    output_root = experiment_dir / args.output_subdir
    manifests = []

    for chunk_count in args.chunk_counts:
        if chunk_count <= 0:
            raise ValueError(f"chunk_count must be positive: {chunk_count}")

        chunk_root = output_root / f"chunks_{chunk_count}"
        bounds = split_bounds(len(witness), chunk_count)
        chunk_entries = []

        for chunk_idx, (start, end) in enumerate(bounds):
            chunk_dir = chunk_root / f"chunk_{chunk_idx:03d}"
            chunk_witness = witness[start:end]
            chunk_config = dict(config)
            chunk_config["witness_path"] = (chunk_dir / "witness.json").as_posix()
            chunk_config["python_witness_path"] = chunk_config["witness_path"]
            chunk_config["sample_count"] = str(len(chunk_witness))
            chunk_config["experiment_id"] = (
                f"{config.get('experiment_id', experiment_dir.name)}"
                f"_chunks_{chunk_count}_chunk_{chunk_idx:03d}"
            )
            chunk_config["chunk_count"] = chunk_count
            chunk_config["chunk_index"] = chunk_idx
            chunk_config["chunk_start"] = start
            chunk_config["chunk_end"] = end

            write_json(chunk_dir / "witness.json", chunk_witness, args.overwrite)
            write_json(chunk_dir / "config.wsl.json", chunk_config, args.overwrite)

            chunk_entries.append(
                {
                    "chunk_index": chunk_idx,
                    "start": start,
                    "end": end,
                    "sample_count": len(chunk_witness),
                    "chunk_dir": chunk_dir.as_posix(),
                    "config_path": (chunk_dir / "config.wsl.json").as_posix(),
                    "proof_dir": (chunk_dir / "proof").as_posix(),
                    "prover_command": (
                        "cargo run --release --bin production_prover -- "
                        f"{(chunk_dir / 'config.wsl.json').as_posix()} "
                        f"{(chunk_dir / 'proof').as_posix()}"
                    ),
                    "verifier_command": (
                        "cargo run --release --bin production_verify -- "
                        f"{(chunk_dir / 'config.wsl.json').as_posix()} "
                        f"{(chunk_dir / 'proof').as_posix()}"
                    ),
                }
            )

        manifest = {
            "source_experiment": experiment_dir.as_posix(),
            "source_config": config_path.as_posix(),
            "source_witness": Path(config["witness_path"]).as_posix(),
            "total_witness_count": len(witness),
            "chunk_count": chunk_count,
            "chunk_size_floor": len(witness) // chunk_count,
            "chunk_size_ceil": math.ceil(len(witness) / chunk_count),
            "chunks": chunk_entries,
        }
        write_json(chunk_root / "chunk_manifest.json", manifest, args.overwrite)
        manifests.append(
            {
                "chunk_count": chunk_count,
                "manifest_path": (chunk_root / "chunk_manifest.json").as_posix(),
                "chunk_root": chunk_root.as_posix(),
            }
        )

    top_manifest = {
        "source_experiment": experiment_dir.as_posix(),
        "output_root": output_root.as_posix(),
        "total_witness_count": len(witness),
        "chunk_sets": manifests,
    }
    write_json(output_root / "chunking_manifest.json", top_manifest, args.overwrite)

    print(f"Generated chunk configs under {output_root}")
    for item in manifests:
        print(f"  chunks_{item['chunk_count']}: {item['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
