#!/usr/bin/env python3
"""Build and validate paired model-evaluation input manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Iterable, Mapping


SCHEMA_VERSION = "paired-evaluation-manifest-v1"
DEFAULT_WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DEFAULT_LAMBADA_REVISION = "5953bd97664b64b95754f299b2309ecfbfbe81b9"
DEFAULT_PTB_REVISION = (
    "wojzaremba/lstm@76870253cfca069477f06b7056af87f98490b6eb"
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return sha256_bytes(encoded)


def normalize_text(text: object) -> str:
    return " ".join(str(text).strip().split())


def split_lambada_target(text: str) -> tuple[str, str]:
    try:
        prompt, target = text.rsplit(" ", 1)
    except ValueError as error:
        raise ValueError(
            "LAMBADA text must contain a prompt and final-word target"
        ) from error
    if not prompt or not target:
        raise ValueError(
            "LAMBADA text must contain a prompt and final-word target"
        )
    return prompt, target


def _finish_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    manifest["sample_count"] = len(manifest["samples"])
    manifest["samples_sha256"] = sha256_json(manifest["samples"])
    unsigned = dict(manifest)
    manifest["manifest_sha256"] = sha256_json(unsigned)
    return manifest


def build_wikitext_manifest(
    source_path: str | Path,
    *,
    dataset_revision: str = DEFAULT_WIKITEXT_REVISION,
) -> dict[str, Any]:
    source = Path(source_path)
    samples: list[dict[str, Any]] = []
    for source_line_index, raw_line in enumerate(
        source.read_text(encoding="utf-8").splitlines()
    ):
        text = raw_line.strip()
        if not text or (text.startswith("=") and text.endswith("=")):
            continue
        samples.append(
            {
                "manifest_index": len(samples),
                "sample_id": (
                    f"wikitext2-test-line-{source_line_index:06d}"
                ),
                "source_line_index": source_line_index,
                "text": text,
                "text_sha256": sha256_bytes(text.encode("utf-8")),
            }
        )
    return _finish_manifest(
        {
            "schema_version": SCHEMA_VERSION,
            "corpus_id": "wikitext2",
            "dataset": {
                "id": "Salesforce/wikitext",
                "configuration": "wikitext-2-raw-v1",
                "split": "test",
                "revision": dataset_revision,
                "source_path": source.as_posix(),
                "source_sha256": sha256_file(source),
                "selection_rule": (
                    "file order; strip outer whitespace; exclude empty "
                    "lines and lines that start and end with '='"
                ),
            },
            "max_length": 64,
            "truncation_side": "right",
            "samples": samples,
        }
    )


def build_lambada_manifest(
    rows: Iterable[Mapping[str, object]],
    *,
    max_samples: int = 1000,
    min_chars: int = 20,
    dataset_revision: str = DEFAULT_LAMBADA_REVISION,
    dataset_fingerprint: str | None = None,
) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    seen: set[str] = set()
    for source_row_index, row in enumerate(rows):
        text = normalize_text(row.get("text", ""))
        if len(text) < min_chars or text in seen:
            continue
        seen.add(text)
        prompt, target = split_lambada_target(text)
        samples.append(
            {
                "manifest_index": len(samples),
                "sample_id": (
                    f"lambada-validation-row-{source_row_index:06d}"
                ),
                "source_row_index": source_row_index,
                "domain": row.get("domain"),
                "text": text,
                "prompt": prompt,
                "target": target,
                "text_sha256": sha256_bytes(text.encode("utf-8")),
            }
        )
        if len(samples) >= max_samples:
            break
    if len(samples) != max_samples:
        raise ValueError(
            f"Expected {max_samples} LAMBADA samples, found {len(samples)}"
        )
    return _finish_manifest(
        {
            "schema_version": SCHEMA_VERSION,
            "corpus_id": "lambada1000",
            "dataset": {
                "id": "cimec/lambada",
                "configuration": "plain_text",
                "split": "validation",
                "revision": dataset_revision,
                "fingerprint": dataset_fingerprint,
                "selection_rule": (
                    "source order; normalize whitespace; minimum 20 "
                    "characters; remove duplicate normalized texts; first "
                    "1,000 usable rows"
                ),
            },
            "max_length": 64,
            "truncation_side": "right",
            "last_word_evaluation_truncation_side": "left",
            "samples": samples,
        }
    )


def build_ptb_manifest(
    source_path: str | Path,
    *,
    max_samples: int = 1000,
    selection_seed: int = 20260728,
    dataset_revision: str = DEFAULT_PTB_REVISION,
) -> dict[str, Any]:
    source = Path(source_path)
    candidates = []
    for source_line_index, raw_line in enumerate(
        source.read_text(encoding="utf-8").splitlines()
    ):
        text = normalize_text(raw_line)
        if text:
            candidates.append((source_line_index, text))
    if len(candidates) < max_samples:
        raise ValueError(
            f"Expected at least {max_samples} PTB rows, found {len(candidates)}"
        )
    order = list(range(len(candidates)))
    random.Random(selection_seed).shuffle(order)
    selected = order[:max_samples]
    samples = []
    for selection_index, candidate_index in enumerate(selected):
        source_line_index, text = candidates[candidate_index]
        samples.append(
            {
                "manifest_index": selection_index,
                "sample_id": f"ptb-test-line-{source_line_index:06d}",
                "source_line_index": source_line_index,
                "selection_index": selection_index,
                "text": text,
                "text_sha256": sha256_bytes(text.encode("utf-8")),
            }
        )
    return _finish_manifest(
        {
            "schema_version": SCHEMA_VERSION,
            "corpus_id": f"ptb{max_samples}",
            "dataset": {
                "id": "Penn Treebank preprocessed test split",
                "source_repository": "wojzaremba/lstm",
                "split": "test",
                "revision": dataset_revision,
                "source_path": source.as_posix(),
                "source_sha256": sha256_file(source),
                "selection_seed": selection_seed,
                "selection_rule": (
                    "normalize whitespace; exclude empty rows; seeded "
                    "permutation without replacement; first "
                    f"{max_samples:,}"
                ),
            },
            "max_length": 64,
            "truncation_side": "right",
            "samples": samples,
        }
    )


def validate_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported manifest schema_version")
    samples = manifest.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("manifest samples must be a non-empty list")
    if int(manifest.get("sample_count", -1)) != len(samples):
        raise ValueError("sample_count does not match samples")

    seen: set[str] = set()
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f"sample {index} must be a JSON object")
        if int(sample.get("manifest_index", -1)) != index:
            raise ValueError(f"sample {index} has the wrong manifest_index")
        sample_id = sample.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"sample {index} has an invalid sample_id")
        if sample_id in seen:
            raise ValueError(f"duplicate sample_id: {sample_id}")
        seen.add(sample_id)
        text = sample.get("text")
        if not isinstance(text, str) or not text:
            raise ValueError(f"sample {index} has invalid text")
        expected_text_hash = sha256_bytes(text.encode("utf-8"))
        if sample.get("text_sha256") != expected_text_hash:
            raise ValueError(f"sample {index} text_sha256 mismatch")
        if manifest.get("corpus_id") == "lambada1000":
            prompt, target = split_lambada_target(text)
            if sample.get("prompt") != prompt or sample.get("target") != target:
                raise ValueError(
                    f"sample {index} LAMBADA prompt/target mismatch"
                )

    if manifest.get("samples_sha256") != sha256_json(samples):
        raise ValueError("samples_sha256 mismatch")
    unsigned = dict(manifest)
    observed_manifest_hash = unsigned.pop("manifest_sha256", None)
    if observed_manifest_hash != sha256_json(unsigned):
        raise ValueError("manifest_sha256 mismatch")
    return manifest


def load_manifest(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        manifest = json.load(handle)
    return validate_manifest(manifest)


def write_manifest(path: str | Path, manifest: dict[str, Any]) -> None:
    validate_manifest(manifest)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build or validate paired model-evaluation manifests."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    wikitext = commands.add_parser("build-wikitext")
    wikitext.add_argument("--source", required=True)
    wikitext.add_argument("--output", required=True)
    wikitext.add_argument(
        "--dataset-revision",
        default=DEFAULT_WIKITEXT_REVISION,
    )

    lambada = commands.add_parser("build-lambada")
    lambada.add_argument("--output", required=True)
    lambada.add_argument("--dataset", default="cimec/lambada")
    lambada.add_argument("--dataset-name", default="plain_text")
    lambada.add_argument("--split", default="validation")
    lambada.add_argument(
        "--dataset-revision",
        default=DEFAULT_LAMBADA_REVISION,
    )
    lambada.add_argument("--max-samples", type=int, default=1000)
    lambada.add_argument("--min-chars", type=int, default=20)

    ptb = commands.add_parser("build-ptb")
    ptb.add_argument("--source", required=True)
    ptb.add_argument("--max-samples", type=int, default=1000)
    ptb.add_argument("--selection-seed", type=int, default=20260728)
    ptb.add_argument("--dataset-revision", default=DEFAULT_PTB_REVISION)
    ptb.add_argument("--output", required=True)

    validate = commands.add_parser("validate")
    validate.add_argument("--manifest", required=True)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "build-wikitext":
        manifest = build_wikitext_manifest(
            args.source,
            dataset_revision=args.dataset_revision,
        )
        write_manifest(args.output, manifest)
    elif args.command == "build-lambada":
        from datasets import load_dataset

        rows = load_dataset(
            args.dataset,
            args.dataset_name,
            split=args.split,
            revision=args.dataset_revision,
        )
        manifest = build_lambada_manifest(
            rows,
            max_samples=args.max_samples,
            min_chars=args.min_chars,
            dataset_revision=args.dataset_revision,
            dataset_fingerprint=getattr(rows, "_fingerprint", None),
        )
        write_manifest(args.output, manifest)
    elif args.command == "build-ptb":
        manifest = build_ptb_manifest(
            args.source,
            max_samples=args.max_samples,
            selection_seed=args.selection_seed,
            dataset_revision=args.dataset_revision,
        )
        write_manifest(args.output, manifest)
    else:
        manifest = load_manifest(args.manifest)

    print(
        json.dumps(
            {
                "corpus_id": manifest["corpus_id"],
                "sample_count": manifest["sample_count"],
                "manifest_sha256": manifest["manifest_sha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
