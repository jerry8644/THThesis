#!/usr/bin/env python3
"""Exact comparison of accepted and candidate model-evaluation results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from .model_evaluation_results import load_records, sha256_json, write_json
except ImportError:
    from model_evaluation_results import load_records, sha256_json, write_json


SCHEMA_VERSION = "research-result-invariance-v1"
REFERENCE_SCHEMA_VERSION = "accepted-research-reference-v1"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_EXECUTION_COST_KEYS = {
    "execution",
    "runtime_seconds",
    "primary_runtime_seconds",
    "lambada_task_runtime_seconds",
    "wall_time_seconds",
    "setup_and_warmup_seconds",
    "peak_rss",
    "peak_rss_unit",
    "peak_rss_bytes",
    "peak_memory_measurement",
}
_DERIVED_STORAGE_KEYS = {
    "record_sha256",
    "layer_boundaries_ref",
}


def validate_candidate_output(
    accepted_reference: str | Path,
    candidate_output: str | Path,
) -> None:
    """Reject candidate storage that overlaps the accepted reference."""

    reference = Path(accepted_reference).resolve()
    candidate = Path(candidate_output).resolve()
    if (
        candidate == reference
        or reference in candidate.parents
        or candidate in reference.parents
    ):
        raise ValueError(
            "candidate output must be separate from the accepted reference"
        )


def normalize_research_data(value: Any) -> Any:
    """Remove only execution-cost and derived-storage fields."""

    if isinstance(value, dict):
        return {
            key: normalize_research_data(child)
            for key, child in value.items()
            if key not in _EXECUTION_COST_KEYS
            and key not in _DERIVED_STORAGE_KEYS
        }
    if isinstance(value, list):
        return [normalize_research_data(child) for child in value]
    return value


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"required result file is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _raw_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"required result file is missing: {path}")
    records = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(
                f"expected a JSON object at {path}:{line_number}"
            )
        records.append(value)
    return records


def _load_result(root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    metadata = _read_json(root / "run_metadata.json")
    experiment_sha256 = metadata.get("experiment_sha256")
    if not isinstance(experiment_sha256, str):
        raise ValueError("run metadata has no experiment_sha256")
    raw = _raw_records(root / "samples.jsonl")
    samples = [
        {
            key: record[key]
            for key in ("manifest_index", "sample_id", "text_sha256")
        }
        for record in raw
    ]
    records = load_records(
        root / "samples.jsonl",
        experiment_sha256=experiment_sha256,
        samples=samples,
        layer_metric_root=root,
    )
    summary = _read_json(root / "summary.json")
    return summary, records


def research_result_digest(result_dir: str | Path) -> str:
    """Hash only Research Result Data from one corpus result."""

    summary, records = _load_result(Path(result_dir))
    return sha256_json(
        {
            "samples": normalize_research_data(records),
            "summary": normalize_research_data(summary),
        }
    )


def load_accepted_reference(
    manifest_path: str | Path,
    corpus_id: str,
) -> dict[str, Any]:
    """Resolve and verify one immutable accepted corpus reference."""

    manifest = _read_json(Path(manifest_path))
    if manifest.get("schema_version") != REFERENCE_SCHEMA_VERSION:
        raise ValueError("unsupported accepted reference schema_version")
    corpora = manifest.get("corpora")
    if not isinstance(corpora, dict) or corpus_id not in corpora:
        raise ValueError(
            f"accepted reference does not contain corpus {corpus_id}"
        )
    entry = corpora[corpus_id]
    if not isinstance(entry, dict):
        raise ValueError("accepted reference corpus entry must be an object")
    root_value = Path(str(manifest.get("root", "")))
    reference_root = (
        root_value
        if root_value.is_absolute()
        else PROJECT_ROOT / root_value
    )
    result_dir = (
        reference_root / str(entry.get("relative_path", corpus_id))
    ).resolve()
    expected_digest = entry.get("research_sha256")
    observed_digest = research_result_digest(result_dir)
    if expected_digest != observed_digest:
        raise ValueError(
            f"accepted reference integrity mismatch for {corpus_id}: "
            f"expected {expected_digest}, observed {observed_digest}"
        )
    _summary, records = _load_result(result_dir)
    if int(entry.get("sample_count", -1)) != len(records):
        raise ValueError(
            f"accepted reference sample count mismatch for {corpus_id}"
        )
    return {
        "reference_id": manifest.get("reference_id"),
        "corpus_id": corpus_id,
        "result_dir": result_dir,
        "research_sha256": observed_digest,
        "sample_count": len(records),
    }


def _first_mismatch(
    reference: Any,
    candidate: Any,
    *,
    path: str,
) -> dict[str, Any] | None:
    if type(reference) is not type(candidate):
        return {
            "path": path,
            "reference": reference,
            "candidate": candidate,
            "reason": "type mismatch",
        }
    if isinstance(reference, dict):
        reference_keys = set(reference)
        candidate_keys = set(candidate)
        if reference_keys != candidate_keys:
            return {
                "path": path,
                "reference": sorted(reference_keys),
                "candidate": sorted(candidate_keys),
                "reason": "key mismatch",
            }
        for key in reference:
            mismatch = _first_mismatch(
                reference[key],
                candidate[key],
                path=f"{path}.{key}",
            )
            if mismatch is not None:
                return mismatch
        return None
    if isinstance(reference, list):
        if len(reference) != len(candidate):
            return {
                "path": path,
                "reference": len(reference),
                "candidate": len(candidate),
                "reason": "length mismatch",
            }
        for index, (left, right) in enumerate(
            zip(reference, candidate)
        ):
            mismatch = _first_mismatch(
                left,
                right,
                path=f"{path}[{index}]",
            )
            if mismatch is not None:
                return mismatch
        return None
    if reference != candidate:
        return {
            "path": path,
            "reference": reference,
            "candidate": candidate,
            "reason": "value mismatch",
        }
    return None


def compare_result_directories(
    accepted_reference: str | Path,
    candidate_output: str | Path,
) -> dict[str, Any]:
    """Compare all stored Research Result Data exactly."""

    reference_root = Path(accepted_reference)
    candidate_root = Path(candidate_output)
    validate_candidate_output(reference_root, candidate_root)
    reference_summary, reference_records = _load_result(reference_root)
    candidate_summary, candidate_records = _load_result(candidate_root)
    normalized_reference_records = normalize_research_data(
        reference_records
    )
    normalized_candidate_records = normalize_research_data(
        candidate_records
    )
    mismatch = _first_mismatch(
        normalized_reference_records,
        normalized_candidate_records,
        path="samples",
    )
    normalized_reference_summary = normalize_research_data(
        reference_summary
    )
    normalized_candidate_summary = normalize_research_data(
        candidate_summary
    )
    if mismatch is None:
        mismatch = _first_mismatch(
            normalized_reference_summary,
            normalized_candidate_summary,
            path="summary",
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "passed": mismatch is None,
        "sample_count": len(reference_records),
        "reference_research_sha256": sha256_json(
            {
                "samples": normalized_reference_records,
                "summary": normalized_reference_summary,
            }
        ),
        "candidate_research_sha256": sha256_json(
            {
                "samples": normalized_candidate_records,
                "summary": normalized_candidate_summary,
            }
        ),
        "mismatch": mismatch,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare candidate Research Result Data exactly."
    )
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    report = compare_result_directories(args.reference, args.candidate)
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
