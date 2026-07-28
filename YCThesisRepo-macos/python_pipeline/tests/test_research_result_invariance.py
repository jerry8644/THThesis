from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from python_pipeline.formal.evaluation_metrics import (
    BOUNDARY_NAMES,
    LAYER_BOUNDARY_NAMES,
    empty_error_state,
)
from python_pipeline.formal.model_evaluation_results import finish_record
from python_pipeline.formal.research_result_invariance import (
    compare_result_directories,
    load_accepted_reference,
    research_result_digest,
    validate_candidate_output,
)


def _record(*, runtime: float, sum_abs: float) -> dict:
    boundary = empty_error_state()
    boundary["count"] = 1
    boundary["sum_abs"] = sum_abs
    boundary["sum_squared_error"] = sum_abs**2
    boundary["sum_reference_squared"] = 1.0
    boundary["sum_candidate_squared"] = 1.0
    boundary["sum_cross_product"] = 1.0
    layer = {
        name: dict(boundary, histogram=list(boundary["histogram"]))
        for name in LAYER_BOUNDARY_NAMES
    }
    aggregate_boundary = dict(
        boundary,
        sum_abs=0.25,
        sum_squared_error=0.25**2,
        histogram=list(boundary["histogram"]),
    )
    arm_boundaries = {
        name: dict(
            aggregate_boundary,
            histogram=list(aggregate_boundary["histogram"]),
        )
        for name in BOUNDARY_NAMES
    }
    record = {
        "schema_version": "silu-swiglu-sample-v2",
        "experiment_sha256": "research-identity",
        "identity": {"corpus_id": "fixture"},
        "manifest_index": 0,
        "sample_id": "fixture-0",
        "text_sha256": "text",
        "input_ids": [1, 2],
        "input_ids_sha256": "tokens",
        "token_count": 2,
        "patched_layers": [0],
        "baseline": {
            "loss_sum": 1.0,
            "label_count": 1,
            "last_token_top1": 2,
            "runtime_seconds": runtime,
            "peak_rss_bytes": 100,
        },
        "arms": {
            "512": {
                "config_sha256": "config",
                "lut_sha256": "lut",
                "loss_sum": 1.01,
                "label_count": 1,
                "runtime_seconds": runtime,
                "peak_rss_bytes": 200,
                "boundaries": arm_boundaries,
                "layer_boundaries": {"0": layer},
                "last_token_top1_match": True,
            }
        },
        "lambada_task": None,
    }
    return finish_record(record)


def _write_result(
    root: Path,
    *,
    runtime: float,
    sum_abs: float,
) -> None:
    root.mkdir(parents=True)
    metadata = {
        "schema_version": "silu-swiglu-run-v1",
        "experiment_sha256": "research-identity",
        "identity": {"corpus_id": "fixture"},
        "corpus_id": "fixture",
    }
    (root / "run_metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )
    record = _record(runtime=runtime, sum_abs=sum_abs)
    (root / "samples.jsonl").write_text(
        json.dumps(record) + "\n",
        encoding="utf-8",
    )
    summary = {
        "schema_version": "silu-swiglu-summary-v3",
        "experiment_sha256": "research-identity",
        "sample_count": 1,
        "baseline": {
            "token_weighted_nll": 1.0,
            "runtime_seconds": runtime,
            "peak_rss_bytes": 100,
        },
        "arms": {"512": {"token_weighted_nll": 1.01}},
        "execution": {
            "wall_time_seconds": runtime,
            "peak_rss": 300,
            "peak_rss_unit": "bytes",
        },
    }
    (root / "summary.json").write_text(
        json.dumps(summary),
        encoding="utf-8",
    )


class ResearchResultInvarianceTests(unittest.TestCase):
    def test_execution_cost_changes_do_not_change_research_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference"
            candidate = root / "candidate"
            _write_result(reference, runtime=10.0, sum_abs=0.25)
            _write_result(candidate, runtime=4.0, sum_abs=0.25)

            report = compare_result_directories(reference, candidate)

            self.assertTrue(report["passed"])
            self.assertEqual(report["mismatch"], None)
            self.assertEqual(report["sample_count"], 1)

    def test_first_research_metric_mismatch_reports_precise_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference"
            candidate = root / "candidate"
            _write_result(reference, runtime=10.0, sum_abs=0.25)
            _write_result(candidate, runtime=4.0, sum_abs=0.5)

            report = compare_result_directories(reference, candidate)

            self.assertFalse(report["passed"])
            self.assertEqual(
                report["mismatch"]["path"],
                (
                    "samples[0].arms.512.layer_boundaries.0."
                    "silu_local.sum_abs"
                ),
            )
            self.assertEqual(report["mismatch"]["reference"], 0.25)
            self.assertEqual(report["mismatch"]["candidate"], 0.5)

    def test_candidate_cannot_be_reference_or_its_descendant(self):
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "accepted"
            reference.mkdir()

            with self.assertRaisesRegex(
                ValueError,
                "separate from the accepted reference",
            ):
                validate_candidate_output(reference, reference / "candidate")

    def test_accepted_reference_manifest_detects_research_data_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "accepted" / "fixture"
            _write_result(reference, runtime=10.0, sum_abs=0.25)
            manifest = root / "accepted-reference.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": "accepted-research-reference-v1",
                        "reference_id": "fixture-v1",
                        "root": (root / "accepted").as_posix(),
                        "corpora": {
                            "fixture": {
                                "relative_path": "fixture",
                                "research_sha256": research_result_digest(
                                    reference
                                ),
                                "sample_count": 1,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            accepted = load_accepted_reference(manifest, "fixture")
            self.assertEqual(accepted["result_dir"], reference.resolve())

            _write_result(
                root / "changed",
                runtime=10.0,
                sum_abs=0.5,
            )
            (reference / "samples.jsonl").write_bytes(
                (root / "changed" / "samples.jsonl").read_bytes()
            )
            with self.assertRaisesRegex(ValueError, "integrity mismatch"):
                load_accepted_reference(manifest, "fixture")


if __name__ == "__main__":
    unittest.main()
