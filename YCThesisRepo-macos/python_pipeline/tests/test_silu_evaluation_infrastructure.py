from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from python_pipeline.formal.run_silu_proof_matrix import run_matrix
from python_pipeline.formal.scan_llama_silu_evaluation_domain import (
    _aggregate_scan,
)


class DomainCoverageTests(unittest.TestCase):
    def test_aggregate_reports_value_counts_and_affected_inputs(self):
        records = [
            {
                "layers": [
                    {
                        "scan_input_index": 0,
                        "corpus_id": "fixture",
                        "protocol": "primary_right_truncated",
                        "manifest_index": 0,
                        "sample_id": "sample-0",
                        "layer_index": 0,
                        "minimum": -2.0,
                        "maximum": 5.0,
                        "value_count": 10,
                        "in_domain_value_count": 8,
                        "out_of_domain_value_count": 2,
                        "tensor_shape": [1, 10],
                    }
                ]
            }
        ]
        metadata = {
            "scan_identity": "fixture-scan",
            "model": {"layer_count": 1},
            "manifests": [],
        }

        summary = _aggregate_scan(
            records,
            metadata=metadata,
            existing_domain=[-4.0, 4.0],
        )

        coverage = summary["coverage"]
        self.assertEqual(coverage["total_value_count"], 10)
        self.assertEqual(coverage["in_domain_value_count"], 8)
        self.assertEqual(coverage["out_of_domain_value_count"], 2)
        self.assertEqual(coverage["coverage_ratio"], 0.8)
        self.assertEqual(coverage["affected_scan_input_count"], 1)
        self.assertEqual(coverage["affected_layer_record_count"], 1)
        self.assertTrue(coverage["final_domain_covered"])


class ProofConstantRestorationTests(unittest.TestCase):
    def test_final_constants_are_restored_when_proof_run_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            family_path = root / "family.json"
            family_path.write_text(
                json.dumps(
                    {
                        "experiments": [
                            {
                                "config_path": "final/config.json",
                                "experiment_dir": "final",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            calls = []

            def remember(command, **_kwargs):
                calls.append(command)
                return {}

            with (
                mock.patch(
                    "python_pipeline.formal.run_silu_proof_matrix."
                    "_run_matrix_once",
                    side_effect=RuntimeError("proof failed"),
                ),
                mock.patch(
                    "python_pipeline.formal.run_silu_proof_matrix."
                    "_run_logged",
                    side_effect=remember,
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "proof failed"):
                    run_matrix(
                        family_path,
                        root / "matrix.json",
                        project_root=root,
                        cargo="cargo",
                    )

            self.assertEqual(len(calls), 1)
            self.assertTrue(
                any(
                    argument.endswith("final/config.json")
                    for argument in calls[0]
                )
            )


if __name__ == "__main__":
    unittest.main()
