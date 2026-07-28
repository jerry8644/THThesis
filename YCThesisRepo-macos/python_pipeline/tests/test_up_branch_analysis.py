from __future__ import annotations

import unittest
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from python_pipeline.formal.capture_llama_up_branch import (
    _identity_rebind_is_safe,
    _legacy_metadata_matches_identity,
    _recover_rebind_transaction,
    _rebind_completed_signed_records,
    _upgrade_legacy_signed_records,
    capture_implementation_identity,
)
from python_pipeline.formal.matched_study_protocol import (
    canonical_json_bytes,
)
from python_pipeline.formal.hermite_batch_evaluator import (
    native_evaluator_runtime_identity,
)
from python_pipeline.formal.up_branch_analysis import (
    analyze_up_branch,
    run_up_branch_analysis,
)


class UpBranchAnalysisTests(unittest.TestCase):
    def test_capture_rebind_rejects_measured_input_changes(self):
        identity = {
            "schema_version": "v2",
            "protocol_sha256": "old",
            "metric_schema_version": "metric-v1",
            "manifest_sha256": "manifest",
            "model": {"revision": "model-a"},
            "evaluators": [{"budget": 512, "lut_sha256": "lut-a"}],
            "runtime": {"sha256": "runtime-a"},
            "values_per_layer_per_sample": 256,
            "sampling": "deterministic",
        }
        bookkeeping_only = {
            **identity,
            "schema_version": "v3",
            "protocol_sha256": "new",
            "metric_schema_version": "metric-v2",
        }
        changed_model = {
            **bookkeeping_only,
            "model": {"revision": "model-b"},
        }
        changed_lut = {
            **bookkeeping_only,
            "evaluators": [{"budget": 512, "lut_sha256": "lut-b"}],
        }
        changed_sampling = {
            **bookkeeping_only,
            "values_per_layer_per_sample": 128,
        }
        changed_runtime = {
            **bookkeeping_only,
            "runtime": {"sha256": "runtime-b"},
        }

        self.assertTrue(
            _identity_rebind_is_safe(identity, bookkeeping_only)
        )
        self.assertFalse(
            _identity_rebind_is_safe(identity, changed_model)
        )
        self.assertFalse(_identity_rebind_is_safe(identity, changed_lut))
        self.assertFalse(
            _identity_rebind_is_safe(identity, changed_sampling)
        )
        self.assertFalse(
            _identity_rebind_is_safe(identity, changed_runtime)
        )
        self.assertFalse(
            _identity_rebind_is_safe(
                identity,
                {
                    **bookkeeping_only,
                    "capture_implementation": {"sha256": "different"},
                },
            )
        )

    def test_signed_capture_rebind_recovers_after_rows_are_promoted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics_path = root / "signed_activation_metrics.jsonl"
            identity_path = root / "capture_run_identity.json"
            transaction_path = root / "capture_rebind_transaction.json"
            old_identity = {"protocol_sha256": "old"}
            new_identity = {"protocol_sha256": "new"}
            identity_path.write_bytes(canonical_json_bytes(old_identity))
            old_identity_sha256 = hashlib.sha256(
                identity_path.read_bytes()
            ).hexdigest()
            new_identity_sha256 = hashlib.sha256(
                canonical_json_bytes(new_identity)
            ).hexdigest()
            row = {
                "schema_version": "llama-signed-activation-sample-v2",
                "capture_run_identity_sha256": old_identity_sha256,
                "sample_id": "sample",
            }
            row["record_sha256"] = hashlib.sha256(
                canonical_json_bytes(row)
            ).hexdigest()
            metrics_path.write_bytes(canonical_json_bytes(row))

            _rebind_completed_signed_records(
                metrics_path,
                [row],
                old_identity_sha256=old_identity_sha256,
                new_identity_sha256=new_identity_sha256,
                transaction_path=transaction_path,
                old_identity=old_identity,
                new_identity=new_identity,
            )

            self.assertTrue(transaction_path.is_file())
            self.assertEqual(
                hashlib.sha256(identity_path.read_bytes()).hexdigest(),
                old_identity_sha256,
            )
            self.assertTrue(
                _recover_rebind_transaction(
                    transaction_path,
                    metrics_path,
                    identity_path,
                    new_identity,
                    new_identity_sha256,
                )
            )
            self.assertEqual(
                hashlib.sha256(identity_path.read_bytes()).hexdigest(),
                new_identity_sha256,
            )

    def test_legacy_signed_rows_are_bound_to_one_capture_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "signed.jsonl"
            row = {
                "schema_version": "llama-signed-activation-sample-v1",
                "manifest_index": 0,
                "sample_id": "sample",
                "text_sha256": "text",
                "budgets": {},
            }
            row["record_sha256"] = hashlib.sha256(
                canonical_json_bytes(row)
            ).hexdigest()
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")

            upgraded = _upgrade_legacy_signed_records(
                path, [row], "capture-identity"
            )

            self.assertEqual(
                upgraded[0]["capture_run_identity_sha256"],
                "capture-identity",
            )
            unsigned = dict(upgraded[0])
            observed = unsigned.pop("record_sha256")
            self.assertEqual(
                observed,
                hashlib.sha256(
                    canonical_json_bytes(unsigned)
                ).hexdigest(),
            )

    def test_tampered_legacy_signed_capture_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "signed.jsonl"
            row = {
                "schema_version": "llama-signed-activation-sample-v1",
                "manifest_index": 0,
                "sample_id": "sample",
                "text_sha256": "text",
                "budgets": {},
                "record_sha256": "tampered",
            }
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "row hash"):
                _upgrade_legacy_signed_records(path, [row], "identity")
            metadata = {
                "schema_version": "llama-signed-activation-capture-v1",
                "manifest_sha256": "manifest",
                "sample_count": 1,
                "values_per_layer_per_sample": 3,
                "sampling": "sampling",
                "model": {},
                "evaluators": [],
                "records_sha256": "wrong",
            }
            identity = {
                "manifest_sha256": "manifest",
                "corpus_id": "corpus",
                "sample_count": 1,
                "values_per_layer_per_sample": 3,
                "sampling": "sampling",
                "model": {},
                "evaluators": [],
            }
            self.assertFalse(
                _legacy_metadata_matches_identity(
                    metadata, identity, path
                )
            )

    def test_identity_and_scale_sweep(self):
        local = np.asarray([1.0, -2.0, 0.5, -0.25])
        up = np.asarray([0.5, -0.25, 2.0, -1.0])

        result = analyze_up_branch(local, up, seed=3)

        self.assertTrue(result["identity"]["passed"])
        conditions = {
            row["condition"]: row for row in result["conditions"]
        }
        observed = result["observed"]["product_to_local_rms_ratio"]
        self.assertAlmostEqual(
            conditions["scale_0.5"]["product_to_local_rms_ratio"],
            observed * 0.5,
        )
        self.assertAlmostEqual(
            conditions["scale_4"]["product_to_local_rms_ratio"],
            observed * 4.0,
        )

    def test_real_trace_mode_checks_independently_stored_product(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace_path = root / "real_trace.npz"
            arrays = {}
            error = np.asarray([0.1, -0.2, 0.3], dtype=np.float32)
            up = np.asarray([0.5, 2.0, -1.0], dtype=np.float32)
            for budget in (512, 8192, 32768):
                arrays[f"budget{budget}_layer0_error"] = error
                arrays[f"budget{budget}_layer0_up"] = up
                arrays[f"budget{budget}_layer0_product"] = error * up
            np.savez_compressed(trace_path, **arrays)
            run_identity = {
                "schema_version": (
                    "llama-activation-capture-run-identity-v4"
                ),
                "protocol_sha256": "identity",
                "metric_schema_version": (
                    "llama-up-branch-real-trace-v1"
                ),
                "capture_mode": "pooled-up-branch-trace",
                "capture_implementation": (
                    capture_implementation_identity()
                ),
                "runtime": native_evaluator_runtime_identity(),
                "manifest_sha256": None,
                "corpus_id": None,
                "model": None,
                "evaluators": None,
                "values_per_layer_per_sample": 3,
            }
            identity_path = root / "capture_run_identity.json"
            identity_path.write_text(
                json.dumps(run_identity),
                encoding="utf-8",
            )
            metadata = {
                "schema_version": "llama-up-branch-real-trace-v1",
                "layer_count": 1,
                "sample_count": 1,
                "values_per_layer_per_sample": 3,
                "trace_sha256": hashlib.sha256(
                    trace_path.read_bytes()
                ).hexdigest(),
                "run_identity_path": str(identity_path),
                "run_identity_sha256": hashlib.sha256(
                    identity_path.read_bytes()
                ).hexdigest(),
            }
            (root / "real_trace_metadata.json").write_text(
                json.dumps(metadata),
                encoding="utf-8",
            )
            output = root / "result"
            protocol = {
                "budgets": [512, 8192, 32768],
                "factorial_mlp": {"seeds": [3]},
                "up_branch": {
                    "mode": "real_trace",
                    "trace_path": str(trace_path),
                },
            }

            run_up_branch_analysis(protocol, "identity", output)

            result = json.loads(
                (output / "up_branch" / "summary.json").read_text()
            )
            self.assertEqual(
                result["source"], "real-llama-captured-tensors"
            )
            self.assertTrue(result["identity"]["passed"])
            self.assertEqual(len(result["layer_rows"]), 3)

    def test_production_trace_requires_model_and_manifest_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace_path = root / "real_trace.npz"
            arrays = {}
            for budget in (512, 8192, 32768):
                for kind in ("error", "up", "product"):
                    arrays[f"budget{budget}_layer0_{kind}"] = np.ones(
                        2, dtype=np.float32
                    )
            np.savez_compressed(trace_path, **arrays)
            run_identity = {
                "schema_version": (
                    "llama-activation-capture-run-identity-v2"
                ),
                "protocol_sha256": "identity",
                "metric_schema_version": (
                    "llama-up-branch-real-trace-v1"
                ),
                "capture_mode": "pooled-up-branch-trace",
                "manifest_sha256": None,
                "corpus_id": None,
                "model": {},
                "evaluators": None,
                "values_per_layer_per_sample": 2,
            }
            identity_path = root / "capture_run_identity.json"
            identity_path.write_text(
                json.dumps(run_identity),
                encoding="utf-8",
            )
            (root / "real_trace_metadata.json").write_text(
                json.dumps(
                    {
                        "schema_version": "llama-up-branch-real-trace-v1",
                        "layer_count": 1,
                        "sample_count": 1,
                        "values_per_layer_per_sample": 2,
                        "model": {},
                        "trace_sha256": hashlib.sha256(
                            trace_path.read_bytes()
                        ).hexdigest(),
                        "run_identity_path": str(identity_path),
                        "run_identity_sha256": hashlib.sha256(
                            identity_path.read_bytes()
                        ).hexdigest(),
                    }
                ),
                encoding="utf-8",
            )
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "manifest_sha256": "manifest",
                        "samples": [{"sample_id": "sample"}],
                    }
                ),
                encoding="utf-8",
            )
            protocol = {
                "budgets": [512, 8192, 32768],
                "models": {
                    "llama2": {
                        "model": "model",
                        "model_revision": "revision",
                        "tokenizer_revision": "revision",
                    }
                },
                "corpora": {
                    "ptb1000": {"manifest": str(manifest)}
                },
                "factorial_mlp": {"seeds": [3]},
                "up_branch": {
                    "mode": "real_trace",
                    "trace_path": str(trace_path),
                },
            }

            with self.assertRaisesRegex(
                ValueError, "metadata trace path mismatch"
            ):
                run_up_branch_analysis(protocol, "identity", root / "result")


if __name__ == "__main__":
    unittest.main()
