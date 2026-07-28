from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from python_pipeline.formal.matched_proof_cost import (
    interleaved_schedule,
    run_matched_proof_cost,
)


class MatchedProofCostTests(unittest.TestCase):
    def test_activation_order_is_interleaved(self):
        rows = interleaved_schedule([512], 2)
        pairs = [
            [row["activation"] for row in rows[index : index + 2]]
            for index in range(0, len(rows), 2)
        ]
        self.assertEqual(
            pairs,
            [
                ["gelu_erf", "silu"],
                ["silu", "gelu_erf"],
                ["gelu_erf", "silu"],
            ],
        )

    def test_constant_sync_accepts_gelu_erf_config(self):
        project = Path(__file__).resolve().parents[2]
        script = (
            project
            / "rust_halo2"
            / "scripts"
            / "update_constants_from_config.py"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {
                "schema_version": "zk-activation-config-v1",
                "experiment_id": "fixture-gelu-proof",
                "activation": "gelu",
                "target_activation": "gelu_erf",
                "approximation": "cubic_hermite",
                "budget": 512,
                "layout": "packed4",
                "input_range": [-128, 128],
                "scale_in": 1024,
                "scale_step": 512,
                "scale_coeff": 262144,
                "bias": 131072,
                "lut_path": "lut.json",
                "witness_path": "witness.json",
                "input_path": "input.npy",
                "approximation_metadata_path": "metadata.json",
            }
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            lib_path = root / "lib.rs"
            lib_path.write_text(
                "\n".join(
                    (
                        "pub const SCALE_IN: u64 = 1;",
                        "pub const SCALE_STEP: u64 = 1;",
                        "pub const BIAS: u64 = 1;",
                        "pub const SCALE_COEFF: u64 = 1;",
                    )
                ),
                encoding="utf-8",
            )
            completed = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    str(config_path),
                    "--lib",
                    str(lib_path),
                ],
                cwd=project,
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn(
                "pub const SCALE_IN: u64 = 1024;",
                lib_path.read_text(encoding="utf-8"),
            )

    def test_setup_timing_is_not_copied_into_warm_repetitions(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            protocol = {
                "budgets": [512, 8192, 32768],
                "proof_cost": {
                    "layout": "packed4",
                    "warm_repetitions": 5,
                    "mode": "fixture",
                },
            }

            run_matched_proof_cost(protocol, "identity", output)

            summary = json.loads(
                (output / "proof_cost/summary.json").read_text()
            )
            cold = [
                row
                for row in summary["records"]
                if row["temperature"] == "cold"
            ]
            warm = [
                row
                for row in summary["records"]
                if row["temperature"] == "warm"
            ]
            self.assertTrue(
                all(
                    row["lut_generation_performed_for_record"]
                    and row["witness_generation_performed_for_record"]
                    for row in cold
                )
            )
            self.assertTrue(
                all(
                    row["lut_seconds"] == 0.0
                    and row["witness_seconds"] == 0.0
                    for row in warm
                )
            )


if __name__ == "__main__":
    unittest.main()
