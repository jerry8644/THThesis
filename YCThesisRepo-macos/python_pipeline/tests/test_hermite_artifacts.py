import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


class HermiteArtifactCommandTests(unittest.TestCase):
    def _small_config(self, temp_path, target_activation="silu"):
        return {
            "scale_in": 2,
            "scale_step": 2,
            "scale_coeff": 4,
            "bias": 2,
            "input_range": [-1.0, 1.0],
            "target_activation": target_activation,
            "activation": (
                "silu" if target_activation == "silu" else "gelu"
            ),
            "approximation": "cubic_hermite",
            "lut_path": str(temp_path / "lut.json"),
            "witness_path": str(temp_path / "witness.json"),
            "input_path": str(temp_path / "input.npy"),
            "expected_output_path": None,
            "approximation_metadata_path": str(temp_path / "metadata.json"),
        }

    def _run(self, repo_root, *arguments):
        return subprocess.run(
            [sys.executable, *map(str, arguments)],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )

    def test_small_silu_config_generates_expected_lut_rows_and_endpoints(self):
        repo_root = Path(__file__).resolve().parents[2]

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            config_path = temp_path / "config.json"
            output_path = temp_path / "lut.json"
            config = self._small_config(temp_path)
            config_path.write_text(json.dumps(config), encoding="utf-8")

            result = self._run(
                repo_root,
                repo_root
                / "python_pipeline"
                / "formal"
                / "gen_activation_params.py",
                "--config",
                config_path,
                "--output",
                output_path,
            )

            self.assertEqual(result.returncode, 0, result.stderr)

            lut = json.loads(output_path.read_text(encoding="utf-8"))
            observed = (
                len(lut),
                lut[0]["index"],
                lut[0]["x_val"],
                lut[0]["fixed_val_l"],
                lut[-1]["index"],
                lut[-1]["fixed_val_r"],
            )
            self.assertEqual(observed, (2, 0, -1.0, -1, 1, 1))

    def test_silu_lut_and_witness_share_target_and_report_all_errors(self):
        repo_root = Path(__file__).resolve().parents[2]

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            config = self._small_config(temp_path)
            config_path = temp_path / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            np.save(config["input_path"], np.asarray([-0.5, 0.0, 0.5]))

            lut_result = self._run(
                repo_root,
                repo_root
                / "python_pipeline"
                / "formal"
                / "gen_activation_params.py",
                "--config",
                config_path,
            )
            self.assertEqual(lut_result.returncode, 0, lut_result.stderr)

            witness_result = self._run(
                repo_root,
                repo_root
                / "python_pipeline"
                / "formal"
                / "gen_witness_remainder.py",
                "--config",
                config_path,
            )
            self.assertEqual(
                witness_result.returncode,
                0,
                witness_result.stderr,
            )

            metadata = json.loads(
                Path(config["approximation_metadata_path"]).read_text(
                    encoding="utf-8"
                )
            )
            required_metrics = {
                "max_abs_error",
                "mean_abs_error",
                "median_abs_error",
                "p95_abs_error",
                "p99_abs_error",
                "rmse",
            }
            self.assertTrue(required_metrics.issubset(metadata))
            self.assertEqual(metadata["target_activation"], "silu")
            self.assertEqual(
                metadata["engineering_error_guard"]["classification"],
                "non-research engineering guard",
            )

    def test_witness_rejects_corrupted_lut_row(self):
        repo_root = Path(__file__).resolve().parents[2]

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            config = self._small_config(temp_path)
            config_path = temp_path / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            np.save(config["input_path"], np.asarray([0.0]))

            lut_result = self._run(
                repo_root,
                repo_root
                / "python_pipeline"
                / "formal"
                / "gen_activation_params.py",
                "--config",
                config_path,
            )
            self.assertEqual(lut_result.returncode, 0, lut_result.stderr)
            lut_path = Path(config["lut_path"])
            lut = json.loads(lut_path.read_text(encoding="utf-8"))
            lut[0]["fixed_val_l"] += 1
            lut_path.write_text(json.dumps(lut), encoding="utf-8")

            witness_result = self._run(
                repo_root,
                repo_root
                / "python_pipeline"
                / "formal"
                / "gen_witness_remainder.py",
                "--config",
                config_path,
            )

            self.assertNotEqual(witness_result.returncode, 0)
            self.assertIn("Invalid LUT artifact", witness_result.stdout)

    def test_legacy_gelu_command_keeps_rust_lut_schema(self):
        repo_root = Path(__file__).resolve().parents[2]

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            config = self._small_config(temp_path, target_activation="erf")
            config_path = temp_path / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")

            result = self._run(
                repo_root,
                repo_root
                / "python_pipeline"
                / "formal"
                / "gen_gelu_params.py",
                "--config",
                config_path,
                "--activation",
                "erf",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            lut = json.loads(
                Path(config["lut_path"]).read_text(encoding="utf-8")
            )
            self.assertEqual(
                set(lut[0]),
                {
                    "index",
                    "x_val",
                    "fixed_val_l",
                    "fixed_slope_l",
                    "fixed_val_r",
                    "fixed_slope_r",
                },
            )
