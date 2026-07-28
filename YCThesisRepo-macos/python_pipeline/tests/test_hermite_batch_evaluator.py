from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from python_pipeline.formal.activation_spec import resolve_activation
from python_pipeline.formal.gen_activation_params import generate_lut
from python_pipeline.formal.gen_witness_remainder import (
    apply_config,
    get_witness_for_input,
)
from python_pipeline.formal.hermite_batch_evaluator import (
    CircuitFaithfulHermiteEvaluator,
)
from python_pipeline.formal.zk_activation_config import (
    validate_activation_config,
)


def silu_config(root: Path, budget: int) -> dict:
    radius = 2
    width = radius * 2
    scale_in = budget**2 // width
    return validate_activation_config(
        {
            "schema_version": "zk-activation-config-v1",
            "activation": "silu",
            "target_activation": "silu",
            "approximation": "cubic_hermite",
            "input_range": [-radius, radius],
            "budget": budget,
            "layout": "packed4",
            "scale_in": scale_in,
            "scale_step": budget,
            "scale_coeff": budget**2,
            "bias": radius * scale_in,
            "lut_path": str(root / "lut.json"),
            "witness_path": str(root / "witness.json"),
            "input_path": str(root / "input.npy"),
            "approximation_metadata_path": str(root / "metadata.json"),
        }
    )


class HermiteBatchEvaluatorTests(unittest.TestCase):
    def test_batched_outputs_match_scalar_witness_for_all_budgets(self):
        values = np.asarray(
            [-2.0, -1.875, -0.5, -0.125, 0.0, 0.125, 1.5, 1.999],
            dtype=np.float32,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for budget in (512, 8192, 32768):
                with self.subTest(budget=budget):
                    config = silu_config(root, budget)
                    tie_values = np.asarray(
                        [
                            0.5 / config["scale_in"],
                            1.5 / config["scale_in"],
                            -0.5 / config["scale_in"],
                            -1.5 / config["scale_in"],
                        ],
                        dtype=np.float32,
                    )
                    budget_values = np.concatenate(
                        (values, tie_values)
                    )
                    lut = generate_lut(
                        config,
                        resolve_activation("silu", config),
                    )
                    evaluator = CircuitFaithfulHermiteEvaluator(config, lut)
                    fixed = evaluator.evaluate_fixed(budget_values)

                    apply_config(config)
                    expected = [
                        get_witness_for_input(float(value), lut)
                        for value in budget_values
                    ]
                    self.assertEqual(
                        fixed.output_int.tolist(),
                        [item["hermite_output_int"] for item in expected],
                    )
                    self.assertEqual(
                        fixed.remainder_int.tolist(),
                        [item["hermite_remainder_int"] for item in expected],
                    )
                    np.testing.assert_array_equal(
                        fixed.output,
                        np.asarray(
                            [item["simulated_output"] for item in expected],
                            dtype=np.float32,
                        ),
                    )

    def test_upper_exclusive_domain_and_non_finite_values_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = silu_config(root, 512)
            lut = generate_lut(
                config,
                resolve_activation("silu", config),
            )
            evaluator = CircuitFaithfulHermiteEvaluator(config, lut)

            with self.assertRaisesRegex(ValueError, "outside LUT domain"):
                evaluator.evaluate_fixed(np.asarray([2.0], dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "non-finite"):
                evaluator.evaluate_fixed(np.asarray([np.nan], dtype=np.float32))

    def test_multidimensional_shape_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = silu_config(root, 512)
            lut = generate_lut(
                config,
                resolve_activation("silu", config),
            )
            evaluator = CircuitFaithfulHermiteEvaluator(config, lut)
            values = np.asarray([[-1.0, 0.0], [0.5, 1.0]], dtype=np.float32)

            result = evaluator.evaluate_fixed(values)

            self.assertEqual(result.output.shape, values.shape)
            self.assertEqual(result.output_int.shape, values.shape)
            self.assertEqual(result.remainder_int.shape, values.shape)

if __name__ == "__main__":
    unittest.main()
