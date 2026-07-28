from __future__ import annotations

import unittest

import numpy as np

from python_pipeline.formal.factorial_mlp_study import (
    ARMS,
    evaluate_factorial_seed,
)


class IdentityEvaluator:
    def __init__(self, fn):
        self.fn = fn

    def evaluate_numpy(self, values):
        return self.fn(values)


class FactorialMlpStudyTests(unittest.TestCase):
    def test_four_arms_are_paired_and_exact_arm_has_zero_error(self):
        import torch
        import torch.nn.functional as functional

        evaluators = {
            "gelu": IdentityEvaluator(
                lambda value: functional.gelu(
                    torch.from_numpy(value.astype(np.float64)),
                    approximate="none",
                ).numpy().astype(np.float32)
            ),
            "silu": IdentityEvaluator(
                lambda value: functional.silu(
                    torch.from_numpy(value.astype(np.float64))
                ).numpy().astype(np.float32)
            ),
        }
        rows = evaluate_factorial_seed(
            seed=11,
            input_count=16,
            input_scale=1.0,
            design="parameter_matched",
            evaluators=evaluators,
        )
        self.assertEqual({row["arm"] for row in rows}, set(ARMS))
        self.assertTrue(all(row["output_width"] == 768 for row in rows))
        self.assertTrue(
            all(
                row["down_projection_shape"]
                == [row["intermediate_width"], 768]
                for row in rows
            )
        )
        self.assertTrue(
            all(
                row["down_projection_dtype"] == "float32"
                and row["exact_output_dtype"] == "float32"
                and row["candidate_output_dtype"] == "float32"
                for row in rows
            )
        )
        self.assertTrue(
            all(row["output"]["relative_l2"] == 0.0 for row in rows)
        )


if __name__ == "__main__":
    unittest.main()
