from __future__ import annotations

import unittest

import numpy as np
import torch

from python_pipeline.formal.cross_model_metrics import (
    distribution_metrics,
    normalized_propagation_gain,
)
from python_pipeline.formal.evaluation_metrics import (
    empty_error_state,
    summarize_error_state,
    update_error_state,
)


class CrossModelMetricTests(unittest.TestCase):
    def test_distribution_metrics_have_known_exact_outcomes(self):
        baseline = torch.tensor([[[2.0, 1.0, 0.0]]])

        exact = distribution_metrics(baseline, baseline)

        self.assertEqual(exact["kl_sum"], 0.0)
        self.assertEqual(exact["kl_count"], 1)
        self.assertEqual(exact["kl_max"], 0.0)
        self.assertEqual(exact["last_token_kl"], 0.0)
        self.assertEqual(exact["top10_overlap_sum"], 1.0)
        self.assertEqual(exact["top10_overlap_count"], 1)
        self.assertTrue(exact["last_token_top1_match"])

    def test_normalized_propagation_gain_uses_relative_l2(self):
        self.assertEqual(
            normalized_propagation_gain(
                {"relative_l2": 0.25},
                {"relative_l2": 0.5},
            ),
            0.5,
        )
        self.assertEqual(
            normalized_propagation_gain(
                {"relative_l2": 0.0},
                {"relative_l2": 0.0},
            ),
            0.0,
        )
        with self.assertRaisesRegex(ValueError, "zero local"):
            normalized_propagation_gain(
                {"relative_l2": 0.25},
                {"relative_l2": 0.0},
            )

    def test_rmse_over_reference_rms_equals_relative_l2(self):
        reference = np.asarray([1.0, -2.0, 3.0], dtype=np.float32)
        candidate = np.asarray([1.5, -1.0, 2.5], dtype=np.float32)
        state = empty_error_state()
        update_error_state(state, candidate, reference)
        summary = summarize_error_state(state)
        reference_rms = float(np.sqrt(np.mean(reference.astype(np.float64) ** 2)))
        self.assertAlmostEqual(
            summary["rmse"] / reference_rms,
            summary["relative_l2"],
            places=12,
        )


if __name__ == "__main__":
    unittest.main()
