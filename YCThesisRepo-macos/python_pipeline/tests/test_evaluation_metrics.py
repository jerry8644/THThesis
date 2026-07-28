from __future__ import annotations

import unittest

import numpy as np

from python_pipeline.formal.evaluation_metrics import (
    HISTOGRAM_EDGES,
    LAYER_BOUNDARY_NAMES,
    empty_error_state,
    pack_layer_error_states,
    summarize_error_state,
    unpack_layer_error_states,
    update_error_state,
)


class NativeEvaluationMetricsTests(unittest.TestCase):
    def test_native_accumulator_matches_numpy_definition(self):
        reference = np.asarray(
            [
                -3.0,
                -1.0,
                0.0,
                1.0,
                2.0,
                4.0,
                1e-12,
                1e6,
            ],
            dtype=np.float32,
        )
        candidate = np.asarray(
            [
                -2.5,
                -1.25,
                0.0,
                1.0001,
                1.5,
                4.5,
                0.0,
                0.0,
            ],
            dtype=np.float32,
        )
        difference = candidate - reference
        absolute = np.abs(difference)
        expected_histogram, _ = np.histogram(
            absolute,
            bins=HISTOGRAM_EDGES,
        )
        state = empty_error_state()

        update_error_state(state, candidate, reference)

        self.assertEqual(state["count"], candidate.size)
        self.assertEqual(
            state["histogram"],
            expected_histogram.tolist(),
        )
        self.assertEqual(
            state["histogram_overflow"],
            int(np.count_nonzero(absolute >= HISTOGRAM_EDGES[-1])),
        )
        self.assertEqual(
            state["max_abs"],
            float(np.max(absolute)),
        )
        expected = {
            "sum_abs": np.sum(absolute, dtype=np.float64),
            "sum_squared_error": np.sum(
                difference * difference,
                dtype=np.float64,
            ),
            "sum_reference_squared": np.sum(
                reference * reference,
                dtype=np.float64,
            ),
            "sum_candidate_squared": np.sum(
                candidate * candidate,
                dtype=np.float64,
            ),
            "sum_cross_product": np.sum(
                candidate * reference,
                dtype=np.float64,
            ),
        }
        for key, value in expected.items():
            self.assertEqual(state[key], float(value))

    def test_non_finite_values_are_rejected(self):
        state = empty_error_state()
        with self.assertRaisesRegex(ValueError, "non-finite"):
            update_error_state(
                state,
                np.asarray([np.nan], dtype=np.float32),
                np.asarray([0.0], dtype=np.float32),
            )

    def test_parallel_order_independent_metrics_preserve_complete_state(self):
        random_source = np.random.default_rng(20260728)
        reference = random_source.normal(size=200_003).astype(np.float32)
        candidate = (
            reference
            + random_source.normal(scale=0.01, size=reference.size)
        ).astype(np.float32)
        serial = empty_error_state()
        parallel = empty_error_state()

        update_error_state(serial, candidate, reference, workers=1)
        update_error_state(parallel, candidate, reference, workers=8)

        self.assertEqual(parallel, serial)

    def test_cosine_similarity_is_clamped_to_its_physical_range(self):
        state = empty_error_state()
        state.update(
            {
                "count": 1,
                "sum_reference_squared": 1.0,
                "sum_candidate_squared": 1.0,
                "sum_cross_product": 1.0 + 1e-12,
            }
        )

        summary = summarize_error_state(state)

        self.assertEqual(summary["cosine_similarity"], 1.0)

    def test_layer_metric_binary_round_trip_is_exact(self):
        layer = {}
        for index, boundary in enumerate(LAYER_BOUNDARY_NAMES):
            state = empty_error_state()
            state["count"] = index + 1
            state["sum_abs"] = index + 0.25
            state["histogram"][index] = index + 2
            layer[boundary] = state

        restored = unpack_layer_error_states(
            pack_layer_error_states([layer])
        )

        self.assertEqual(restored, [layer])


if __name__ == "__main__":
    unittest.main()
