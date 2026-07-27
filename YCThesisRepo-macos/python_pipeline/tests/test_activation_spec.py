import unittest

import numpy as np

from python_pipeline.formal.activation_spec import resolve_activation


class ActivationSpecTests(unittest.TestCase):
    def test_canonical_silu_reports_its_activation_id(self):
        activation = resolve_activation("silu", {})

        self.assertEqual(activation.id, "silu")

    def test_canonical_silu_resolves_from_target_activation_config(self):
        activation = resolve_activation(None, {"target_activation": "silu"})

        self.assertEqual(activation.id, "silu")

    def test_canonical_silu_is_zero_at_zero(self):
        activation = resolve_activation("silu", {})

        self.assertEqual(activation.value_scalar(0.0), 0.0)

    def test_canonical_silu_handles_large_negative_input_without_overflow(self):
        activation = resolve_activation("silu", {})

        self.assertEqual(activation.value_scalar(-1000.0), 0.0)

    def test_canonical_silu_evaluates_numpy_array(self):
        activation = resolve_activation("silu", {})
        values = np.asarray([-1.0, 0.0, 1.0])

        result = activation.value_array(values)

        np.testing.assert_allclose(
            result,
            [-0.2689414213699951, 0.0, 0.7310585786300049],
            rtol=0.0,
            atol=1e-15,
        )

    def test_canonical_silu_preserves_multidimensional_array_shape(self):
        activation = resolve_activation("silu", {})
        values = np.asarray([[-1.0, 0.0], [1.0, 2.0]])

        result = activation.value_array(values)

        self.assertEqual(result.shape, values.shape)

    def test_canonical_silu_derivative_agrees_with_central_finite_difference(self):
        activation = resolve_activation("silu", {})
        points = [-1.0, 0.0, 1.0]
        step = 1e-6
        finite_differences = [
            (
                activation.value_scalar(x + step)
                - activation.value_scalar(x - step)
            )
            / (2.0 * step)
            for x in points
        ]

        analytic_derivatives = [
            activation.derivative_scalar(x) for x in points
        ]

        np.testing.assert_allclose(
            analytic_derivatives,
            finite_differences,
            rtol=0.0,
            atol=1e-9,
        )

    def test_canonical_silu_derivative_evaluates_numpy_array(self):
        activation = resolve_activation("silu", {})
        values = np.asarray([-1.0, 0.0, 1.0])

        result = activation.derivative_array(values)

        np.testing.assert_allclose(
            result,
            [0.07232948812851325, 0.5, 0.9276705118714867],
            rtol=0.0,
            atol=1e-15,
        )

    def test_legacy_erf_alias_resolves_to_exact_gelu_specification(self):
        activation = resolve_activation("erf", {})

        result = (activation.id, activation.value_scalar(1.0))

        self.assertEqual(result, ("gelu_erf", 0.8413447460685429))

    def test_exact_erf_gelu_derivative_agrees_with_central_finite_difference(self):
        activation = resolve_activation("erf", {})
        points = [-1.0, 0.0, 1.0]
        step = 1e-6
        finite_differences = [
            (
                activation.value_scalar(x + step)
                - activation.value_scalar(x - step)
            )
            / (2.0 * step)
            for x in points
        ]

        analytic_derivatives = [
            activation.derivative_scalar(x) for x in points
        ]

        np.testing.assert_allclose(
            analytic_derivatives,
            finite_differences,
            rtol=0.0,
            atol=1e-9,
        )

    def test_exact_erf_names_resolve_to_one_canonical_specification(self):
        names = ["gelu_erf", "erf", "exact_erf", "exact"]

        resolved_ids = [resolve_activation(name, {}).id for name in names]

        self.assertEqual(resolved_ids, ["gelu_erf"] * 4)

    def test_legacy_tanh_alias_resolves_to_tanh_gelu_specification(self):
        activation = resolve_activation("tanh", {})

        result = (activation.id, activation.value_scalar(1.0))

        self.assertEqual(result, ("gelu_tanh", 0.8411919906082768))

    def test_tanh_gelu_derivative_agrees_with_central_finite_difference(self):
        activation = resolve_activation("tanh", {})
        points = [-1.0, 0.0, 1.0]
        step = 1e-6
        finite_differences = [
            (
                activation.value_scalar(x + step)
                - activation.value_scalar(x - step)
            )
            / (2.0 * step)
            for x in points
        ]

        analytic_derivatives = [
            activation.derivative_scalar(x) for x in points
        ]

        np.testing.assert_allclose(
            analytic_derivatives,
            finite_differences,
            rtol=0.0,
            atol=1e-9,
        )

    def test_tanh_gelu_names_resolve_to_one_canonical_specification(self):
        names = ["gelu_tanh", "tanh", "tanh_approx", "approximate_tanh"]

        resolved_ids = [resolve_activation(name, {}).id for name in names]

        self.assertEqual(resolved_ids, ["gelu_tanh"] * 4)

    def test_invalid_activation_reports_supported_canonical_ids(self):
        with self.assertRaisesRegex(
            ValueError,
            r"unknown_activation.*silu.*gelu_erf.*gelu_tanh",
        ):
            resolve_activation("unknown_activation", {})


if __name__ == "__main__":
    unittest.main()
