import math

import numpy as np


class ActivationSpec:
    def value_scalar(self, x):
        raise NotImplementedError

    def derivative_scalar(self, x):
        raise NotImplementedError

    def value_array(self, values):
        return np.asarray([self.value_scalar(float(x)) for x in values])

    def derivative_array(self, values):
        return np.asarray([self.derivative_scalar(float(x)) for x in values])


class SiluActivationSpec(ActivationSpec):
    id = "silu"

    @staticmethod
    def _sigmoid_scalar(x):
        if x >= 0:
            return 1.0 / (1.0 + math.exp(-x))
        exp_x = math.exp(x)
        return exp_x / (1.0 + exp_x)

    def value_scalar(self, x):
        sigmoid = self._sigmoid_scalar(x)
        return x * sigmoid

    def derivative_scalar(self, x):
        sigmoid = self._sigmoid_scalar(x)
        return sigmoid + x * sigmoid * (1.0 - sigmoid)


class ExactErfGeluActivationSpec(ActivationSpec):
    id = "gelu_erf"

    @staticmethod
    def _normal_cdf_scalar(x):
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    @staticmethod
    def _normal_pdf_scalar(x):
        return math.exp(-0.5 * x**2) / math.sqrt(2.0 * math.pi)

    def value_scalar(self, x):
        normal_cdf = self._normal_cdf_scalar(x)
        return x * normal_cdf

    def derivative_scalar(self, x):
        normal_cdf = self._normal_cdf_scalar(x)
        normal_pdf = self._normal_pdf_scalar(x)
        return normal_cdf + x * normal_pdf


class TanhGeluActivationSpec(ActivationSpec):
    id = "gelu_tanh"

    @staticmethod
    def _inner_scalar(x):
        sqrt_2_over_pi = np.sqrt(2.0 / np.pi)
        return sqrt_2_over_pi * (x + 0.044715 * x**3)

    @staticmethod
    def _inner_derivative_scalar(x):
        sqrt_2_over_pi = np.sqrt(2.0 / np.pi)
        return sqrt_2_over_pi * (1.0 + 3.0 * 0.044715 * x**2)

    def value_scalar(self, x):
        inner = self._inner_scalar(x)
        return 0.5 * x * (1.0 + np.tanh(inner))

    def derivative_scalar(self, x):
        inner = self._inner_scalar(x)
        inner_derivative = self._inner_derivative_scalar(x)
        tanh_inner = np.tanh(inner)
        sech_squared = 1.0 - tanh_inner**2
        return (
            0.5 * (1.0 + tanh_inner)
            + 0.5 * x * sech_squared * inner_derivative
        )


def resolve_activation(name, config):
    if name is None:
        name = config.get("target_activation")
    if name == "silu":
        return SiluActivationSpec()
    if name in {"gelu_erf", "erf", "exact_erf", "exact"}:
        return ExactErfGeluActivationSpec()
    if name == "tanh":
        return TanhGeluActivationSpec()
    raise ValueError(f"Unsupported activation: {name}")
