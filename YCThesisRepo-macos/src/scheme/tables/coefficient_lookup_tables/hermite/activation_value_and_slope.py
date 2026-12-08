from math import erf, exp, pi, sqrt


def activation_value_and_slope(x, activation):
    if activation == "gelu":
        cdf = (1 + erf(x / sqrt(2))) / 2
        pdf = exp(-x * x / 2) / sqrt(2 * pi)

        value = x * cdf
        slope = cdf + x * pdf
        return value, slope
