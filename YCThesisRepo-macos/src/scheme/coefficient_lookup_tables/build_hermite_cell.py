from .activation_value_and_slope import activation_value_and_slope


def build_hermite_cell(
    left, right, input_scale, output_scale, coefficient_scale, *, activation
):
    width = right - left
    real_width = width / input_scale
    left_value, left_slope = activation_value_and_slope(left / input_scale, activation)
    right_value, right_slope = activation_value_and_slope(right / input_scale, activation)

    change = right_value - left_value
    left_tangent = real_width * left_slope
    right_tangent = real_width * right_slope
    coefficients = [
        left_value,
        left_tangent,
        3 * change - 2 * left_tangent - right_tangent,
        -2 * change + left_tangent + right_tangent,
    ]

    return {
        "left": left,
        "right": right,
        "width": width,
        "coefficients": [round(value * coefficient_scale) for value in coefficients],
        "left_value": round(left_value * output_scale),
        "right_value": round(right_value * output_scale),
    }
