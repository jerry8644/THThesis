from .activation_value_and_slope import activation_value_and_slope


def build_hermite_cell(
    left, right, input_scale, output_scale, coefficient_scale, *, activation
):
    left_value, left_slope = activation_value_and_slope(left / input_scale, activation)
    right_value, right_slope = activation_value_and_slope(right / input_scale, activation)

    return {
        "left": left,
        "right": right,
        "width": right - left,
        "left_value": round(left_value * output_scale),
        "left_slope": round(left_slope * coefficient_scale),
        "right_value": round(right_value * output_scale),
        "right_slope": round(right_slope * coefficient_scale),
    }
