from math import gcd


def evaluate_hermite_table(input_int, table):
    cells = table["cells"]
    settings = table["settings"]

    # Find the cell and the input's position within it.
    start = cells[0]["left"]
    width = cells[0]["width"]
    index, offset = divmod(input_int - start, width)
    if index < 0 or index >= len(cells):
        raise ValueError(f"Input {input_int} is outside the coefficient table")
    cell = cells[index]

    # Evaluate the Hermite formula to get the integer output and remainder.
    width_cubed = width**3
    offset_squared = offset**2
    offset_cubed = offset**3

    left_value_weight = 2 * offset_cubed - 3 * offset_squared * width + width_cubed
    right_value_weight = -2 * offset_cubed + 3 * offset_squared * width
    left_slope_weight = offset_cubed - 2 * offset_squared * width + offset * width**2
    right_slope_weight = offset_cubed - offset_squared * width

    value_sum = (
        cell["left_value"] * left_value_weight + cell["right_value"] * right_value_weight
    )
    slope_sum = (
        cell["left_slope"] * left_slope_weight + cell["right_slope"] * right_slope_weight
    )

    # Match the scales, then calculate the output and remainder.
    scale_denominator = settings["input_scale"] * settings["coefficient_scale"]
    scale_numerator = width * settings["output_scale"]
    common_scale = gcd(scale_numerator, scale_denominator)
    scale_numerator //= common_scale
    scale_denominator //= common_scale

    numerator = value_sum * scale_denominator + slope_sum * scale_numerator
    denominator = width_cubed * scale_denominator
    output, remainder = divmod(numerator, denominator)
    return {
        "output": output,
        "remainder": remainder,
    }
