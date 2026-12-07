from math import inf, isfinite


def check_input_range(activation_inputs, lower, upper, *, value_field="values"):
    """Compare the observed input extrema with inclusive table bounds."""
    minimum = inf
    maximum = -inf

    for token in activation_inputs["tokens"]:
        for layer in token["layers"]:
            for value in layer[value_field]:
                if not isfinite(value):
                    return {"min": None, "max": None, "within_range": False}
                minimum = min(minimum, value)
                maximum = max(maximum, value)

    if minimum == inf:
        return {"min": None, "max": None, "within_range": False}

    return {
        "min": minimum,
        "max": maximum,
        "within_range": lower <= minimum and maximum <= upper,
    }
