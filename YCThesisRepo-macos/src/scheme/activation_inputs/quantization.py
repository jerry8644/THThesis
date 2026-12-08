from math import modf


def _quantize_nearest_even(activation_inputs, framework):
    return _quantize_inputs(activation_inputs, framework, round, include_coefficient_scale=True)


def _quantize_half_away_from_zero(activation_inputs, framework):
    def round_input(value):
        fraction, integer = modf(value)
        return int(integer) + (fraction >= 0.5) - (fraction <= -0.5)

    return _quantize_inputs(activation_inputs, framework, round_input, include_coefficient_scale=False)


def _quantize_inputs(activation_inputs, framework, round_input, *, include_coefficient_scale):
    """Preserve the original values and add integers in the same position order."""
    scale = framework["input_scale"]
    settings = {"input_scale": scale, "output_scale": framework["output_scale"]}
    if include_coefficient_scale:
        settings["coefficient_scale"] = framework["coefficient_scale"]

    tokens = []
    for token in activation_inputs["tokens"]:
        layers = []
        for layer in token["layers"]:
            integers = [round_input(float(value) * scale) for value in layer["values"]]
            layers.append({**layer, "input_integers": integers})
        tokens.append({**token, "layers": layers})
    return {**activation_inputs, "tokens": tokens, "quantization": settings}


def collect_input_integers(quantized_inputs):
    input_integers = []
    for token in quantized_inputs["tokens"]:
        for layer in token["layers"]:
            input_integers.extend(layer["input_integers"])
    return input_integers
