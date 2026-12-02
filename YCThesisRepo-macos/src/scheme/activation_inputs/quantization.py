from math import modf


def quantize_activation_inputs(activation_inputs, framework):
    """Preserve the original values and add integers in the same position order."""
    name = framework["name"]
    scale = framework["input_scale"]
    settings = {"input_scale": scale, "output_scale": framework["output_scale"]}

    if name in ("zktorch", "zktorch_direct_map"):
        def round_input(value):
            fraction, integer = modf(value)
            return int(integer) + (fraction >= 0.5) - (fraction <= -0.5)

    elif name in ("th", "yc"):
        round_input = round
        settings["coefficient_scale"] = framework["coefficient_scale"]
    else:
        raise KeyError(name)

    tokens = []
    for token in activation_inputs["tokens"]:
        layers = []
        for layer in token["layers"]:
            integers = [round_input(float(value) * scale) for value in layer["values"]]
            layers.append({**layer, "input_integers": integers})
        tokens.append({**token, "layers": layers})
    return {**activation_inputs, "tokens": tokens, "quantization": settings}
