from .evaluate_activations import (
    _evaluate_hermite_inputs,
    _evaluate_representative_inputs,
    _lookup_layer_outputs,
)


def evaluate_activations(quantized_inputs, table, framework):
    framework_name = framework["name"]
    if framework_name == "th":
        _evaluate_representative_inputs(quantized_inputs, table)
    elif framework_name == "yc":
        _evaluate_hermite_inputs(quantized_inputs, table)
    elif framework_name in ("zktorch", "zktorch_direct_map"):
        _lookup_layer_outputs(quantized_inputs, table)
    else:
        raise ValueError(f"Activation evaluation is not implemented for framework {framework_name!r}")
