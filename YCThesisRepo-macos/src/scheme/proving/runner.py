from activation_inputs.input_range import check_input_range
from activation_inputs.prepare import prepare_activation_inputs
from activation_inputs.quantization import quantize_activation_inputs


def run_proof(config, rng, lower, upper, prove):
    """Call the prover only after the prepared inputs fit the selected table."""
    activation_inputs = prepare_activation_inputs(config, rng)
    if activation_inputs is None:
        return {"input_range": None, "proof": None}

    input_range = check_input_range(activation_inputs, lower, upper)
    if not input_range["within_range"]:
        return {"input_range": input_range, "proof": None}

    quantized_inputs = quantize_activation_inputs(activation_inputs, config["framework"])
    return {"input_range": input_range, "proof": prove(quantized_inputs)}
