from activation_inputs.quantization import collect_input_integers
from tables.coefficient_lookup_tables.hermite.evaluate_hermite_table import evaluate_hermite_table
from tables.conversion_tables.build_input_conversion_ranges import build_input_conversion_ranges


def _evaluate_representative_inputs(quantized_inputs, table):
    input_integers = collect_input_integers(quantized_inputs)
    conversion = build_input_conversion_ranges(input_integers, table)
    representatives = conversion["inputs_to_evaluate"]
    quantized_inputs["inputs_to_evaluate"] = representatives
    quantized_inputs["conversion_ranges"] = conversion["conversion_ranges"]

    representative_results = {}
    for representative in representatives:
        representative_results[representative] = evaluate_hermite_table(representative, table)
    quantized_inputs["representative_results"] = representative_results


def _evaluate_hermite_inputs(quantized_inputs, table):
    _evaluate_layer_inputs(
        quantized_inputs, lambda input_int: evaluate_hermite_table(input_int, table)
    )


def _lookup_layer_outputs(quantized_inputs, table):
    outputs_by_input = {row["input_int"]: row["output"] for row in table["rows"]}
    _evaluate_layer_inputs(
        quantized_inputs, lambda input_int: {"output": outputs_by_input[input_int]}
    )


def _evaluate_layer_inputs(quantized_inputs, evaluate_input):
    for token in quantized_inputs["tokens"]:
        for layer in token["layers"]:
            activation_results = []
            for input_int in layer["input_integers"]:
                activation_results.append(evaluate_input(input_int))
            layer["activation_results"] = activation_results
