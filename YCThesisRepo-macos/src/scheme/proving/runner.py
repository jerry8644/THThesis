import json

from activation_inputs.input_range import check_input_range
from activation_inputs.prepare import prepare_activation_inputs
from activation_inputs.quantization import quantize_activation_inputs
from coefficient_lookup_tables.direct_map.write_direct_map_table import write_direct_map_table
from coefficient_lookup_tables.hermite.build_hermite_table import write_coefficient_table
from config.reader import read_config
from conversion_tables.build_input_conversion_ranges import build_input_conversion_ranges


def prepare_experiment(config_path):
    return _write_experiment_table(read_config(config_path))


def _write_experiment_table(config):
    name = config["framework"]["name"]
    if name in ("th", "yc"):
        return write_coefficient_table(config)
    if name in ("zktorch", "zktorch_direct_map"):
        return write_direct_map_table(config)
    raise ValueError(f"Experiment preparation is not implemented for framework {name!r}")


def run_experiment(config_path, rng, prove):
    config = read_config(config_path)
    table_path = _write_experiment_table(config)
    with table_path.open(encoding="utf-8") as table_file:
        table = json.load(table_file)
    lower, upper = table["settings"]["input_range"]
    return run_proof(config, rng, lower, upper, prove, table=table)


def run_proof(config, rng, lower, upper, prove, *, table=None):
    """Call the prover only after the prepared inputs fit the selected table."""
    result = {"input_range": None, "proof": None}
    if table is not None:
        result["quantized_input_range"] = None

    activation_inputs = prepare_activation_inputs(config, rng)
    if activation_inputs is None:
        return result

    input_range = check_input_range(activation_inputs, lower, upper)
    result["input_range"] = input_range
    if not input_range["within_range"]:
        return result

    quantized_inputs = quantize_activation_inputs(activation_inputs, config["framework"])
    if table is not None:
        if "cells" in table:
            integer_lower = table["cells"][0]["left"]
            integer_upper = table["cells"][-1]["right"] - 1
        else:
            integer_lower = table["rows"][0]["input_int"]
            integer_upper = table["rows"][-1]["input_int"]

        quantized_range = check_input_range(
            quantized_inputs, integer_lower, integer_upper, value_field="input_integers"
        )
        result["quantized_input_range"] = quantized_range
        if not quantized_range["within_range"]:
            return result
        quantized_inputs["table"] = table

        if config["framework"]["name"] == "th":
            input_integers = []
            for token in quantized_inputs["tokens"]:
                for layer in token["layers"]:
                    input_integers.extend(layer["input_integers"])

            conversion = build_input_conversion_ranges(input_integers, table)
            quantized_inputs["inputs_to_evaluate"] = conversion["inputs_to_evaluate"]
            quantized_inputs["conversion_ranges"] = conversion["conversion_ranges"]

    result["proof"] = prove(quantized_inputs)
    return result
