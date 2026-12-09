import json

from activation_inputs.runner import check_and_quantize_inputs, prepare_activation_inputs
from activation_outputs.runner import evaluate_activations
from config.reader import read_config
from tables.runner import write_experiment_table

from .circuit_layout.runner import add_circuit_layout


def prepare_experiment(config_path):
    return write_experiment_table(read_config(config_path))


def run_experiment(config_path, rng, prove):
    return run_configured_experiment(read_config(config_path), rng, prove)


def run_configured_experiment(config, rng, prove):
    table_path = write_experiment_table(config)
    with table_path.open(encoding="utf-8") as table_file:
        table = json.load(table_file)
    lower, upper = table["settings"]["input_range"]
    return run_proof(config, rng, lower, upper, prove, table=table)


def run_proof(config, rng, lower, upper, prove, *, table):
    """Call the prover only after the prepared inputs fit the selected table."""
    activation_inputs = prepare_activation_inputs(config, rng)
    quantized_inputs, input_range, quantized_range = prepare_circuit_inputs(
        config, activation_inputs, table, lower, upper
    )
    proof = prove(quantized_inputs)
    return {"input_range": input_range, "proof": proof, "quantized_input_range": quantized_range}


def prepare_circuit_inputs(config, activation_inputs, table, lower, upper):
    """Prepare one framework's circuit from an already selected input batch."""
    framework = config["framework"]
    quantized_inputs, input_range, quantized_range = check_and_quantize_inputs(
        activation_inputs, framework, lower, upper, table=table
    )

    quantized_inputs["table"] = table
    evaluate_activations(quantized_inputs, table, framework)
    add_circuit_layout(quantized_inputs, framework)
    return quantized_inputs, input_range, quantized_range
