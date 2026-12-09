from activation_inputs.quantization import collect_input_integers
from activation_inputs.runner import check_and_quantize_inputs
from experiments.runner import main, prepare_halo2_input
from proving.circuit_layout.runner import add_circuit_layout
from proving.halo2.runner import prepare_public_io_request
from tables.coefficient_lookup_tables.hermite.evaluate_hermite_table import evaluate_hermite_table
from tables.conversion_tables.deduplicate_inputs import deduplicate_inputs


def prepare_experiment_input(config, inputs, table):
    experiment = config.get("experiment")
    if experiment is None:
        return prepare_halo2_input(config, inputs, table)
    if experiment != {"case": "input_only"} or config["framework"]["name"] != "th":
        raise ValueError("the input_only experiment requires TH")

    framework = config["framework"]
    lower, upper = table["settings"]["input_range"]
    prepared, _, _ = check_and_quantize_inputs(inputs, framework, lower, upper, table=table)
    representatives = sorted(deduplicate_inputs(collect_input_integers(prepared)))
    prepared.update(
        table=table,
        inputs_to_evaluate=representatives,
        conversion_ranges=[],
        representative_results={value: evaluate_hermite_table(value, table) for value in representatives},
    )
    add_circuit_layout(prepared, framework)
    request = prepare_public_io_request(prepared)
    # Keep the configured circuit width even though this experiment has no conversions.
    request["conversion_batch"]["conversion_slots"] = framework["conversion_per_row"]
    return request, prepared["circuit_layout"]


if __name__ == "__main__":
    raise SystemExit(main(prepare_input=prepare_experiment_input))
