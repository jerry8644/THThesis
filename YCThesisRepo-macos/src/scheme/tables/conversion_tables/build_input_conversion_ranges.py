from ..coefficient_lookup_tables.hermite.evaluate_hermite_table import evaluate_hermite_table
from .deduplicate_inputs import deduplicate_inputs


def build_input_conversion_ranges(input_integers, table):
    first_cell = table["cells"][0]
    start = first_cell["left"]
    width = first_cell["width"]

    # Group inputs by cell and integer output.
    groups = {}
    for input_int in sorted(deduplicate_inputs(input_integers)):
        output = evaluate_hermite_table(input_int, table)["output"]
        cell_index = (input_int - start) // width
        key = (cell_index, output)
        if key not in groups:
            groups[key] = []
        groups[key].append(input_int)

    # Keep one input per group and merge consecutive converted inputs.
    inputs_to_evaluate = []
    conversion_ranges = []
    for group in groups.values():
        representative = group[0]
        inputs_to_evaluate.append(representative)
        current_range = None

        for input_int in group[1:]:
            if current_range is not None and input_int == current_range["end"] + 1:
                current_range["end"] = input_int
            else:
                current_range = {
                    "start": input_int,
                    "end": input_int,
                    "representative": representative,
                }
                conversion_ranges.append(current_range)

    return {
        "inputs_to_evaluate": inputs_to_evaluate,
        "conversion_ranges": conversion_ranges,
    }
