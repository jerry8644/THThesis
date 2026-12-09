import json
import subprocess
from fractions import Fraction
from pathlib import Path

from activation_inputs.quantization import collect_input_integers
from tables.coefficient_lookup_tables.hermite.evaluate_hermite_table import evaluate_hermite_table


def check_hermite_representative(prepared_inputs, *, input_int):
    """Use one F08 result with YC's Halo2 constraints as a run_experiment callback."""
    result = prepared_inputs["representative_results"][input_int]
    return run_circuit_check({
        **_hermite_request(prepared_inputs),
        "input_int": input_int,
        "output": result["output"],
        "remainder": result["remainder"],
    })


def check_conversions(prepared_inputs):
    """Check all F09 conversions against their linked F13 representatives."""
    return run_circuit_check({
        **_hermite_request(prepared_inputs),
        "conversion_batch": _conversion_batch(prepared_inputs),
    })


def check_public_io(prepared_inputs):
    """Check each original input and output at its F12 public position."""
    return run_circuit_check(prepare_public_io_request(prepared_inputs))


def prepare_public_io_request(prepared_inputs):
    inputs = collect_input_integers(prepared_inputs)
    positions = prepared_inputs["circuit_layout"]["public_io"]["positions"]
    slots = _slots_per_row(positions)
    if inputs != [position["input_int"] for position in positions] or any(
        (position["row"], position["slot"]) != divmod(index, slots)
        for index, position in enumerate(positions)
    ):
        raise ValueError("The original positions do not match the F12 public layout")

    table = prepared_inputs["table"]
    outputs = {input_int: evaluate_hermite_table(input_int, table)["output"] for input_int in set(inputs)}
    pairs = [{"input": input_int, "output": outputs[input_int]} for input_int in inputs]
    return {
        **_hermite_request(prepared_inputs),
        "conversion_batch": _conversion_batch(prepared_inputs),
        "public_io": {"layout": {"slots": slots, "inputs": inputs}, "pairs": pairs},
    }


def prepare_hermite_batch_request(prepared_inputs):
    layout = prepared_inputs["circuit_layout"]
    request = _hermite_request(prepared_inputs)
    start, width = request["settings"]["start"], request["settings"]["width"]
    rows = []
    for token in prepared_inputs["tokens"]:
        for layer in token["layers"]:
            for input_int, result in zip(layer["input_integers"], layer["activation_results"], strict=True):
                index, offset = divmod(input_int - start, width)
                rows.append({"input": input_int, "index": index, "offset": offset, **result})
    return {
        **request,
        "rows": rows,
        "activation_slots": _slots_per_row(layout["activation_inputs"]["positions"]),
        "public_slots": _slots_per_row(layout["public_io"]["positions"]),
    }


def _conversion_batch(prepared_inputs):
    layout = prepared_inputs["circuit_layout"]
    results = prepared_inputs["representative_results"]
    ranges = prepared_inputs["conversion_ranges"]
    representative_positions = layout["activation_inputs"]["positions"]
    conversion_positions = layout["conversion_tables"]["positions"]
    representatives = [
        {"input": position["input_int"], **results[position["input_int"]]}
        for position in representative_positions
    ]
    conversions = []
    for range_id, interval in enumerate(ranges):
        representative = interval["representative"]
        for input_int in range(interval["start"], interval["end"] + 1):
            conversions.append({
                "range_id": range_id,
                "input": input_int,
                "representative": representative,
                "output": results[representative]["output"],
            })
    if [row["input"] for row in conversions] != [position["input_int"] for position in conversion_positions]:
        raise ValueError("The conversion ranges do not match the F12 layout")

    return {
        "representative_slots": _slots_per_row(representative_positions),
        "conversion_slots": _slots_per_row(conversion_positions),
        "representatives": representatives,
        "ranges": ranges,
        "conversions": conversions,
    }


def _slots_per_row(positions):
    return max((position["slot"] for position in positions), default=0) + 1


def _hermite_request(prepared_inputs):
    table = prepared_inputs["table"]
    # These settings come from the config used to build this very table.
    settings = table["settings"]
    input_scale = settings["input_scale"]
    start, stop, width = (
        Fraction(str(value)) * input_scale
        for value in (*settings["input_range"], settings["interval"])
    )
    if any(value.denominator != 1 for value in (start, stop, width)):
        raise ValueError("The configured Hermite bounds and width must be exact input integers")

    return {
        "settings": {
            "start": int(start),
            "stop": int(stop),
            "width": int(width),
            "input_scale": input_scale,
            "output_scale": settings["output_scale"],
            "coefficient_scale": settings["coefficient_scale"],
        },
        "cells": table["cells"],
        "layout_used_rows": prepared_inputs["circuit_layout"]["used_rows"],
    }


def run_circuit_check(request):
    manifest = Path(__file__).with_name("Cargo.toml")
    completed = subprocess.run(
        ["cargo", "run", "--locked", "--quiet", "--manifest-path", str(manifest)],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip() or "Halo2 check failed")
    return json.loads(completed.stdout)
