import json
import subprocess
from fractions import Fraction
from pathlib import Path


def check_hermite_representative(prepared_inputs, *, input_int, k):
    """Use one F08 result with YC's Halo2 constraints as a run_experiment callback."""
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

    result = prepared_inputs["representative_results"][input_int]
    request = {
        "settings": {
            "start": int(start),
            "stop": int(stop),
            "width": int(width),
            "input_scale": input_scale,
            "output_scale": settings["output_scale"],
            "coefficient_scale": settings["coefficient_scale"],
        },
        "cells": table["cells"],
        "input_int": input_int,
        "output": result["output"],
        "remainder": result["remainder"],
        "layout_used_rows": prepared_inputs["circuit_layout"]["used_rows"],
        "k": k,
    }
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
