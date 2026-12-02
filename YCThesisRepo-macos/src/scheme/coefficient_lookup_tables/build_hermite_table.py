import json
from fractions import Fraction
from pathlib import Path

from config.reader import read_config

from .build_hermite_cell import build_hermite_cell


def build_hermite_table(
    start, stop, width, input_scale, output_scale, coefficient_scale, *, activation
):
    table = []
    # start and stop bound the whole table in scaled input units.
    for left in range(start, stop, width):
        # left and right bound the current cell in the same units.
        right = left + width
        cell = build_hermite_cell(
            left,
            right,
            input_scale,
            output_scale,
            coefficient_scale,
            activation=activation,
        )
        table.append(cell)
    return table


def export_coefficient_table(config_path):
    framework = read_config(config_path)["framework"]
    settings = {
        "activation": framework["activation"],
        "input_range": framework["input_range"],
        "interval": framework["interval"],
        "input_scale": framework["input_scale"],
        "output_scale": framework["output_scale"],
        "coefficient_scale": framework["coefficient_scale"],
    }
    input_scale = settings["input_scale"]
    start, stop, width = (
        int(Fraction(str(value)) * input_scale)
        for value in (*settings["input_range"], settings["interval"])
    )

    cells = build_hermite_table(
        start,
        stop,
        width,
        input_scale,
        settings["output_scale"],
        settings["coefficient_scale"],
        activation=settings["activation"],
    )
    table_path = Path(framework["coefficient_table_path"])
    table_path.parent.mkdir(parents=True, exist_ok=True)
    with table_path.open("w", encoding="utf-8") as table_file:
        json.dump({"settings": settings, "cells": cells}, table_file, indent=2)
        table_file.write("\n")
