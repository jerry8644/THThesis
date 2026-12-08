from activation_inputs.quantization import collect_input_integers


def _plan_representative_layout(prepared_inputs, framework):
    return {
        "activation_inputs": _plan_activation_inputs(
            prepared_inputs["inputs_to_evaluate"], framework
        ),
        "conversion_tables": _plan_conversion_tables(
            prepared_inputs["conversion_ranges"], framework
        ),
        "coefficient_lookup_tables": _plan_coefficient_lookup_tables(
            prepared_inputs["table"]["cells"], framework, disabled_rows=1
        ),
        "public_io": _plan_public_io(collect_input_integers(prepared_inputs), framework),
        "range_table": _plan_range_table(framework),
    }


def _plan_hermite_layout(prepared_inputs, framework):
    original_inputs = collect_input_integers(prepared_inputs)
    return {
        "activation_inputs": _plan_activation_inputs(original_inputs, framework),
        "coefficient_lookup_tables": _plan_coefficient_lookup_tables(
            prepared_inputs["table"]["cells"], framework, disabled_rows=0
        ),
        "public_io": _plan_public_io(original_inputs, framework),
        "range_table": _plan_range_table(framework),
    }


def _plan_direct_map_layout(prepared_inputs, framework):
    original_inputs = collect_input_integers(prepared_inputs)
    return {
        "activation_inputs": _plan_activation_inputs(original_inputs, framework),
        "direct_map": _plan_direct_map(prepared_inputs["table"]["rows"], framework),
    }


def _plan_activation_inputs(input_integers, framework):
    return _plan_group(input_integers, framework["activation_per_row"])


def _plan_conversion_tables(conversion_ranges, framework):
    conversion_inputs = []
    for interval in conversion_ranges:
        conversion_inputs.extend(range(interval["start"], interval["end"] + 1))
    return _plan_group(conversion_inputs, framework["conversion_per_row"])


def _plan_coefficient_lookup_tables(coefficient_cells, framework, *, disabled_rows):
    items_per_row = framework["coefficient_lookup_table_per_row"]
    coefficient_cell_indices = [None] * (disabled_rows * items_per_row)
    coefficient_cell_indices.extend(range(len(coefficient_cells)))
    return _plan_group(coefficient_cell_indices, items_per_row, item_key="cell_index")


def _plan_public_io(original_inputs, framework):
    return _plan_group(original_inputs, framework["public_io_per_row"])


def _plan_range_table(framework):
    range_table_entries = range(framework["range_table_entry_count"])
    return _plan_group(range_table_entries, framework["range_table_per_row"], item_key="entry_index")


def _plan_direct_map(direct_map_rows, framework):
    return _plan_group(
        range(len(direct_map_rows)), framework["direct_map_per_row"], item_key="entry_index"
    )


def _plan_group(items, items_per_row, *, item_key="input_int"):
    return {
        "positions": _place_inputs(items, items_per_row, item_key=item_key),
        "rows": _count_rows(len(items), items_per_row),
    }


def _count_rows(item_count, items_per_row):
    return (item_count + items_per_row - 1) // items_per_row


def _place_inputs(items, items_per_row, *, item_key="input_int"):
    positions = []
    for index, item in enumerate(items):
        row, slot = divmod(index, items_per_row)
        positions.append({item_key: item, "row": row, "slot": slot})
    return positions
