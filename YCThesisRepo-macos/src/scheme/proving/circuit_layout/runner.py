from .placement import _plan_direct_map_layout, _plan_hermite_layout, _plan_representative_layout


def add_circuit_layout(prepared_inputs, framework):
    if "range_table_entry_count" in framework or "direct_map_per_row" in framework:
        prepared_inputs["circuit_layout"] = plan_circuit_layout(prepared_inputs, framework)


def plan_circuit_layout(prepared_inputs, framework):
    framework_name = framework["name"]
    if framework_name == "th":
        layout = _plan_representative_layout(prepared_inputs, framework)
    elif framework_name == "yc":
        layout = _plan_hermite_layout(prepared_inputs, framework)
    elif framework_name in ("zktorch", "zktorch_direct_map"):
        layout = _plan_direct_map_layout(prepared_inputs, framework)
    else:
        raise ValueError(f"Circuit layout is not implemented for framework {framework_name!r}")

    layout["used_rows"] = max(group["rows"] for group in layout.values())
    return layout
