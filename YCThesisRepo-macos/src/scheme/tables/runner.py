from .coefficient_lookup_tables.direct_map.write_direct_map_table import write_direct_map_table
from .coefficient_lookup_tables.hermite.build_hermite_table import write_coefficient_table


def write_experiment_table(config):
    framework_name = config["framework"]["name"]
    if framework_name in ("th", "yc"):
        return write_coefficient_table(config)
    if framework_name in ("zktorch", "zktorch_direct_map"):
        return write_direct_map_table(config)
    raise ValueError(f"Experiment preparation is not implemented for framework {framework_name!r}")
