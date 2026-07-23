import json
from pathlib import Path


DEFAULT_CONFIG_PATH = Path("zk_wsl_project/zk_gelu_config.json")


def load_zk_gelu_config(path=None):
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def get_int(config, rust_name, python_name=None):
    key = python_name or rust_name
    return int(config[key])


def get_float(config, key):
    return float(config[key])


def input_range(config):
    low, high = config["input_range"]
    return float(low), float(high)
