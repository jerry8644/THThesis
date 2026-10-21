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


def detect_config_mode(config):
    new_fields = {"global", "local", "outer"}
    present = new_fields.intersection(config)

    # 三個新欄位都不存在，沿用舊模式
    if not present:
        return "legacy"

    # 只要出現任一新欄位，就必須填齊
    missing = new_fields - present
    if missing:
        raise ValueError(f"新模式缺少必要欄位：{', '.join(sorted(missing))}")

    # 新模式不得混用舊的格寬、倍率與範圍設定
    conflicting = {"scale_step", "scale_coeff", "input_range"}.intersection(config)

    if conflicting:
        raise ValueError(f"新模式不可包含舊欄位：{', '.join(sorted(conflicting))}")

    return "sectioned"
