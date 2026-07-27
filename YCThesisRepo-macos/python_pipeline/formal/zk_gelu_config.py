"""Backward-compatible import names for the generic activation config."""

try:
    from .zk_activation_config import (
        DEFAULT_CONFIG_PATH,
        get_float,
        get_int,
        input_range,
        load_zk_activation_config,
        validate_activation_config,
    )
except ImportError:
    from zk_activation_config import (
        DEFAULT_CONFIG_PATH,
        get_float,
        get_int,
        input_range,
        load_zk_activation_config,
        validate_activation_config,
    )


load_zk_gelu_config = load_zk_activation_config

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "get_float",
    "get_int",
    "input_range",
    "load_zk_activation_config",
    "load_zk_gelu_config",
    "validate_activation_config",
]
