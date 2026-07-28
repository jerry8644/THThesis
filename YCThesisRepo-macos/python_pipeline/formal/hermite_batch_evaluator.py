"""Circuit-faithful batched fixed-point Hermite evaluation."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
from typing import Any

import numpy as np

try:
    from .activation_spec import resolve_activation
    from .gen_activation_params import validate_lut
    from .zk_activation_config import validate_activation_config
except ImportError:
    from activation_spec import resolve_activation
    from gen_activation_params import validate_lut
    from zk_activation_config import validate_activation_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]
NATIVE_SOURCE = (
    PROJECT_ROOT / "python_pipeline" / "native" / "hermite_eval.cpp"
)


@dataclass(frozen=True)
class FixedHermiteResult:
    output: np.ndarray
    output_int: np.ndarray
    remainder_int: np.ndarray


def _native_library_path() -> Path:
    source_hash = hashlib.sha256(NATIVE_SOURCE.read_bytes()).hexdigest()[:16]
    suffix = ".dylib" if platform.system() == "Darwin" else ".so"
    return (
        PROJECT_ROOT
        / ".cache"
        / "native"
        / f"hermite_eval_{source_hash}{suffix}"
    )


def _compile_native_library(output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    compiler = os.environ.get("CXX", "clang++")
    command = [
        compiler,
        "-std=c++17",
        "-O3",
        "-fPIC",
        str(NATIVE_SOURCE),
    ]
    if platform.system() == "Darwin":
        command.extend(["-dynamiclib", "-o", str(temporary)])
    else:
        command.extend(["-shared", "-o", str(temporary)])
    subprocess.run(command, check=True, capture_output=True, text=True)
    temporary.replace(output)


def _load_native_function():
    library_path = _native_library_path()
    if not library_path.is_file():
        _compile_native_library(library_path)
    library = ctypes.CDLL(str(library_path))
    function = library.evaluate_hermite_fixed
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    function.restype = ctypes.c_int
    return library, function


class CircuitFaithfulHermiteEvaluator:
    """Evaluate a validated LUT using the circuit's exact integer identity."""

    def __init__(self, config: dict[str, Any], lut: list[dict[str, Any]]):
        self.config = validate_activation_config(config)
        activation = resolve_activation(
            self.config["target_activation"],
            self.config,
        )
        validate_lut(lut, self.config, activation)
        self.lut = lut
        self.scale_in = int(self.config["scale_in"])
        self.scale_step = int(self.config["scale_step"])
        self.bias = int(self.config["bias"])
        self.low, self.high = map(float, self.config["input_range"])
        self._value_left = np.ascontiguousarray(
            [row["fixed_val_l"] for row in lut],
            dtype=np.int64,
        )
        self._slope_left = np.ascontiguousarray(
            [row["fixed_slope_l"] for row in lut],
            dtype=np.int64,
        )
        self._value_right = np.ascontiguousarray(
            [row["fixed_val_r"] for row in lut],
            dtype=np.int64,
        )
        self._slope_right = np.ascontiguousarray(
            [row["fixed_slope_r"] for row in lut],
            dtype=np.int64,
        )
        self._native_library, self._native_function = _load_native_function()

    @classmethod
    def from_files(
        cls,
        config_path: str | Path,
        lut_path: str | Path | None = None,
    ) -> "CircuitFaithfulHermiteEvaluator":
        with Path(config_path).open("r", encoding="utf-8-sig") as handle:
            config = json.load(handle)
        selected_lut = Path(
            lut_path
            or config.get("python_lut_path")
            or config["lut_path"]
        )
        with selected_lut.open("r", encoding="utf-8-sig") as handle:
            lut = json.load(handle)
        return cls(config, lut)

    def evaluate_fixed(self, values: np.ndarray) -> FixedHermiteResult:
        original = np.asarray(values)
        shape = original.shape
        flat = np.ascontiguousarray(original, dtype=np.float32).reshape(-1)
        output = np.empty(flat.shape, dtype=np.float32)
        output_int = np.empty(flat.shape, dtype=np.int64)
        remainder_int = np.empty(flat.shape, dtype=np.uint64)
        bad_index = ctypes.c_uint64(0)

        status = self._native_function(
            flat.ctypes.data,
            flat.size,
            self.scale_in,
            self.scale_step,
            self.bias,
            self._value_left.ctypes.data,
            self._slope_left.ctypes.data,
            self._value_right.ctypes.data,
            self._slope_right.ctypes.data,
            len(self.lut),
            output.ctypes.data,
            output_int.ctypes.data,
            remainder_int.ctypes.data,
            ctypes.byref(bad_index),
        )
        if status:
            position = int(bad_index.value)
            value = float(flat[position])
            if status == 1:
                raise ValueError(
                    f"input at flat index {position} ({value}) is outside "
                    f"LUT domain [{self.low}, {self.high})"
                )
            if status == 2:
                raise ValueError(
                    f"input at flat index {position} is non-finite: {value}"
                )
            raise OverflowError(
                f"fixed-point Hermite output overflow at flat index {position}"
            )
        return FixedHermiteResult(
            output=output.reshape(shape),
            output_int=output_int.reshape(shape),
            remainder_int=remainder_int.reshape(shape),
        )

    def evaluate_numpy(self, values: np.ndarray) -> np.ndarray:
        return self.evaluate_fixed(values).output

    def evaluate_tensor(self, values):
        import torch

        if not isinstance(values, torch.Tensor):
            raise TypeError("values must be a torch.Tensor")
        cpu_values = values.detach().to(
            device="cpu",
            dtype=torch.float32,
        ).contiguous()
        output = self.evaluate_numpy(cpu_values.numpy())
        return torch.from_numpy(output).to(device=values.device)
