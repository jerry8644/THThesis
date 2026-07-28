"""Mergeable metrics for paired model-evaluation records."""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
from pathlib import Path
import platform
import struct
import subprocess
from typing import Any, Iterable
import zlib

import numpy as np


METRIC_SCHEMA_VERSION = "silu-swiglu-metrics-v2"
BOUNDARY_NAMES = (
    "silu_local",
    "silu_accumulated",
    "swiglu_product",
    "mlp_output",
    "logits",
)
LAYER_BOUNDARY_NAMES = BOUNDARY_NAMES[:-1]
HISTOGRAM_EDGES = np.concatenate(
    (
        np.asarray([0.0], dtype=np.float64),
        np.geomspace(1e-12, 1e6, 181, dtype=np.float64),
    )
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
NATIVE_SOURCE = PROJECT_ROOT / "python_pipeline" / "native" / "error_metrics.cpp"
_NATIVE_BINDING = None
LAYER_METRIC_MAGIC = b"SLM2"


def _native_library_path() -> Path:
    source_hash = hashlib.sha256(NATIVE_SOURCE.read_bytes()).hexdigest()[:16]
    suffix = ".dylib" if platform.system() == "Darwin" else ".so"
    return (
        PROJECT_ROOT
        / ".cache"
        / "native"
        / f"error_metrics_{source_hash}{suffix}"
    )


def _native_function():
    global _NATIVE_BINDING
    if _NATIVE_BINDING is not None:
        return _NATIVE_BINDING
    library_path = _native_library_path()
    if not library_path.is_file():
        library_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = library_path.with_suffix(
            library_path.suffix + ".tmp"
        )
        compiler = os.environ.get("CXX", "clang++")
        command = [
            compiler,
            "-std=c++17",
            "-O3",
            "-pthread",
            "-fPIC",
            str(NATIVE_SOURCE),
        ]
        if platform.system() == "Darwin":
            command.extend(["-dynamiclib", "-o", str(temporary)])
        else:
            command.extend(["-shared", "-o", str(temporary)])
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
        temporary.replace(library_path)
    library = ctypes.CDLL(str(library_path))
    function = library.accumulate_error_metrics
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    function.restype = ctypes.c_int
    _NATIVE_BINDING = (library, function)
    return _NATIVE_BINDING


def empty_error_state() -> dict[str, Any]:
    return {
        "count": 0,
        "sum_abs": 0.0,
        "sum_squared_error": 0.0,
        "sum_reference_squared": 0.0,
        "sum_candidate_squared": 0.0,
        "sum_cross_product": 0.0,
        "max_abs": 0.0,
        "histogram": [0] * (len(HISTOGRAM_EDGES) - 1),
        "histogram_overflow": 0,
    }


def pack_layer_error_states(
    layers: list[dict[str, Any]],
) -> bytes:
    header = struct.pack(
        "<4sIII",
        LAYER_METRIC_MAGIC,
        len(layers),
        len(LAYER_BOUNDARY_NAMES),
        len(HISTOGRAM_EDGES) - 1,
    )
    chunks = [header]
    for layer in layers:
        if set(layer) != set(LAYER_BOUNDARY_NAMES):
            raise ValueError("cannot pack incomplete layer metrics")
        for boundary in LAYER_BOUNDARY_NAMES:
            state = layer[boundary]
            histogram = [int(value) for value in state["histogram"]]
            if len(histogram) != len(HISTOGRAM_EDGES) - 1:
                raise ValueError("cannot pack incompatible histogram")
            chunks.append(
                struct.pack(
                    "<Q6dQ",
                    int(state["count"]),
                    float(state["sum_abs"]),
                    float(state["sum_squared_error"]),
                    float(state["sum_reference_squared"]),
                    float(state["sum_candidate_squared"]),
                    float(state["sum_cross_product"]),
                    float(state["max_abs"]),
                    int(state["histogram_overflow"]),
                )
            )
            chunks.append(
                struct.pack(
                    f"<{len(histogram)}Q",
                    *histogram,
                )
            )
    return zlib.compress(b"".join(chunks), level=9)


def unpack_layer_error_states(payload: bytes) -> list[dict[str, Any]]:
    raw = zlib.decompress(payload)
    header_size = struct.calcsize("<4sIII")
    if len(raw) < header_size:
        raise ValueError("layer metric payload is truncated")
    magic, layer_count, boundary_count, histogram_count = struct.unpack_from(
        "<4sIII",
        raw,
        0,
    )
    if magic != LAYER_METRIC_MAGIC:
        raise ValueError("layer metric payload has the wrong magic")
    if boundary_count != len(LAYER_BOUNDARY_NAMES):
        raise ValueError("layer metric boundary count mismatch")
    if histogram_count != len(HISTOGRAM_EDGES) - 1:
        raise ValueError("layer metric histogram count mismatch")
    state_size = struct.calcsize("<Q6dQ")
    histogram_size = struct.calcsize(f"<{histogram_count}Q")
    expected = header_size + layer_count * boundary_count * (
        state_size + histogram_size
    )
    if len(raw) != expected:
        raise ValueError("layer metric payload size mismatch")
    offset = header_size
    layers: list[dict[str, Any]] = []
    for _layer in range(layer_count):
        layer: dict[str, Any] = {}
        for boundary in LAYER_BOUNDARY_NAMES:
            values = struct.unpack_from("<Q6dQ", raw, offset)
            offset += state_size
            histogram = list(
                struct.unpack_from(
                    f"<{histogram_count}Q",
                    raw,
                    offset,
                )
            )
            offset += histogram_size
            layer[boundary] = {
                "count": int(values[0]),
                "sum_abs": values[1],
                "sum_squared_error": values[2],
                "sum_reference_squared": values[3],
                "sum_candidate_squared": values[4],
                "sum_cross_product": values[5],
                "max_abs": values[6],
                "histogram": histogram,
                "histogram_overflow": int(values[7]),
            }
        layers.append(layer)
    return layers


def update_error_state(
    state: dict[str, Any],
    candidate: np.ndarray,
    reference: np.ndarray,
    *,
    workers: int = 1,
) -> None:
    if isinstance(workers, bool) or int(workers) != workers or workers <= 0:
        raise ValueError("workers must be a positive integer")
    candidate_array = np.asarray(candidate, dtype=np.float32).reshape(-1)
    reference_array = np.asarray(reference, dtype=np.float32).reshape(-1)
    if candidate_array.shape != reference_array.shape:
        raise ValueError(
            "candidate and reference must contain the same number of values"
        )
    if candidate_array.size == 0:
        return
    if not np.isfinite(candidate_array).all():
        raise ValueError("candidate contains non-finite values")
    if not np.isfinite(reference_array).all():
        raise ValueError("reference contains non-finite values")

    candidate_array = np.ascontiguousarray(candidate_array)
    reference_array = np.ascontiguousarray(reference_array)
    sums = np.zeros(5, dtype=np.float64)
    maximum = ctypes.c_double(0.0)
    histogram = np.zeros(
        len(HISTOGRAM_EDGES) - 1,
        dtype=np.uint64,
    )
    overflow = ctypes.c_uint64(0)
    bad_index = ctypes.c_uint64(0)
    _library, function = _native_function()
    status = function(
        candidate_array.ctypes.data,
        reference_array.ctypes.data,
        candidate_array.size,
        HISTOGRAM_EDGES.ctypes.data,
        len(HISTOGRAM_EDGES),
        sums.ctypes.data,
        ctypes.byref(maximum),
        histogram.ctypes.data,
        ctypes.byref(overflow),
        int(workers),
        ctypes.byref(bad_index),
    )
    if status == 1:
        raise ValueError(
            "candidate or reference contains a non-finite value at "
            f"flat index {int(bad_index.value)}"
        )
    if status:
        raise RuntimeError(f"native error metrics failed with status {status}")
    state["count"] += int(candidate_array.size)
    state["sum_abs"] += float(sums[0])
    state["sum_squared_error"] += float(sums[1])
    state["sum_reference_squared"] += float(sums[2])
    state["sum_candidate_squared"] += float(sums[3])
    state["sum_cross_product"] += float(sums[4])
    state["max_abs"] = max(float(state["max_abs"]), maximum.value)
    state["histogram"] = [
        int(left) + int(right)
        for left, right in zip(state["histogram"], histogram.tolist())
    ]
    state["histogram_overflow"] += int(overflow.value)


def merge_error_states(
    states: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    merged = empty_error_state()
    for state in states:
        for key in (
            "count",
            "sum_abs",
            "sum_squared_error",
            "sum_reference_squared",
            "sum_candidate_squared",
            "sum_cross_product",
        ):
            merged[key] += state[key]
        merged["max_abs"] = max(
            float(merged["max_abs"]),
            float(state["max_abs"]),
        )
        if len(state["histogram"]) != len(merged["histogram"]):
            raise ValueError("incompatible metric histogram")
        merged["histogram"] = [
            int(left) + int(right)
            for left, right in zip(
                merged["histogram"],
                state["histogram"],
            )
        ]
        merged["histogram_overflow"] += int(
            state["histogram_overflow"]
        )
    return merged


def _histogram_percentile(
    state: dict[str, Any],
    percentile: float,
) -> float:
    count = int(state["count"])
    if count <= 0:
        return float("nan")
    if float(state["max_abs"]) == 0.0:
        return 0.0
    target = max(1, math.ceil(percentile / 100.0 * count))
    cumulative = 0
    for index, bin_count in enumerate(state["histogram"]):
        cumulative += int(bin_count)
        if cumulative >= target:
            return float(
                min(HISTOGRAM_EDGES[index + 1], state["max_abs"])
            )
    return float(state["max_abs"])


def summarize_error_state(state: dict[str, Any]) -> dict[str, Any]:
    count = int(state["count"])
    if count <= 0:
        raise ValueError("cannot summarize an empty error state")
    sum_squared_error = float(state["sum_squared_error"])
    reference_norm_squared = float(state["sum_reference_squared"])
    candidate_norm_squared = float(state["sum_candidate_squared"])
    denominator = math.sqrt(
        reference_norm_squared * candidate_norm_squared
    )
    cosine_similarity = (
        float(state["sum_cross_product"]) / denominator
        if denominator
        else (1.0 if sum_squared_error == 0.0 else 0.0)
    )
    return {
        "count": count,
        "mean_abs": float(state["sum_abs"]) / count,
        "median_abs": _histogram_percentile(state, 50.0),
        "max_abs": float(state["max_abs"]),
        "rmse": math.sqrt(sum_squared_error / count),
        "reference_rms": math.sqrt(reference_norm_squared / count),
        "p95_abs": _histogram_percentile(state, 95.0),
        "p99_abs": _histogram_percentile(state, 99.0),
        "p999_abs": _histogram_percentile(state, 99.9),
        "relative_l2": (
            math.sqrt(sum_squared_error / reference_norm_squared)
            if reference_norm_squared
            else (0.0 if sum_squared_error == 0.0 else float("inf"))
        ),
        # Independent chunk sums can move a mathematically bounded cosine
        # a few ulps outside [-1, 1]. Keep the serialized metric physical.
        "cosine_similarity": max(-1.0, min(1.0, cosine_similarity)),
        "percentile_method": (
            "deterministic log-histogram, 10 bins per decade"
        ),
    }


def json_finite(value: Any, *, path: str = "root") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            json_finite(child, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            json_finite(child, path=f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite metric at {path}: {value}")
