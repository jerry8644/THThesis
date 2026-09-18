"""Fused float32 bounded perturbation with an exhaustive per-element audit.

The C++ kernel follows the original NumPy arithmetic, including the TwoSum
residual and a single inward nextafterf repair. Build flags explicitly prohibit
fast-math and fused multiply/add. GPT2_BOUNDED_THREADS defaults to one.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import numpy as np

_FLAGS = ['-std=c++17', '-O3', '-fno-fast-math', '-ffp-contract=off', '-pthread']
_BUILD_LOCK = threading.Lock()
_LIBRARY = None
_BUILD_INFO = None


class _Audit(ctypes.Structure):
    _fields_ = [('elements', ctypes.c_uint64),
                ('zero_elements', ctypes.c_uint64),
                ('repaired_elements', ctypes.c_uint64),
                ('max_actual_error', ctypes.c_double),
                ('max_actual_error_residual', ctypes.c_double),
                ('status', ctypes.c_int)]


def _library():
    global _LIBRARY, _BUILD_INFO
    with _BUILD_LOCK:
        if _LIBRARY is not None:
            return _LIBRARY
        source = Path(__file__).with_name('native.cpp')
        compiler = shutil.which('clang++')
        if compiler is None:
            raise RuntimeError('clang++ is required to build the bounded-add kernel')
        version = subprocess.check_output([compiler, '--version'], text=True).splitlines()[0]
        flags = _FLAGS + (['-dynamiclib'] if sys.platform == 'darwin' else ['-shared', '-fPIC'])
        digest = hashlib.sha256(source.read_bytes() + repr((compiler, version, flags)).encode()).hexdigest()[:20]
        cache = source.parent / '__pycache__'
        cache.mkdir(exist_ok=True)
        library_path = cache / ('bounded_add_' + digest + ('.dylib' if sys.platform == 'darwin' else '.so'))
        if not library_path.exists():
            temporary = library_path.with_name(library_path.name + f'.{os.getpid()}.tmp')
            try:
                subprocess.run([compiler, *flags, str(source), '-o', str(temporary)],
                               check=True, capture_output=True, text=True)
                os.replace(temporary, library_path)
            finally:
                temporary.unlink(missing_ok=True)
        lib = ctypes.CDLL(str(library_path))
        lib.bounded_add_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.c_int, ctypes.c_double, ctypes.c_size_t,
                                       ctypes.c_uint, ctypes.POINTER(_Audit)]
        lib.bounded_add_f32.restype = ctypes.c_int
        _LIBRARY = lib
        _BUILD_INFO = {'compiler': compiler, 'compiler_version': version, 'flags': flags,
                       'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                       'library_sha256': hashlib.sha256(library_path.read_bytes()).hexdigest(),
                       'library': str(library_path), 'kernel': 'fused_cpp_bounded_add_v1'}
        return lib


def _threads():
    try:
        count = int(os.environ.get('GPT2_BOUNDED_THREADS', '1'))
    except ValueError as exc:
        raise ValueError('GPT2_BOUNDED_THREADS must be an integer from 1 to 256') from exc
    if not 1 <= count <= 256:
        raise ValueError('GPT2_BOUNDED_THREADS must be an integer from 1 to 256')
    return count


def build_info():
    """Return compiler provenance and the current requested worker count."""
    _library()
    return {**_BUILD_INFO, 'threads': _threads()}


def bounded_add(original, epsilon, signs):
    """Return stored float32 values and the same audit fields as core.bounded_add.

    ``signs`` is either scalar +1/-1 or an int8 array of the same shape.
    Non-contiguous arrays are safely copied before crossing the C boundary.
    """
    if not isinstance(original, np.ndarray) or original.dtype != np.float32:
        raise ValueError('GELU outputs must be finite float32')
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError('epsilon must be finite and nonnegative')
    if original.size == 0:
        raise ValueError('zero-size array has no maximum')
    original_shape = original.shape
    base = np.ascontiguousarray(original)
    if np.isscalar(signs):
        if signs not in (-1, 1):
            raise ValueError('signs must be +1 or -1')
        scalar_sign, sign_array = int(signs), None
    else:
        if not isinstance(signs, np.ndarray) or signs.dtype != np.int8 or signs.shape != original_shape:
            raise ValueError('signs must be an int8 array with the same shape as original')
        scalar_sign, sign_array = 1, np.ascontiguousarray(signs)
    output = np.empty_like(base)
    audit = _Audit()
    status = _library().bounded_add_f32(
        base.ctypes.data, output.ctypes.data,
        sign_array.ctypes.data if sign_array is not None else None,
        scalar_sign, epsilon, base.size, _threads(), ctypes.byref(audit))
    if status == 1:
        raise ValueError('GELU outputs must be finite float32')
    if status == 2:
        raise AssertionError(f'Stored local error {audit.max_actual_error} exceeds {epsilon}')
    if status == 3:
        raise AssertionError('Stored perturbation has incorrect direction')
    if status == 4:
        raise ValueError('signs must be +1 or -1')
    if status:
        raise RuntimeError(f'Native bounded-add failed with status {status}')
    return output.reshape(original_shape), {
        'elements': int(audit.elements),
        'zero_elements': int(audit.zero_elements),
        'max_actual_error': float(audit.max_actual_error),
        'max_actual_error_residual': float(audit.max_actual_error_residual),
        'repaired_elements': int(audit.repaired_elements),
    }
