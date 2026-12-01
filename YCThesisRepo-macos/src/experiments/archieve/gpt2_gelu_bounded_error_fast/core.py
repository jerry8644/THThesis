"""Numerical and evaluation rules for the bounded local GELU error study."""
from dataclasses import dataclass
import math
import numpy as np
import torch
from native import bounded_add


@dataclass(frozen=True)
class Window:
    index: int
    begin: int
    end: int
    first_target: int


def windows(length, context=1024, stride=512):
    if not 1 <= stride < context or length < 2:
        raise ValueError('Require length >= 2 and 1 <= stride < context')
    previous_end = 1
    for index, begin in enumerate(range(0, length, stride)):
        end = min(begin + context, length)
        yield Window(index, begin, end, previous_end)
        previous_end = end
        if end == length:
            break


def directions(seed, window, layer, shape):
    # A separate reproducible stream per (replicate, window, layer); flattened
    # C-order indexes fix the position/channel mapping. Epsilon is absent.
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, window, layer])))
    return rng.integers(0, 2, size=shape, dtype=np.int8) * 2 - 1


def difference_residual(stored64, base64, difference):
    """Error-free TwoSum: exact stored-base is difference + residual.

    Both inputs are exact float32-to-float64 conversions. Float64 has enough
    exponent range to avoid overflow/underflow in these operations.
    """
    negative_base = -base64
    virtual = difference - stored64
    return (stored64 - (difference - virtual)) + (negative_base - virtual)


def exceeds_bound(stored64, base64, difference, epsilon):
    magnitude = np.abs(difference)
    overshoot = magnitude > epsilon
    edge = magnitude == epsilon
    if np.any(edge):
        hi = difference[edge]
        lo = difference_residual(stored64[edge], base64[edge], hi)
        overshoot[edge] |= ((hi > 0) & (lo > 0)) | ((hi < 0) & (lo < 0))
    return overshoot


def numpy_bounded_add(original, epsilon, signs):
    """Return stored float32 values and an exhaustive float64 difference audit.

    Addition and checking take place on CPU; the model remains float32 on its
    selected device. One inward float32 step repairs any rounded overshoot.
    Error-free TwoSum also detects residuals lost by float64 subtraction when
    the original and stored output have widely separated magnitudes.
    """
    if original.dtype != np.float32 or not np.isfinite(original).all():
        raise ValueError('GELU outputs must be finite float32')
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError('epsilon must be finite and nonnegative')
    base = original.astype(np.float64)
    with np.errstate(over='ignore'):
        stored = (base + epsilon * signs).astype(np.float32)
    stored64 = stored.astype(np.float64)
    difference = stored64 - base
    overshoot = exceeds_bound(stored64, base, difference, epsilon)
    repaired = int(np.count_nonzero(overshoot))
    if repaired:
        stored[overshoot] = np.nextafter(stored[overshoot], original[overshoot])
        stored64 = stored.astype(np.float64)
        difference = stored64 - base
    maximum = float(np.max(np.abs(difference)))
    if not np.isfinite(stored).all() or np.any(exceeds_bound(stored64, base, difference, epsilon)):
        raise AssertionError(f'Stored local error {maximum} exceeds {epsilon}')
    if np.any(difference * signs < 0):
        raise AssertionError('Stored perturbation has incorrect direction')
    # Retain an exact two-component representation of the maximum as well.
    maxima = np.abs(difference) == maximum
    residuals = difference_residual(stored64[maxima], base[maxima], difference[maxima])
    max_residual = float(np.max(residuals * np.sign(difference[maxima])))
    return stored, {'elements': original.size, 'zero_elements': int(np.count_nonzero(difference == 0)),
                    'max_actual_error': maximum, 'max_actual_error_residual': max_residual,
                    'repaired_elements': repaired}


class BoundedGELU(torch.nn.Module):
    def __init__(self, original, layer):
        super().__init__()
        self.original, self.layer = original, layer
        self.configure(0.0, 'none', None)

    def configure(self, epsilon, mode, seed):
        self.epsilon, self.mode, self.seed = epsilon, mode, seed
        self.window = 0
        self.stats = dict(elements=0, zero_elements=0, max_actual_error=0.0,
                          max_actual_error_residual=0.0, repaired_elements=0, calls=0)

    def forward(self, x):
        y = self.original(x)
        if y.dtype != torch.float32:
            raise AssertionError('Model activation is not float32')
        original = y.detach().cpu().numpy()
        if self.mode == 'random':
            signs = directions(self.seed, self.window, self.layer, original.shape)
        elif self.mode in ('positive', 'negative', 'none'):
            signs = -1 if self.mode == 'negative' else 1
        else:
            raise ValueError(self.mode)
        stored, audit = bounded_add(original, self.epsilon, signs)
        for key in ('elements', 'zero_elements', 'repaired_elements'):
            self.stats[key] += audit[key]
        pair = (audit['max_actual_error'], audit['max_actual_error_residual'])
        if pair > (self.stats['max_actual_error'], self.stats['max_actual_error_residual']):
            self.stats['max_actual_error'], self.stats['max_actual_error_residual'] = pair
        self.stats['calls'] += 1
        return torch.from_numpy(stored).to(y.device)


def condition_id(epsilon, mode, seed):
    # Shortest round-trip float spelling; distinct accepted floats cannot collide.
    return f'{float(epsilon)!r}_{mode}' + (f'_seed{seed}' if seed is not None else '')


def conditions(epsilons):
    yield (0.0, 'none', None)
    for epsilon in epsilons:
        for mode in ('positive', 'negative'):
            yield (epsilon, mode, None)
        for seed in range(10):
            yield (epsilon, 'random', seed)


def assigned_conditions(epsilons, shard_index=0, shard_count=1):
    if not 1 <= shard_count <= 60 or not 0 <= shard_index < shard_count:
        raise ValueError('Invalid condition shard')
    all_conditions = list(conditions(epsilons))
    # Each process verifies its own unchanged reference and zero gate. The
    # combined study counts zero once; all nonzero conditions are disjoint.
    return all_conditions[:1] + all_conditions[1:][shard_index::shard_count]


def relative_ppl(nll, reference_nll, count):
    return math.expm1((nll - reference_nll) / count) * 100
