"""Independent two-row audit. Does not import the experiment's implementation.

Run from any directory with THThesis/.venv/bin/python.
Only writes audit_results.json next to this script; source results are read-only.
"""
import csv
import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.special import erf

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'results/gelu_uniform_hermite_mae/2026-09-09-v2'
mp.mp.dps = 100


def phi(x):
    return mp.exp(-x*x/2) / mp.sqrt(2*mp.pi)


def Phi(x):
    return (1 + mp.erf(x/mp.sqrt(2))) / 2


def f(x):
    return x*Phi(x)


def fp(x):
    return Phi(x) + x*phi(x)


def F(x):
    return ((x*x-1)*Phi(x) + x*phi(x))/2


def coefficients(a, b):
    # Solve endpoint value/slope constraints in powers of s = x-a.
    h = b-a
    A, B = f(a), fp(a)
    D = (fp(b)+B)/h**2 - 2*(f(b)-A)/h**3
    C = 3*(f(b)-A)/h**2 - (2*B+fp(b))/h
    return A, B, C, D


def hermite(x, a, c):
    s = x-a
    A, B, C, D = c
    return A+s*(B+s*(C+s*D))


def txt(x):
    return mp.nstr(x, 105)


saved = {int(r['interval']): r for r in csv.DictReader(
    (SOURCE/'pooled_interval_stats.csv').open())}
results = {}
for j in (256, 260):
    a = mp.mpf(saved[j]['left'])
    b = a+mp.mpf('.25')
    h = b-a
    c = coefficients(a, b)
    error = lambda x: abs(hermite(x, a, c)-f(x))
    # Direct original erf formula, tanh-sinh quadrature (different from source).
    integral = mp.quad(error, [a, (a+b)/2, b], method='tanh-sinh')
    uniform = integral/h
    # Independent antiderivative check. f'''' has no zeros in either interval.
    # f'''' = (-x^4+7x^2-4)*phi(x); roots are about +/-0.792, +/-2.524.
    int_H = h*(f(a)+f(b))/2 + h*h*(fp(a)-fp(b))/12
    closed = abs(int_H-(F(b)-F(a)))/h
    with mp.workdps(60):
        c60 = coefficients(a, b)
        lower_precision = mp.quad(
            lambda x: abs(hermite(x, a, c60)-f(x)), [a, b])/h
    points = []
    for t in map(mp.mpf, ['0', '.25', '.5', '.75', '1']):
        x = a+h*t
        points.append({'x': txt(x), 't': txt(t), 'f': txt(f(x)),
                       'H': txt(hermite(x, a, c)), 'abs_error': txt(error(x))})
    results[j] = {
        'left': txt(a), 'right': txt(b), 'saved': saved[j],
        'endpoint_values_slopes': {k: txt(v) for k, v in
            [('f_a', f(a)), ('fp_a', fp(a)), ('f_b', f(b)), ('fp_b', fp(b))]},
        'polynomial_coefficients_in_x_minus_a': list(map(txt, c)),
        'uniform_integral': txt(integral), 'uniform_recomputed': txt(uniform),
        'uniform_closed_form': txt(closed),
        'uniform_abs_difference_saved': txt(abs(uniform-mp.mpf(saved[j]['uniform_interval_mae']))),
        'uniform_abs_difference_closed': txt(abs(uniform-closed)),
        'uniform_abs_difference_60_100_digits': txt(abs(uniform-lower_precision)),
        'illustration_points': points,
    }
    assert abs(uniform-mp.mpf(saved[j]['uniform_interval_mae'])) < mp.mpf('1e-90')
    assert abs(uniform-closed) < mp.mpf('1e-90')
    print(f'Uniform interval {j}: {mp.nstr(uniform, 25)}', flush=True)

# All original inputs, preserving every occurrence. No resampling/deduplication.
# Float32 -> float64 conversion is exact; function evaluation is binary64.
counts = {j: 0 for j in results}
sums = {j: [] for j in results}
calibration = {j: [] for j in results}
layer_counts = {j: {} for j in results}
layer_sums = {j: {} for j in results}
raw_total = 0
paths = sorted((SOURCE/'raw').glob('sample_*.npz'))
assert len(paths) == 100
for file_index, path in enumerate(paths):
    with np.load(path, allow_pickle=False) as z:
        assert len(z.files) == 12
        for key in z.files:
            original = z[key]
            assert original.dtype == np.float32 and np.isfinite(original).all()
            raw_total += original.size
            for j, row in results.items():
                a, b = float(row['left']), float(row['right'])
                x = original[(original >= a) & (original < b)].astype(np.float64)
                if not x.size:
                    continue
                A, B, C, D = map(float, row['polynomial_coefficients_in_x_minus_a'])
                s = x-a
                H = A+s*(B+s*(C+s*D))
                actual = x*(1+erf(x/np.sqrt(2.0)))/2
                e = np.abs(H-actual)
                partial = float(np.sum(e, dtype=np.longdouble))
                counts[j] += int(x.size)
                sums[j].append(partial)
                layer_counts[j][key] = layer_counts[j].get(key, 0)+int(x.size)
                layer_sums[j].setdefault(key, []).append(partial)
                if file_index == 0 and key == 'layer_00':
                    c = coefficients(mp.mpf(a), mp.mpf(b))
                    # Fixed quantiles in source array order, including first and last.
                    for idx in np.linspace(0, x.size-1, 33, dtype=int):
                        exact_x = mp.mpf(float(x[idx]))
                        exact_e = abs(hermite(exact_x, mp.mpf(a), c)-f(exact_x))
                        calibration[j].append({
                            'file': path.name, 'layer': key,
                            'index_among_selected_inputs': int(idx), 'x': txt(exact_x),
                            'error_100_digits': txt(exact_e), 'error_float64': repr(float(e[idx])),
                            'absolute_discrepancy': txt(abs(mp.mpf(float(e[idx]))-exact_e))})
    if (file_index+1) % 10 == 0:
        print(f'Raw inputs processed: {file_index+1}/100 files', flush=True)

for j, row in results.items():
    total = math.fsum(sums[j])
    mean = total/counts[j]
    u = mp.mpf(row['uniform_recomputed'])
    saved_mean = mp.mpf(row['saved']['empirical_mae'])
    row.update({
        'recomputed_count': counts[j], 'recomputed_sum_float64': repr(total),
        'recomputed_empirical_mae_float64': repr(mean),
        'empirical_mae_abs_difference_saved': txt(abs(mp.mpf(mean)-saved_mean)),
        'recomputed_mae_difference_float64': txt(mp.mpf(mean)-u),
        'recomputed_mae_ratio_float64': txt(mp.mpf(mean)/u),
        'saved_sum_divided_by_saved_count': txt(mp.mpf(row['saved']['sum_abs_error'])/counts[j]),
        'calibration': calibration[j],
        'max_calibration_absolute_discrepancy': txt(max(
            mp.mpf(v['absolute_discrepancy']) for v in calibration[j])),
        'layer_counts': layer_counts[j],
        'layer_sums_float64': {k: repr(math.fsum(v)) for k, v in layer_sums[j].items()},
    })
    assert counts[j] == int(row['saved']['count'])
    assert abs(mp.mpf(mean)-saved_mean) < mp.mpf('5e-16')
    assert abs(mp.mpf(row['saved']['sum_abs_error'])/counts[j]-saved_mean) < mp.mpf('1e-90')
    assert abs((saved_mean-u)-mp.mpf(row['saved']['mae_difference'])) < mp.mpf('1e-90')
    assert abs(saved_mean/u-mp.mpf(row['saved']['mae_ratio'])) < mp.mpf('1e-90')
    print(f'Empirical interval {j}: N={counts[j]}, sum={total:.16g}, MAE={mean:.16g}', flush=True)

assert raw_total == 421982208
output = {'raw_files': len(paths), 'raw_input_count': raw_total,
          'method': 'Independent original erf formula; high precision quadrature and antiderivative; all raw inputs with float64 point evaluation and extended precision partial sums.',
          'limitations': 'Two central intervals only. Empirical recomputation checks displayed precision, not the original 100-digit result. Calibration points are diagnostics, not a rigorous global rounding bound.',
          'intervals': results}
(Path(__file__).parent/'audit_results.json').write_text(json.dumps(output, indent=2)+'\n')
print('PASS: both selected report rows match; saved audit_results.json', flush=True)
