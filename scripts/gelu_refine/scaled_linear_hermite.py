"""Offline curve calculation: alpha * exact-erf GELU, no model changes."""
import json
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr


def calculate():
    mp.mp.dps = 70
    f = lambda x: x * mp.erfc(-x / mp.sqrt(2)) / 2
    df = lambda x: mp.erfc(-x / mp.sqrt(2)) / 2 + x * mp.exp(-x*x/2) / mp.sqrt(2*mp.pi)
    rows = []
    for width in (1, .5, .25, .125):
        maxima = {name: (mp.mpf(0), mp.mpf(0)) for name in ('linear_error', 'hermite_error', 'curve_gap')}
        dense_maxima = {name: 0.0 for name in maxima}
        for left in np.arange(-4, 2, width):
            a, h = mp.mpf(float(left)), mp.mpf(width)
            fa, fb, da, db = f(a), f(a+h), df(a), df(a+h)
            slope = (fb-fa)/h
            c2, c3 = (3*slope-2*da-db)/h, (da+db-2*slope)/(h*h)
            coeffs = {
                'linear_error': [fa, slope, mp.mpf(0), mp.mpf(0)],
                'hermite_error': [fa, da, c2, c3],
                'curve_gap': [mp.mpf(0), slope-da, -c2, -c3],
            }
            for name, c in coeffs.items():
                target = name != 'curve_gap'
                def err(u):
                    p = c[0]+u*(c[1]+u*(c[2]+u*c[3]))
                    return f(a+u)-p if target else p
                def deriv(u):
                    p = c[1]+u*(2*c[2]+u*3*c[3])
                    return df(a+u)-p if target else p
                cf = list(map(float, c))
                def dfast(u):
                    x = float(a)+u
                    p = cf[1]+u*(2*cf[2]+u*3*cf[3])
                    return ndtr(x)+x*np.exp(-x*x/2)/np.sqrt(2*np.pi)-p if target else p
                grid = np.linspace(0, width, 257)
                ds = dfast(grid)
                roots = [mp.mpf(0), h]
                for l, r, dl, dr in zip(grid[:-1], grid[1:], ds[:-1], ds[1:]):
                    if dl*dr < 0:
                        root = brentq(dfast, l, r, xtol=1e-14)
                        refined = mp.findroot(deriv, (mp.mpf(root)-h/1000, mp.mpf(root)+h/1000))
                        if 0 < refined < h and all(abs(refined-v)>mp.mpf('1e-40') for v in roots):
                            roots.append(refined)
                for u in roots:
                    value = abs(err(u))
                    if value > maxima[name][0]:
                        maxima[name] = value, a+u
                # Separate dense evaluation checks the stationary-point search.
                u = np.linspace(0, width, 16385)
                x = float(a)+u
                p = cf[0]+u*(cf[1]+u*(cf[2]+u*cf[3]))
                errors = x*ndtr(x)-p if target else p
                dense_maxima[name] = max(dense_maxima[name], float(np.max(np.abs(errors))))
        for name, (value, _) in maxima.items():
            assert abs(float(value)-dense_maxima[name]) < max(2e-14, float(value)*2e-7)
        gap = maxima['curve_gap'][0]
        linear = maxima['linear_error'][0]
        rows.append({
            'width': width, 'cells': int(6/width),
            'maxima': {k: {'absolute': mp.nstr(v, 40), 'x': mp.nstr(x, 40)} for k, (v, x) in maxima.items()},
            'linear_to_hermite_max_error_ratio': float(linear/maxima['hermite_error'][0]),
            'alpha_max_for_curve_gap': {str(e): float(min(1, mp.mpf(str(e))/gap)) for e in (1e-3, 1e-4, 1e-5, 1e-6)},
            'alpha_max_for_linear_error': {str(e): float(min(1, mp.mpf(str(e))/linear)) for e in (1e-3, 1e-4, 1e-5, 1e-6)},
            'dense_check_passed': True,
        })
    return {
        'domain': [-4, 2], 'target': 'alpha*x*Phi(x)',
        'linear': 'Direct endpoint interpolation of GELU, not x times interpolated Phi',
        'hermite': 'Cubic endpoint Hermite with exact GELU values and derivatives',
        'arithmetic': 'Ideal real-valued curves; no coefficient or output quantization',
        'scaling': 'All three maximum absolute errors multiply by alpha; ratios unchanged for alpha>0',
        'verification': '257-point derivative bracketing per cell, 70-digit root refinement, separate 16385-point dense check per cell; numerical verification, not interval-arithmetic proof',
        'rows': rows,
    }


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = calculate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))
