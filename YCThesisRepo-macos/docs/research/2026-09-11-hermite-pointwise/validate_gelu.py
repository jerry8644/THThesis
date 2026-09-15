"""Independently validate the user-specified erf GELU interval [-2,5].

Run with the project's .venv/bin/python (mpmath and matplotlib required).
Writes gelu-data.csv, gelu-validation.json, and gelu-error.png.
"""
import csv
import json
from pathlib import Path
from decimal import Decimal as D

import mpmath as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from calculate_error import calculate, example

mp.mp.dps = 90
M = mp.mpf
a, b = M(-2), M(5)
h = b-a
f = lambda z: z*mp.erfc(-z/mp.sqrt(2))/2
df = lambda z: mp.erfc(-z/mp.sqrt(2))/2+z*mp.exp(-z*z/2)/mp.sqrt(2*mp.pi)
f4 = lambda z: (-z**4+7*z*z-4)*mp.exp(-z*z/2)/mp.sqrt(2*mp.pi)
f5 = lambda z: z*(z*z-2)*(z*z-9)*mp.exp(-z*z/2)/mp.sqrt(2*mp.pi)

# Solve the four endpoint equations directly, independently of the basis code.
matrix = mp.matrix([[a**3,a*a,a,1], [3*a*a,2*a,1,0],
                    [b**3,b*b,b,1], [3*b*b,2*b,1,0]])
coeff = mp.lu_solve(matrix, mp.matrix([f(a),df(a),f(b),df(b)]))
H = lambda z: mp.polyval(list(coeff), z)
error = lambda z: f(z)-H(z)

rows = []
max_cross = M(0)
max_derivative = M(0)
max_root_residual = M(0)
for text_x in ['-2','-1.999999','-1.9','-1','0','0.5','1','1.5','2','2.5','3','4','4.9','4.999999','5']:
    x = M(text_x)
    result = calculate('gelu', D(-2), D(5), D(text_x))
    independent = error(x)
    cross = abs(independent-M(str(result['signed_error_integral'])))
    max_cross = max(max_cross, cross)
    max_derivative = max(max_derivative, abs(mp.diff(f,x,4)-f4(x)), abs(mp.diff(f,x,5)-f5(x)))
    max_root_residual = max(max_root_residual,
                           M(str(result.get('max_xi_equation_residual',0))))
    rows.append(dict(x=text_x, signed_error=mp.nstr(independent,45),
                     absolute_error=mp.nstr(abs(independent),45),
                     upper_bound=str(result['pointwise_upper_bound']),
                     xi=';'.join(str(z) for z in result['xi']),
                     mean_location=str(result['approximate_location_mu']),
                     mean_absolute_estimate=str(result['approximate_absolute_error']),
                     independent_difference=mp.nstr(cross,8)))
assert max_cross < M('1e-48')
assert max_derivative < M('1e-80')
assert max_root_residual < M('1e-50')

# General interval scaling, nonunique roots, and near-boundary points.
for name, lo, hi, x in [('x5','-2','5','1'), ('x6','-2','5','1'),
                       ('exp','-0.3','1.4','0.12'), ('gelu','1','1.25','1.1')]:
    r = calculate(name, D(lo), D(hi), D(x))
    assert r['direct_vs_integral_difference'] < D('1e-48')
    assert r['xi'] and all(D(lo) < z < D(hi) for z in r['xi'])
    if name == 'x5':
        assert abs(r['xi'][0]-(2*D(lo)+2*D(hi)+D(x))/5) < D('1e-50')

m4 = 4/mp.sqrt(2*mp.pi)
grid = [a+h*k/700 for k in range(701)]
violations = sum(abs(error(x)) > m4*(x-a)**2*(x-b)**2/24+M('1e-80') for x in grid)
assert violations == 0
summary = dict(interval=['-2','5'], target='erf GELU x*Phi(x)',
               independent_precision_digits=90, tabulated_points=len(rows),
               hermite_coefficients_descending=[mp.nstr(c,70) for c in coeff],
               maximum_independent_error_difference=mp.nstr(max_cross,15),
               maximum_derivative_identity_difference=mp.nstr(max_derivative,15),
               maximum_xi_equation_residual=mp.nstr(max_root_residual,15),
               grid_points=len(grid), upper_bound_violations=violations,
               note='Numerical agreement is evidence; analytic proof establishes the identity.')
out = Path(__file__).resolve().parent
with (out/'gelu-data.csv').open('w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(out/'gelu-validation.json').write_text(json.dumps(summary, indent=2)+'\n')

xs = [float(x) for x in grid]
fig, axes = plt.subplots(2,1,figsize=(9,7),sharex=True,layout='constrained')
axes[0].plot(xs,[float(f(x)) for x in grid],label='GELU: x Phi(x)',lw=2.4)
axes[0].plot(xs,[float(H(x)) for x in grid],label='One cubic Hermite on [-2,5]',lw=2,ls='--')
axes[0].set_ylabel('Function value')
axes[0].legend()
axes[0].set_title('GELU and its pointwise Hermite error — one interval [-2,5]')
axes[1].plot(xs,[float(abs(error(x))) for x in grid],label='Actual absolute error |f(x)-H(x)|',lw=2.4,color='#b64d32')
axes[1].axvline(1,color='#777777',ls=':',alpha=.6)
axes[1].scatter([1],[float(abs(error(M(1))))],color='#b64d32',zorder=3)
axes[1].annotate('x=1: error=0.2808012173',xy=(1,float(abs(error(M(1))))),xytext=(1.6,.42),
                 arrowprops=dict(arrowstyle='->',color='#777777'))
axes[1].set_xlabel('x')
axes[1].set_ylabel('Absolute error')
axes[1].legend()
for ax in axes:
    ax.grid(alpha=.18)
    ax.spines[['top','right']].set_visible(False)
fig.savefig(out/'gelu-error.png',dpi=170)
print(json.dumps(summary,indent=2))
for row in rows:
    print(row['x'],row['absolute_error'],row['xi'])
