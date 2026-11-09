"""Compare the two raw curves and factored GELU on identical uniform grids.

Curve-only numerical analysis; does not modify model experiment overviews.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import minimize_scalar
from scipy.special import ndtr


def density(x):
    return np.exp(-x*x/2)/np.sqrt(2*np.pi)


def approximations(n, method):
    nodes = np.linspace(-4, 2, n+1)
    p = ndtr(nodes)
    if method == 'linear':
        hp = lambda x: np.interp(x, nodes, p)
        hg = lambda x: np.interp(x, nodes, nodes*p)
    else:
        hp = CubicHermiteSpline(nodes, p, density(nodes))
        hg = CubicHermiteSpline(nodes, nodes*p, p+nodes*density(nodes))
    return nodes, hg, hp


def metrics(nodes, error):
    area = 0.
    maximum = 0.
    location = None
    for a, b in zip(nodes[:-1], nodes[1:]):
        # Small integration pieces also resolve sign changes inside a cell.
        cuts = np.linspace(a, b, 33)
        for l, r in zip(cuts[:-1], cuts[1:]):
            area += quad(lambda x: abs(float(error(x))), l, r,
                         epsabs=2e-15, epsrel=2e-9, limit=100)[0]
        xs = np.linspace(a, b, 257)
        ys = np.abs(error(xs))
        candidates = [(float(ys[0]), float(xs[0])), (float(ys[-1]), float(xs[-1]))]
        for k in range(1, len(xs)-1):
            if ys[k] >= ys[k-1] and ys[k] >= ys[k+1]:
                opt = minimize_scalar(lambda x: -abs(float(error(x))),
                                      bounds=(xs[k-1], xs[k+1]), method='bounded',
                                      options={'xatol': 1e-13})
                candidates.append((-opt.fun, opt.x))
        v, x = max(candidates)
        if v > maximum:
            maximum, location = v, x
    return dict(mean_abs=area/6, max_abs=maximum, max_at=location)


def independent_mean(n, method, kind):
    # Independent endpoint-basis evaluation, rather than the spline evaluator.
    z, w = np.polynomial.legendre.leggauss(512)
    # Subdivide each cell so absolute-value corners do not dominate quadrature.
    total = 0.
    for a, b in zip(np.linspace(-4, 2, n+1)[:-1], np.linspace(-4, 2, n+1)[1:]):
        cuts = np.linspace(a, b, 17)
        x = (cuts[:-1, None]+cuts[1:, None])/2 + (cuts[1:]-cuts[:-1])[:, None]*z/2
        u = (x-a)/(b-a)
        fa, fb, da, db = ndtr(a), ndtr(b), density(a), density(b)
        if kind == 'gelu':
            fa, fb, da, db = a*fa, b*fb, fa+a*da, fb+b*db
        if method == 'linear':
            y = (1-u)*fa+u*fb
        else:
            y = (2*u**3-3*u*u+1)*fa+(u**3-2*u*u+u)*(b-a)*da+(-2*u**3+3*u*u)*fb+(u**3-u*u)*(b-a)*db
        if kind == 'phi_times_x':
            y = x*y
        target = ndtr(x) if kind == 'phi' else x*ndtr(x)
        total += float(np.sum(abs(y-target)*w*(cuts[1:]-cuts[:-1])[:, None]/2))
    return total/6


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for method in ['linear', 'hermite3']:
        for n in [1, 2, 3, 6, 12, 24, 48]:
            nodes, hg, hp = approximations(n, method)
            errors = dict(gelu=lambda x: hg(x)-x*ndtr(x),
                          phi=lambda x: hp(x)-ndtr(x),
                          phi_times_x=lambda x: x*(hp(x)-ndtr(x)))
            row = dict(method=method, cells=n, interval=6/n)
            for kind, error in errors.items():
                result = metrics(nodes, error)
                check = independent_mean(n, method, kind)
                assert abs(check-result['mean_abs']) < max(3e-13, 2e-7*result['mean_abs']), (method, n, kind, check, result)
                result['independent_mean_abs'] = check
                row[kind] = result
            row['raw_phi_mean_reduction_percent'] = 100*(1-row['phi']['mean_abs']/row['gelu']['mean_abs'])
            row['factored_gelu_mean_reduction_percent'] = 100*(1-row['phi_times_x']['mean_abs']/row['gelu']['mean_abs'])
            rows.append(row)
            print(json.dumps(row), flush=True)
    results = dict(scope=[-4, 2], phi_definition='standard normal CDF, not density',
                   metric='integral of absolute error over [-4,2], divided by 6',
                   uniform_nodes=True, quantization=False, rows=rows,
                   checks_passed=True, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   limitations=['Numerical verification, not interval arithmetic certification.',
                                'Method-specific comparisons, not optimal approximation bounds.',
                                'Phi cubic multiplied by x has degree four; direct GELU cubic has degree three.',
                                'No model PPL or runtime measurement.'])
    (out/'results.json').write_text(json.dumps(results, indent=2)+'\n')
    (out/'source.py').write_text(Path(__file__).read_text())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Arial Unicode MS', 'axes.unicode_minus': False,
                         'font.size': 12, 'figure.facecolor': 'white'})
    fig, axs = plt.subplots(2, 1, figsize=(11, 8), layout='constrained')
    x = np.linspace(-4, 2, 6001)
    axs[0].plot(x, x*ndtr(x), color='#2066a8', lw=2.5, label='GELU(x) = x Φ(x)')
    axs[0].plot(x, ndtr(x), color='#ce7730', lw=2.5, label='Φ(x)：標準常態累積機率')
    axs[0].set_title('[-4, 2] 的原始曲線｜相同橫軸與縱軸尺度', loc='left', pad=12)
    axs[0].set_ylabel('函數值')
    axs[0].axhline(0, color='#9ca3af', lw=.7)
    axs[0].legend(frameon=False)
    _, hg, hp = approximations(12, 'hermite3')
    axs[1].plot(x, abs(hg(x)-x*ndtr(x)), color='#2066a8', label='直接近似 GELU 的誤差')
    axs[1].plot(x, abs(hp(x)-ndtr(x)), color='#ce7730', label='近似 Φ 本身的誤差')
    axs[1].plot(x, abs(x*(hp(x)-ndtr(x))), color='#4c956c', ls='--', label='近似 Φ 再乘 x 的 GELU 誤差')
    axs[1].set_title('同樣 12 格、每格寬 0.5、三次 Hermite（端點值與斜率吻合）', loc='left', pad=12)
    axs[1].set_ylabel('絕對誤差')
    axs[1].ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    axs[1].legend(frameon=False, fontsize=10)
    for ax in axs:
        ax.set_xlim(-4, 2)
        ax.set_xlabel('x')
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(out/'curves.png', dpi=180)
    fig.savefig(out/'curves.svg')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output)
