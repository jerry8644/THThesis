"""Offline six-cell GELU degree study; no model inference or overview mutation.

Build a fresh output directory, then independently audit the frozen coefficients.
The table is a numerical continuous-maximum analysis, not an interval certificate.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import mpmath as mp
import numpy as np
import sympy as sp

import polynomial_gelu as pg
import remez_cubic as cubic

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / 'output/gelu-b0-all-interval1-2026-10-06'
LEFTS = list(range(-2, 4))
DEGREES = list(range(3, 11))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def strings(values):
    return [mp.nstr(v, 110) for v in values]


def gelu(x):
    return x * mp.erfc(-x / mp.sqrt(2)) / 2


def fit_positive(task):
    a, degree = task
    mp.mp.dps = 110
    result = pg.fit(a, degree)
    c = list(map(mp.mpf, result['merged']))
    # Keep root brackets in arbitrary precision from the first midpoint onward.
    # Passing integer endpoints can make (left+right)/2 a Python float.
    origin = mp.mpf(a)
    points = [origin, origin+1] + pg.roots_by_order(origin, c, lowest=1)[1]
    result['maximum_at_110_digits'] = mp.nstr(max(abs(cubic.q(x) - pg.poly(c, x-a)) for x in points), 80)
    return a, degree, result


def build(out, workers):
    out.mkdir(parents=True, exist_ok=False)
    (out / 'source').mkdir()
    for name in ['degree_error_table.py', 'polynomial_gelu.py', 'remez_cubic.py']:
        shutil.copy2(Path(__file__).parent / name, out / 'source' / name)
    hashes = json.loads((PARENT / 'artifact_hashes.json').read_text())
    assert sha(PARENT / 'coefficients.npz') == hashes['coefficients.npz']
    shutil.copy2(PARENT / 'coefficients.npz', out / 'u1_coefficients.npz')
    plan = dict(created_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),
                kind='offline_curve_degree_table', cells=[[a, a+1] for a in LEFTS],
                degrees=DEGREES, rows=48, target='exact erf GELU',
                approximation='P_i(t)=H_i(t)+C_i(t), t=x-left; full GELU coefficients',
                endpoint_constraints=False, fit_digits=110, audit_digits=140,
                relative_alternation_gap_target='1e-35',
                maximum_precision_agreement='1e-65 relative',
                audit_root_width='1e-70', audit_grid_points_per_cell=1001,
                symmetry='32 independent positive-cell fits; reflect q for two negative cells; independently audit all 48 full-GELU polynomials',
                parent_coefficients_sha256=sha(out/'u1_coefficients.npz'),
                source_hashes={p.name: sha(p) for p in (out/'source').glob('*.py')},
                paper='https://www.cs.ox.ac.uk/files/1948/NA-08-20.pdf',
                dataset_used=False, model_inference=False, fixed_point=False,
                epsilon=None, selected_degrees=None,
                overview='No finalized model configurations or model scores. Both existing model overviews remain unchanged.',
                limitation='High-precision numerical verification, not rigorous interval arithmetic.')
    save(out/'search_plan.json', plan)
    (out/'search_plan.sha256').write_text(sha(out/'search_plan.json')+'\n')
    (out/'fits').mkdir()
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(fit_positive, (a, d)) for d in DEGREES for a in range(4)]
        for job in as_completed(jobs):
            a, d, result = job.result()
            save(out/'fits'/f'a{a}_degree{d:02}.json', result)
            results[a, d] = result
            print(f'fit [{a},{a+1}] degree={d}: {result["maximum_at_110_digits"][:18]}', flush=True)
    parent = np.load(out/'u1_coefficients.npz')
    assert np.array_equal(parent['nodes'], np.arange(-64, 65))
    slopes = parent['cell_slopes'].reshape(-1, 2)
    rows = []
    with mp.workdps(110):
        for left in LEFTS:
            a = left if left >= 0 else -left-1
            h = cubic.hermite(a)
            if left < 0:
                h = pg.reflect(h)
            j = left+64
            v0, v1 = [mp.mpf(float(v)) for v in parent['values'][j:j+2]]
            m0, m1 = [mp.mpf(float(v)) for v in slopes[j]]
            stored_h = [v0, m0, -3*v0+3*v1-2*m0-m1, 2*v0-2*v1+m0+m1]
            if left >= 0:
                h[0] += left
                h[1] += 1
                stored_h[0] += left
                stored_h[1] += 1
            for degree in DEGREES:
                fitted = results[a, degree]
                p = list(map(mp.mpf, fitted['merged']))
                if left < 0:
                    p = pg.reflect(p)
                else:
                    p[0] += left
                    p[1] += 1
                correction = [v-(h[k] if k<4 else 0) for k, v in enumerate(p)]
                stored_correction = [v-(stored_h[k] if k<4 else 0) for k, v in enumerate(p)]
                rows.append(dict(left=left, right=left+1, degree=degree,
                                 basis='ascending powers of t=x-left; FULL GELU, no extra linear term',
                                 merged=strings(p), ideal_hermite=strings(h), correction=strings(correction),
                                 original_u1_hermite=strings(stored_h), correction_from_original_u1=strings(stored_correction),
                                 positive_fit=f'fits/a{a}_degree{degree:02}.json',
                                 maximum_at_110_digits=fitted['maximum_at_110_digits']))
    save(out/'coefficients.json', rows)
    files = [out/'search_plan.json', out/'coefficients.json', out/'u1_coefficients.npz']
    files += sorted((out/'fits').glob('*.json')) + sorted((out/'source').glob('*.py'))
    save(out/'coefficient_freeze.json', {str(p.relative_to(out)): sha(p) for p in files})
    print('Coefficients frozen; run audit next.', flush=True)


def he(n, x):
    if n == 0:
        return mp.mpf(1)
    p, q = mp.mpf(1), x
    for k in range(1, n):
        p, q = q, x*q-k*p
    return q


def f_derivative(x, n):
    if n == 0:
        return gelu(x)
    density = mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
    if n == 1:
        return mp.erfc(-x/mp.sqrt(2))/2+x*density
    return (-1)**(n-2)*(n*he(n-2, x)-x*he(n-1, x))*density


@lru_cache(None)
def top_roots(n):
    # Independent exact rational Sturm isolation, instead of fit's NumPy seeds.
    x = sp.Symbol('x')
    hermites = [sp.Integer(1), x]
    for k in range(1, n-1):
        hermites.append(sp.expand(x*hermites[-1]-k*hermites[-2]))
    polynomial = sp.Poly(n*hermites[n-2]-x*hermites[n-1], x)
    intervals = sp.polys.polytools.intervals(polynomial, eps=sp.Rational(1, 10**80))
    assert sum(m for _, m in intervals) == polynomial.degree()
    roots = []
    for (lo, hi), multiplicity in intervals:
        assert multiplicity == 1
        roots.append((mp.mpf(str(lo.p))/int(lo.q)+mp.mpf(str(hi.p))/int(hi.q))/2)
    return roots


def bisect(fun, lo, hi):
    fl = fun(lo)
    assert fl*fun(hi) < 0
    while hi-lo > mp.mpf('1e-70'):
        mid = (lo+hi)/2
        fm = fun(mid)
        if fm == 0:
            return mid
        if fl*fm > 0:
            lo, fl = mid, fm
        else:
            hi = mid
    return (lo+hi)/2


def independent_maximum(left, coeff):
    degree = len(coeff)-1
    right = left+1
    critical = [x for x in top_roots(degree+1) if left<x<right]
    derivative_root_counts = {}
    for order in range(degree, 0, -1):
        dc = [coeff[k]*mp.factorial(k)/mp.factorial(k-order) for k in range(order, degree+1)]
        def error_derivative(x):
            return f_derivative(x, order)-mp.polyval(list(reversed(dc)), x-left)
        cuts = [mp.mpf(left)]+critical+[mp.mpf(right)]
        roots = [x for x in critical if error_derivative(x) == 0]
        for lo, hi in zip(cuts, cuts[1:]):
            if error_derivative(lo)*error_derivative(hi) < 0:
                roots.append(bisect(error_derivative, lo, hi))
        critical = sorted(roots)
        derivative_root_counts[str(order)] = len(critical)
    points = [mp.mpf(left)]+critical+[mp.mpf(right)]
    errors = [gelu(x)-mp.polyval(list(reversed(coeff)), x-left) for x in points]
    maximum = max(map(abs, errors))
    return maximum, points, errors, derivative_root_counts


def audit_case(row):
    mp.mp.dps = 140
    left, degree = row['left'], row['degree']
    p = list(map(mp.mpf, row['merged']))
    maximum, points, errors, counts = independent_maximum(left, p)
    precision_difference = abs(maximum/mp.mpf(row['maximum_at_110_digits'])-1)
    assert precision_difference < mp.mpf('1e-65')
    # d+2 alternating points give a lower bound; all extrema give the upper.
    runs = []
    for x, error in zip(points, errors):
        if not error:
            continue
        if runs and mp.sign(runs[-1][1]) == mp.sign(error):
            if abs(error)>abs(runs[-1][1]):
                runs[-1] = (x, error)
        else:
            runs.append((x, error))
    assert len(runs) >= degree+2
    lower = max(min(abs(e) for _, e in runs[k:k+degree+2]) for k in range(len(runs)-degree-1))
    gap = (maximum-lower)/maximum
    assert gap < mp.mpf('1e-35')
    grid_max = max(abs(gelu(left+mp.mpf(k)/1000)-mp.polyval(list(reversed(p)), mp.mpf(k)/1000)) for k in range(1001))
    assert grid_max <= maximum*(1+mp.mpf('1e-90'))
    # Independently check the full-GELU coefficient merging, including reflection.
    merge_checks = {}
    for h_key, c_key in [('ideal_hermite', 'correction'), ('original_u1_hermite', 'correction_from_original_u1')]:
        h = list(map(mp.mpf, row[h_key]))
        c = list(map(mp.mpf, row[c_key]))
        residual = max(abs(p[k]-c[k]-(h[k] if k<4 else 0)) for k in range(degree+1))
        assert residual < mp.mpf('1e-100')
        merge_checks[h_key] = mp.nstr(residual, 30)
    return dict(left=left, right=left+1, degree=degree,
                maximum_absolute_error=mp.nstr(maximum, 80), lower_bound=mp.nstr(lower, 80),
                relative_alternation_gap=mp.nstr(gap, 40),
                precision_relative_difference=mp.nstr(precision_difference, 40),
                extrema=[dict(x=mp.nstr(x, 85), error=mp.nstr(e, 85)) for x, e in zip(points, errors)],
                derivative_root_counts=counts, grid_points=1001, grid_maximum=mp.nstr(grid_max, 50),
                coefficient_merge_residual=merge_checks, passed=True)


def report(out, audit_rows, baselines, cross_checks):
    index = {(r['left'], r['degree']): r for r in audit_rows}
    lines = ['# Hermite 加 Remez 六格三至十次誤差表', '',
             '固定 U1 的 [-2,4] 六格。每格可獨立選次數；本表尚未選定誤差門檻或混合次數配置。', '',
             '數值為 max |精確 erf GELU(x) − P_i(x−左端點)|，檢查整個閉區間的端點與所有誤差極值。這是絕對誤差，不是百分比或平均誤差。', '',
             '| 次數 | [-2,-1] | [-1,0] | [0,1] | [1,2] | [2,3] | [3,4] |',
             '|---|---:|---:|---:|---:|---:|---:|']
    lines.append('| 原 Hermite（理想三次） | '+' | '.join(f'{float(baselines[a]["ideal"]):.8e}' for a in LEFTS)+' |')
    for d in DEGREES:
        lines.append(f'| {d} | '+' | '.join(f'{float(index[a,d]["maximum_absolute_error"]):.8e}' for a in LEFTS)+' |')
    lines += ['', '例如 2.68e-4 代表 0.000268。鏡像格的誤差相同來自 GELU(-x)=GELU(x)-x；全部六格仍各自重新驗證。', '',
              '係數在 110 位十進位精度下擬合，固定後以 140 位精度、直接 erf GELU 與另一套導數公式重新檢查。另以精確有理數多項式根隔離開始逐階找根，再核對每格至少 d+2 個正負交替誤差點；相對上下界差小於 1e-35。每組另查 1001 點，只作交叉檢查，表內最大值不是抽樣最大值。', '',
              '以上是高精度數值驗證，並非區間算術的嚴格機器證明。沒有額外端點值、斜率或接縫連續限制。', '',
              'coefficients.json 保存每格以 t=x-left 求值的完整 GELU 係數 P、理想 Hermite H、補償 C，也保存從原 U1 二進位浮點係數出發的 H 與 C。兩種分解都滿足 P=H+C；正側線性項已合併，不可再加 x。', '',
              '原 Hermite 表列理想函數端點值及斜率；baseline_validation.json 另外核對原 U1 儲存係數的理想算術誤差，兩者不混為浮點實際輸出誤差。', '',
              '這份表只計六格內的理想多項式誤差，不代表六格外的 U1 誤差、模型 PPL、係數量化、逐步取整或 zkp 成本。沒有使用 dataset，也沒有新增模型推論。', '',
              '正式雙總覽是已驗證模型實驗與模型分數的比較；本次是選次數前的曲線表，沒有建立新模型配置，兩份正式總覽均保持原版。', '',
              '既有三次 RC01 與八次 RM08 的逐格曲線結果已交叉核對；這不沿用 RC01 的全範圍模型分數。', '',
              '重現：先執行 degree_error_table.py build 全新輸出目錄，再執行 degree_error_table.py audit 同一目錄。', '',
              'Remez 方法來源：https://www.cs.ox.ac.uk/files/1948/NA-08-20.pdf', '']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    save(out/'error_table.json', dict(metric='continuous maximum absolute error against exact erf GELU',
                                    cells=[[a,a+1] for a in LEFTS], degrees=DEGREES,
                                    errors=[[index[a,d]['maximum_absolute_error'] for a in LEFTS] for d in DEGREES],
                                    no_quantization=True, no_endpoint_constraints=True))
    save(out/'validation.json', dict(all_passed=True, cases=48, fit_cases=32,
                                   independent_direct_gelu_checks=48,
                                   symmetry_checked=True, degree_monotonicity_checked=True,
                                   reference_checks=cross_checks, rigorous_interval_certificate=False))


def audit(out, workers):
    frozen = json.loads((out/'coefficient_freeze.json').read_text())
    for path, digest in frozen.items():
        assert sha(out/path) == digest, path
    plan = json.loads((out/'search_plan.json').read_text())
    assert sha(out/'search_plan.json') == (out/'search_plan.sha256').read_text().strip()
    for name, digest in plan['source_hashes'].items():
        assert sha(Path(__file__).parent/name) == digest, 'Run the frozen source version'
    rows = json.loads((out/'coefficients.json').read_text())
    (out/'checks').mkdir(exist_ok=True)
    checked = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(audit_case, row) for row in rows]
        for job in as_completed(jobs):
            item = job.result()
            save(out/'checks'/f'cell{item["left"]+2}_degree{item["degree"]:02}.json', item)
            checked.append(item)
            print(f'audit [{item["left"]},{item["right"]}] degree={item["degree"]}: passed', flush=True)
    checked.sort(key=lambda r:(r['left'], r['degree']))
    index = {(r['left'], r['degree']): mp.mpf(r['maximum_absolute_error']) for r in checked}
    baselines = {}
    with mp.workdps(140):
        index = {(r['left'], r['degree']): mp.mpf(r['maximum_absolute_error']) for r in checked}
        for left in LEFTS:
            for d in DEGREES[1:]:
                assert index[left,d] < index[left,d-1]
            row = next(r for r in rows if r['left']==left)
            baselines[left] = {key: mp.nstr(independent_maximum(left, list(map(mp.mpf, row[field])))[0], 80)
                               for key, field in [('ideal','ideal_hermite'), ('stored_u1','original_u1_hermite')]}
        for d in DEGREES:
            for neg, pos in [(-2,1),(-1,0)]:
                assert abs(index[neg,d]/index[pos,d]-1) < mp.mpf('1e-65')
    save(out/'baseline_validation.json', baselines)
    # Compare previously verified positive-side coefficient fits, without importing model scores.
    prior_path = ROOT/'output/gelu-u1-shared-shapes-2026-10-30/remez_fit.json'
    prior = json.loads(prior_path.read_text())
    prior_checks = []
    with mp.workdps(140):
        for a in range(4):
            old = list(map(mp.mpf, prior[str(a)]['merged']))
            new = list(map(mp.mpf, json.loads((out/'fits'/f'a{a}_degree08.json').read_text())['merged']))
            diff = max(abs(x-y) for x,y in zip(old,new))
            assert diff < mp.mpf('1e-90')
            old3 = cubic.fit_cell(a)
            fresh3 = json.loads((out/'fits'/f'a{a}_degree03.json').read_text())
            diff3 = max(abs(mp.mpf(x)-mp.mpf(y)) for x,y in zip(old3['merged'],fresh3['merged']))
            assert diff3 < mp.mpf('1e-65')
            prior_checks.append(dict(left=a, degree8_coefficient_difference=mp.nstr(diff,30),
                                     separate_cubic_solver_difference=mp.nstr(diff3,30)))
    cross_checks = dict(degree8_source=str(prior_path), degree8_source_sha256=sha(prior_path),
                        degree3='Independent existing cubic Remez solver rerun at 140 digits', checks=prior_checks)
    report(out, checked, baselines, cross_checks)
    files = sorted(p for p in out.rglob('*') if p.is_file() and p.name!='artifact_hashes.json')
    save(out/'artifact_hashes.json', {str(p.relative_to(out)):sha(p) for p in files})
    print('All 48 cases passed; RESULTS.md and error_table.json written.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['build','audit'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.action == 'build':
        build(args.output.resolve(), args.workers)
    else:
        audit(args.output.resolve(), args.workers)
