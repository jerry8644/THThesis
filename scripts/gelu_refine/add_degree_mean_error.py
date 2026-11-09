"""Add continuous mean absolute error to the frozen degree-study table."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil

import mpmath as mp
import degree_error_table as study


def primitive_gelu(x):
    phi = mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
    cdf = mp.erfc(-x/mp.sqrt(2))/2
    return ((x*x-1)*cdf+x*phi)/2


def calculate(task):
    row, check, baseline = task
    mp.mp.dps = 140
    a, b = mp.mpf(row['left']), mp.mpf(row['right'])
    if baseline:
        y0, y1 = study.gelu(a), study.gelu(b)
        m0, m1 = study.f_derivative(a, 1), study.f_derivative(b, 1)
        p = [y0, m0, -3*y0+3*y1-2*m0-m1, 2*y0-2*y1+m0+m1]
        maximum, extrema, _, _ = study.independent_maximum(a, p)
    else:
        p = list(map(mp.mpf, row['merged']))
        extrema = [mp.mpf(point['x']) for point in check['extrema']]
        maximum = mp.mpf(check['maximum_absolute_error'])

    def error(x):
        return study.gelu(x)-mp.polyval(list(reversed(p)), x-a)

    def root_error(x):
        if baseline and x in (a, b):
            return mp.mpf(0)
        return error(x)

    zeros = []
    for lo, hi in zip(extrema, extrema[1:]):
        if root_error(lo)*root_error(hi) < 0:
            zeros.append(study.bisect(root_error, lo, hi))
    zeros += [x for x in extrema[1:-1] if root_error(x) == 0]
    cuts = [a]+sorted(set(zeros))+[b]

    def primitive(x):
        return primitive_gelu(x)-mp.fsum(c*(x-a)**(k+1)/(k+1) for k, c in enumerate(p))

    parts = []
    for lo, hi in zip(cuts, cuts[1:]):
        signed = primitive(hi)-primitive(lo)
        assert signed != 0
        assert all(mp.sign(error(lo+(hi-lo)*j/8)) == mp.sign(signed) for j in range(1, 8))
        with mp.workdps(90):
            numeric = mp.quad(error, [lo, (lo+hi)/2, hi], method='gauss-legendre', maxdegree=8)
            difference = abs(numeric-signed)/abs(signed)
        assert difference < mp.mpf('1e-50'), (row['left'], row['degree'], difference)
        parts.append(dict(left=mp.nstr(lo, 85), right=mp.nstr(hi, 85),
                          signed_integral=mp.nstr(signed, 85),
                          numeric_integral=mp.nstr(numeric, 85),
                          relative_difference=mp.nstr(difference, 40)))
    mae = mp.fsum(abs(mp.mpf(part['signed_integral'])) for part in parts)/(b-a)
    assert 0 < mae <= maximum
    return dict(left=int(a), right=int(b), degree=row['degree'], baseline=baseline,
                maximum_absolute_error=mp.nstr(maximum, 80),
                mean_absolute_error=mp.nstr(mae, 80),
                zero_locations=[mp.nstr(x, 85) for x in sorted(set(zeros))],
                signed_pieces=parts,
                largest_quadrature_relative_difference=mp.nstr(max(mp.mpf(x['relative_difference']) for x in parts), 40),
                all_passed=True)


def scientific(value):
    mantissa, exponent = f'{float(value):.3e}'.split('e')
    return '$'+mantissa+r'\times10^{'+str(int(exponent))+'}$'


def main(out, workers):
    original_hashes = json.loads((out/'artifact_hashes.json').read_text())
    for name, digest in original_hashes.items():
        assert study.sha(out/name) == digest, name
    previous = out/'previous_maximum_only'
    previous.mkdir(exist_ok=False)
    for name in ['RESULTS.md', 'error_table.json', 'validation.json', 'artifact_hashes.json']:
        shutil.copy2(out/name, previous/name)
    shutil.copy2(Path(__file__), out/'source'/Path(__file__).name)
    study.save(out/'mean_error_plan.json', dict(
        metric='integral_a^b abs(erf_GELU(x)-P(x-a)) dx / (b-a)',
        width=1, target_rows=48, ideal_hermite_rows=6,
        coefficient_sha256=study.sha(out/'coefficients.json'),
        source_sha256=study.sha(Path(__file__)),
        primary_precision=140, independent_quadrature_precision=90,
        quadrature_relative_tolerance='1e-50',
        frozen_maximum_values_unchanged=True,
        no_coefficient_refit=True, no_model_inference=True))
    rows = json.loads((out/'coefficients.json').read_text())
    tasks = []
    for row in rows:
        check = json.loads((out/'checks'/f'cell{row["left"]+2}_degree{row["degree"]:02}.json').read_text())
        tasks.append((row, check, False))
    for a in study.LEFTS:
        tasks.append((dict(left=a, right=a+1, degree=3), None, True))
    results = []
    (out/'mean_checks').mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(calculate, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            label = 'hermite' if result['baseline'] else f'degree{result["degree"]:02}'
            study.save(out/'mean_checks'/f'cell{result["left"]+2}_{label}.json', result)
            results.append(result)
            print(f'[{result["left"]},{result["right"]}] {label}: mean integral verified', flush=True)
    values = {(r['left'], r['degree']): r for r in results if not r['baseline']}
    baselines = {r['left']: r for r in results if r['baseline']}
    table = json.loads((out/'error_table.json').read_text())
    old_errors = table['errors']
    table['mean_absolute_errors'] = [[values[a, d]['mean_absolute_error'] for a in study.LEFTS] for d in study.DEGREES]
    table['mean_definition'] = 'uniform continuous integral of absolute error divided by cell width'
    table['ideal_hermite'] = [baselines[a] for a in study.LEFTS]
    study.save(out/'error_table.json', table)
    assert table['errors'] == old_errors
    with mp.workdps(140):
        for d in study.DEGREES:
            for left, mirror in [(-2,1),(-1,0)]:
                assert abs(mp.mpf(values[left,d]['mean_absolute_error'])/mp.mpf(values[mirror,d]['mean_absolute_error'])-1) < mp.mpf('1e-65')
        # Recheck stored maximum and Hermite baseline against existing validated data.
        prior_base = json.loads((out/'baseline_validation.json').read_text())
        for a in study.LEFTS:
            assert abs(mp.mpf(baselines[a]['maximum_absolute_error'])/mp.mpf(prior_base[str(a)]['ideal'])-1) < mp.mpf('1e-65')

    header = ['# Hermite 加 Remez 六格最大與平均絕對誤差', '',
              '每個次數分成兩列：最大為整格最嚴重位置的絕對誤差；平均為整格絕對誤差積分除以格寬。所有格寬均為1。', '',
              r'平均絕對誤差 $=\frac{1}{b-a}\int_a^b|\mathrm{GELU}(x)-P_i(x-a)|\,dx$。平均時先取絕對值，正負誤差不互相抵消。', '',
              '| 次數 | 指標 | [-2,-1] | [-1,0] | [0,1] | [1,2] | [2,3] | [3,4] |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for d in [None]+study.DEGREES:
        label = '原 Hermite' if d is None else str(d)
        for metric, key in [('最大', 'maximum_absolute_error'), ('平均', 'mean_absolute_error')]:
            cells = [baselines[a][key] if d is None else values[a,d][key] for a in study.LEFTS]
            header.append('| '+label+' | '+metric+' | '+' | '.join(map(scientific, cells))+' |')
    header += ['',
               '沿用已固定的48組多項式，沒有重擬合。新增48組與6格原Hermite的平均絕對誤差；在全部誤差零點切段，以140位精度計算解析積分，再逐段用90位直接數值積分核對。各段相對差小於 $10^{-50}$。', '',
               'Remez 的選係數目標仍是降低最大絕對誤差；這裡的平均值是同一組係數的另一項量測，並非重新求平均誤差最優解。', '',
               '本表只呈現六格內的理想曲線誤差，無額外端點或接縫連續限制；未測定點取整、模型PPL或zkp成本。高精度數值驗證並非區間算術的嚴格機器證明。', '',
               '完整高精度數字位於 error_table.json；各段積分與驗證位於 mean_checks/。最大誤差原報告封存於 previous_maximum_only/；係數與原始跑前計畫維持不變。', '',
               '新增平均值：.venv/bin/python scripts/gelu_refine/add_degree_mean_error.py output/NEW_COMPLETED_DEGREE_TABLE；輸入需為已完成build與audit、尚未加平均值的目錄。', '']
    (out/'RESULTS.md').write_text('\n'.join(header))
    validation = json.loads((out/'validation.json').read_text())
    validation['mean_absolute_error'] = dict(all_passed=True, candidates=48, ideal_hermite_cells=6,
                                           coefficient_sha256=study.sha(out/'coefficients.json'),
                                           analytic_and_numeric_integrals_agree=True,
                                           maximum_values_unchanged=True, symmetry_checked=True,
                                           maximum_relative_integral_difference=max(
                                               (r['largest_quadrature_relative_difference'] for r in results), key=mp.mpf))
    study.save(out/'validation.json', validation)
    assert study.sha(out/'coefficients.json') == json.loads((out/'mean_error_plan.json').read_text())['coefficient_sha256']
    files = sorted(p for p in out.rglob('*') if p.is_file() and p != out/'artifact_hashes.json')
    study.save(out/'artifact_hashes.json', {str(p.relative_to(out)):study.sha(p) for p in files})
    print('Combined table complete; 54 mean-error checks passed.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    main(args.output.resolve(), args.workers)
