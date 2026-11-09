"""Recompute the six original Hermite cells, without Remez compensation."""
import argparse
import json
from pathlib import Path
import shutil

import mpmath as mp
import degree_error_table as study
from add_degree_mean_error import calculate, scientific


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    source = out/'source'
    source.mkdir()
    for name in ['uncompensated_error_table.py', 'add_degree_mean_error.py',
                 'degree_error_table.py', 'polynomial_gelu.py', 'remez_cubic.py']:
        shutil.copy2(Path(__file__).parent/name, source/name)
    study.save(out/'plan.json', dict(target='exact erf GELU', approximation='uncompensated cubic endpoint Hermite',
                                   cells=[[a,a+1] for a in study.LEFTS], compensation=False,
                                   ideal_endpoint_values_and_derivatives=True,
                                   precision=140, numeric_quadrature_precision=90,
                                   dataset_used=False, model_inference=False, fixed_point=False,
                                   source_hashes={p.name:study.sha(p) for p in source.glob('*.py')}))
    (out/'plan.sha256').write_text(study.sha(out/'plan.json')+'\n')
    results = []
    for a in study.LEFTS:
        result = calculate((dict(left=a, right=a+1, degree=3), None, True))
        with mp.workdps(140):
            x0, x1 = mp.mpf(a), mp.mpf(a+1)
            y0, y1 = study.gelu(x0), study.gelu(x1)
            m0, m1 = study.f_derivative(x0,1), study.f_derivative(x1,1)
            result['hermite_coefficients'] = study.strings([y0,m0,-3*y0+3*y1-2*m0-m1,2*y0-2*y1+m0+m1])
        results.append(result)
        print(f'[{a},{a+1}]: original Hermite maximum and mean verified', flush=True)
    previous = study.ROOT/'output/gelu-hermite-remez-degree-table-2026-11-02/mean_checks'
    with mp.workdps(140):
        for result in results:
            old = json.loads((previous/f'cell{result["left"]+2}_hermite.json').read_text())
            for key in ['maximum_absolute_error','mean_absolute_error']:
                assert abs(mp.mpf(result[key])/mp.mpf(old[key])-1) < mp.mpf('1e-65')
        overall = dict(left=-2, right=4,
                       maximum_absolute_error=mp.nstr(max(mp.mpf(r['maximum_absolute_error']) for r in results),80),
                       mean_absolute_error=mp.nstr(mp.fsum(mp.mpf(r['mean_absolute_error']) for r in results)/6,80))
    study.save(out/'results.json', dict(cells=results, overall=overall))
    lines = ['# 原 Hermite 未補償的最大與平均絕對誤差', '',
             '固定 U1 的六個長度1區間，全部使用原三次 Hermite，不加入 Remez 補償。相對精確 erf GELU，使用理想端點值與導數。', '',
             '| 區間 | 最大絕對誤差 | 平均絕對誤差 |', '|---|---:|---:|']
    for row in results+[overall]:
        label = f'[{row["left"]},{row["right"]}]'
        if row is overall:
            label += ' 整體'
        lines.append('| '+label+' | '+scientific(row['maximum_absolute_error'])+' | '+scientific(row['mean_absolute_error'])+' |')
    lines += ['',
              '最大值檢查端點與全部誤差極值；平均值為整格絕對誤差積分除以格寬，正負不互相抵消。整體平均按區間長度加權，本次六格等寬。', '',
              '六格重新以140位精度計算，解析積分與90位數值積分核對通過，並與前次未補償結果一致。屬高精度數值驗證，非區間算術機器證明。', '',
              '這裡只有原三次Hermite，不存在補償前的四至十次版本。未包含係數儲存捨入、實際運算捨入、定點誤差、模型PPL或zkp成本。', '',
              '完整係數、零點、積分與高精度結果保存於results.json。本次為獨立離線曲線表，正式模型雙總覽保持不變。', '']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    study.save(out/'validation.json',dict(all_passed=True,cells=6,independent_quadrature=True,
                                       previous_results_agree=True,compensation=False,
                                       rigorous_interval_certificate=False))
    files = [p for p in out.rglob('*') if p.is_file()]
    study.save(out/'artifact_hashes.json',{str(p.relative_to(out)):study.sha(p) for p in files})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    main(args.output.resolve())
