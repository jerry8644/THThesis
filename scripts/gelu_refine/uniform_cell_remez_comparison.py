"""Independent Hermite/Remez fits on uniform cells; aggregate continuous errors."""
import argparse
import json
from pathlib import Path
import shutil

import mpmath as mp
import single_cell_remez_comparison as single
import degree_error_table as common


def main(out,left,right,interval,workers):
    assert right>left and interval>0 and (right-left)%interval==0
    out.mkdir(parents=True,exist_ok=False)
    (out/'source').mkdir()
    names=['uniform_cell_remez_comparison.py','single_cell_remez_comparison.py',
           'degree_error_table.py','polynomial_gelu.py','remez_cubic.py','add_degree_mean_error.py']
    for name in names:
        shutil.copy2(Path(__file__).parent/name,out/'source'/name)
    cells=[(a,a+interval) for a in range(left,right,interval)]
    common.save(out/'plan.json',dict(scope=[left,right],interval=interval,cells=cells,
                                    correction_degrees=list(range(3,11)),
                                    each_cell_fitted_independently=True,
                                    same_degree_in_all_cells_for_each_comparison_row=True,
                                    maximum='max of cell continuous maximum absolute errors',
                                    mean='sum of absolute-error integrals divided by total domain width',
                                    no_endpoint_constraints_on_correction=True,
                                    source_hashes={p.name:common.sha(p) for p in (out/'source').glob('*.py')},
                                    model_inference=False,fixed_point=False))
    (out/'plan.sha256').write_text(common.sha(out/'plan.json')+'\n')
    sources=[]
    for i,(a,b) in enumerate(cells):
        target=out/f'cell_{i:02}'
        single.main(target,a,b,workers)
        sources.append(target)
    for target in sources:
        assert json.loads((target/'validation.json').read_text())['all_passed']
        for name,digest in json.loads((target/'artifact_hashes.json').read_text()).items():
            assert common.sha(target/name)==digest
    raw=[json.loads((p/'results.json').read_text()) for p in sources]
    results=[]
    with mp.workdps(140):
        for i in range(9):
            parts=[r[i] for r in raw]
            assert all((r['baseline'],r['degree'])==(parts[0]['baseline'],parts[0]['degree']) for r in parts)
            maximum=max(mp.mpf(r['maximum_absolute_error']) for r in parts)
            mean=mp.fsum((r['right']-r['left'])*mp.mpf(r['mean_absolute_error']) for r in parts)/(right-left)
            integrated=mp.fsum(abs(mp.mpf(segment['signed_area'])) for r in parts for segment in r['signed_pieces'])/(right-left)
            assert abs(mean/integrated-1)<mp.mpf('1e-65')
            assert 0<mean<=maximum
            result=dict(method=parts[0]['method'],baseline=parts[0]['baseline'],degree=parts[0]['degree'],
                        interval=interval,cell_count=len(cells),scope=[left,right],
                        maximum_absolute_error=mp.nstr(maximum,80),mean_absolute_error=mp.nstr(mean,80),
                        maximum_reduction_factor=mp.nstr((maximum if i==0 else mp.mpf(results[0]['maximum_absolute_error']))/maximum,40),
                        mean_reduction_factor=mp.nstr((mean if i==0 else mp.mpf(results[0]['mean_absolute_error']))/mean,40),
                        cells=[dict(left=r['left'],right=r['right'],
                                    maximum_absolute_error=r['maximum_absolute_error'],
                                    mean_absolute_error=r['mean_absolute_error']) for r in parts])
            results.append(result)
        for prior,current in zip(results,results[1:]):
            assert mp.mpf(current['maximum_absolute_error'])<mp.mpf(prior['maximum_absolute_error'])
    common.save(out/'results.json',results)
    lines=['# 等寬分格 Hermite 與 Remez 誤差比較','',
           f'範圍 [{left},{right}]，interval={interval}，共{len(cells)}格：'+
           '、'.join(f'[{a},{b}]' for a,b in cells)+'。每格獨立建立原三次Hermite，再各自求Remez補償。', '',
           '表內每一列的全部格子使用相同補償次數，但各格係數不同。H加d次補償後，每格最高仍為d次。', '',
           '| 方法 | 最大絕對誤差 | 平均絕對誤差 |','|---|---:|---:|']
    for r in results:
        label='Hermite only' if r['baseline'] else f'Hermite + {r["degree"]} 次 Remez'
        lines.append('| '+label+' | '+single.sci(r['maximum_absolute_error'])+' | '+single.sci(r['mean_absolute_error'])+' |')
    lines+=['',
            f'最大值取各格連續最大絕對誤差中的最大值；平均值為各格絕對誤差積分相加，再除以整體長度{right-left}。各格等寬，因此也等於各格平均絕對誤差的算術平均。', '',
            '110位擬合、140位獨立極值複核、90位逐段數值積分核對全部通過；解析積分與數值積分相對差小於 $10^{-50}$，Remez相對上下界差小於 $10^{-35}$。完整逐格數字、係數及檢查保留在cell_*目錄。', '',
            '補償沒有額外限制端點值、斜率或接縫連續。這是理想曲線的高精度數值驗證，並非區間算術嚴格證明；沒有dataset、模型推論、定點取整或zkp效能測試，正式模型雙總覽未更動。', '',
            '重現：.venv/bin/python scripts/gelu_refine/uniform_cell_remez_comparison.py output/NEW_UNIFORM_COMPARISON '+
            f'--left {left} --right {right} --interval {interval}', '']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    common.save(out/'validation.json',dict(all_passed=True,configurations=9,cell_checks=9*len(cells),
                                          interval=interval,cell_count=len(cells),
                                          source_hashes_checked=True,weighted_mean_checked_against_all_integrals=True,
                                          maximum_aggregated_across_cells=True,
                                          rigorous_interval_certificate=False))
    common.save(out/'artifact_hashes.json',{str(p.relative_to(out)):common.sha(p) for p in out.rglob('*') if p.is_file()})
    print(out/'RESULTS.md',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--left',type=int,default=-4)
    parser.add_argument('--right',type=int,default=2)
    parser.add_argument('--interval',type=int,default=3)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    main(args.output.resolve(),args.left,args.right,args.interval,args.workers)
