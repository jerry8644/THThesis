"""Combine interval 1,2,3,6 on [-4,2], auditing reflected width-one fits."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
import json
from pathlib import Path
import shutil

import mpmath as mp
import degree_error_table as common
import polynomial_gelu as pg
import single_cell_remez_comparison as single

ROOT=Path(__file__).resolve().parents[2]
SOURCES={1:ROOT/'output/gelu-hermite-remez-degree-table-2026-11-02',
         2:ROOT/'output/gelu-three-cell-minus4-plus2-remez-2026-11-02',
         3:ROOT/'output/gelu-two-cell-minus4-plus2-remez-2026-11-02',
         6:ROOT/'output/gelu-single-cell-minus4-plus2-remez-2026-11-02'}


def main(out,workers):
    out.mkdir(parents=True,exist_ok=False)
    (out/'source').mkdir();(out/'interval1_checks').mkdir()
    for name in ['collect_interval_comparison.py','single_cell_remez_comparison.py',
                 'degree_error_table.py','polynomial_gelu.py','remez_cubic.py','add_degree_mean_error.py']:
        shutil.copy2(Path(__file__).parent/name,out/'source'/name)
    provenance={}
    for width,path in SOURCES.items():
        assert json.loads((path/'validation.json').read_text())['all_passed']
        hashes=json.loads((path/'artifact_hashes.json').read_text())
        names=['coefficients.json','error_table.json','validation.json'] if width==1 else ['results.json','validation.json']
        for name in names:assert common.sha(path/name)==hashes[name]
        provenance[str(width)]={'path':str(path),'hashes':{name:common.sha(path/name) for name in names}}
    common.save(out/'plan.json',dict(scope=[-4,2],intervals=[1,2,3,6],sources=provenance,
                                    interval1_transform='GELU(x)=GELU(-x)+x; P_target(t)=P_source(1-t)+left+t',
                                    interval1_requires_all_54_direct_audits=True,
                                    source_hashes={p.name:common.sha(p) for p in (out/'source').glob('*.py')},
                                    coefficients_refitted=False,model_inference=False))
    (out/'plan.sha256').write_text(common.sha(out/'plan.json')+'\n')
    old_rows=json.loads((SOURCES[1]/'coefficients.json').read_text())
    lookup={(r['left'],r['degree']):r for r in old_rows}
    transformed=[];tasks=[]
    with mp.workdps(140):
        for left in range(-4,2):
            origin=-left-1
            base={'degree':3,'merged':common.strings(single.hermite(mp.mpf(left),mp.mpf(left+1)))}
            tasks.append((left,left+1,base,True))
            for degree in range(3,11):
                old=lookup[origin,degree]
                merged=pg.reflect(list(map(mp.mpf,old['merged'])))
                merged[0]+=left;merged[1]+=1
                h=single.hermite(mp.mpf(left),mp.mpf(left+1))
                correction=[v-(h[k] if k<4 else 0) for k,v in enumerate(merged)]
                for t in [mp.mpf(0),mp.mpf(1)/7,mp.mpf(1)/2,mp.mpf(1)]:
                    old_error=common.gelu(origin+1-t)-single.poly(list(map(mp.mpf,old['merged'])),1-t)
                    new_error=common.gelu(left+t)-single.poly(merged,t)
                    assert abs(old_error-new_error)<mp.mpf('1e-100')
                row=dict(left=left,right=left+1,degree=degree,source_left=origin,
                         hermite=common.strings(h),correction=common.strings(correction),
                         merged=common.strings(merged),maximum_at_fit_precision=old['maximum_at_110_digits'])
                transformed.append(row);tasks.append((left,left+1,row,False))
    common.save(out/'interval1_coefficients.json',transformed)
    common.save(out/'coefficient_freeze.json',dict(sha256=common.sha(out/'interval1_coefficients.json')))
    checked=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(single.audit,task) for task in tasks]
        for future in as_completed(futures):
            row=future.result();checked.append(row)
            label='hermite' if row['baseline'] else f'degree{row["degree"]:02}'
            common.save(out/'interval1_checks'/f'cell{row["left"]+4}_{label}.json',row)
            if len(checked)%9==0:print(f'Interval 1: {len(checked)}/54 cell checks passed.',flush=True)
    all_rows=[]
    with mp.workdps(140):
        for i in range(9):
            baseline=i==0;degree=3 if baseline else i+2
            cells=sorted([r for r in checked if r['baseline']==baseline and r['degree']==degree],key=lambda r:r['left'])
            assert len(cells)==6
            maximum=max(mp.mpf(r['maximum_absolute_error']) for r in cells)
            mean=mp.fsum(mp.mpf(r['mean_absolute_error']) for r in cells)/6
            raw_mean=mp.fsum(abs(mp.mpf(piece['signed_area'])) for r in cells for piece in r['signed_pieces'])/6
            assert abs(mean/raw_mean-1)<mp.mpf('1e-65')
            all_rows.append(dict(interval=1,cell_count=6,baseline=baseline,degree=degree,
                                 maximum_absolute_error=mp.nstr(maximum,80),mean_absolute_error=mp.nstr(mean,80)))
        for width in [2,3,6]:
            previous=json.loads((SOURCES[width]/'results.json').read_text())
            assert len(previous)==9
            for row in previous:
                if width!=6:assert row['scope']==[-4,2] and row['interval']==width
                else:assert row['left']==-4 and row['right']==2 and mp.mpf(row['width'])==6
                all_rows.append(dict(interval=width,cell_count=6//width,baseline=row['baseline'],degree=row['degree'],
                                     maximum_absolute_error=row['maximum_absolute_error'],mean_absolute_error=row['mean_absolute_error']))
    common.save(out/'results.json',all_rows)
    lines=['# 不同 interval 的 Hermite 與 Remez 誤差比較','',
           '全部統一範圍[-4,2]。各格獨立擬合，同一列使用相同次數但各格係數不同。', '',
           '| interval 與格數 | 方法 | 最大絕對誤差 | 平均絕對誤差 |',
           '|---|---|---:|---:|']
    for width in [1,2,3,6]:
        lines.append(f'| **interval = {width}，{6//width} 格** | | | |')
        for row in [r for r in all_rows if r['interval']==width]:
            name='Hermite only' if row['baseline'] else f'Hermite + {row["degree"]} 次 Remez'
            lines.append('| | '+name+' | '+single.sci(row['maximum_absolute_error'])+' | '+single.sci(row['mean_absolute_error'])+' |')
    lines+=['',
            '最大誤差取整個範圍內最嚴重的絕對誤差；平均為各格絕對誤差積分相加除以6，正負不抵消。', '',
            'interval=1原表在[-2,4]。本次使用GELU(x)=GELU(-x)+x，將每格係數映射到[-4,2]，再直接對目標GELU重新核對48組補償及6格原Hermite的最大值與積分；不是把不同範圍的標題直接改掉。其餘三組引用已通過驗證的同範圍結果，來源與指紋保存在plan.json。', '',
            '各格補償沒有額外限制端點或接縫連續。所有數字是理想曲線誤差，不含定點取整、模型分數或zkp效能；本次不更動正式模型雙總覽。', '']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    common.save(out/'validation.json',dict(all_passed=True,rows=36,scope=[-4,2],intervals=[1,2,3,6],
                                          interval1_direct_cell_checks=54,all_source_hashes_verified=True,
                                          reflection_identity_checked=True,mean_integral_aggregation_checked=True))
    common.save(out/'artifact_hashes.json',{str(p.relative_to(out)):common.sha(p) for p in out.rglob('*') if p.is_file()})
    print(out/'RESULTS.md',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    main(args.output.resolve(),args.workers)
