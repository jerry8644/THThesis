"""Check every uniform Phi-Hermite count1..10 against direct GELU-Hermite12.

Numerical verification only; keep the current exact-derivative interpolation,
scope, coefficient precision and single final rounding rule unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import mpmath as mp
import phi_hermite_accuracy as accuracy
from phi_hermite_feasibility import fast

ROOT=Path(__file__).resolve().parents[2]
REFERENCE=ROOT/'output/gelu-phi-hermite-small-proof-2026-11-03/accuracy.json'

def main(out):
    assert not out.exists()
    out.mkdir(parents=True)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    source=json.loads(REFERENCE.read_text())
    baseline=source['cases']['H05']
    mp.mp.dps=80
    target=mp.mpf(baseline['ideal']['mean_abs'])
    fixed_target=mp.mpf(baseline['fixed_coefficients']['mean_abs'])
    floor_bound=mp.mpf(1)/accuracy.C
    plan=dict(scope=[-4,2],counts=list(range(1,11)),reference=str(REFERENCE),reference_sha256=sha(REFERENCE),
        baseline='Direct cubic Hermite GELU12',ideal_target=str(target),fixed_coefficient_target=str(fixed_target),
        constraints='Uniform exact rational nodes; exact Phi endpoint values and analytic derivatives; 4 coefficients rounded to2^40; multiply x before sole final floor.',
        no_new_proofs_or_model_runs=True,nonuniform_search=False,
        method='80-digit root-isolated signed integration and independent adaptive absolute quadrature of endpoint basis')
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    rows=[]
    for n in plan['counts']:
        mp.mp.dps=80
        ideal=accuracy.analyze_phi(n,False)
        fixed=accuracy.analyze_phi(n,True)
        independent=fast(n,'phi')
        value=mp.mpf(ideal['mean_abs']);qvalue=mp.mpf(fixed['mean_abs'])
        assert abs(value-mp.mpf(independent['mean_abs'])) < max(mp.mpf('2e-13'),value*mp.mpf('2e-10'))
        assert abs(value-qvalue)<=mp.mpf(fixed['coefficient_perturbation_uniform_bound'])
        if qvalue+floor_bound<fixed_target-floor_bound:classification='pass'
        elif qvalue-floor_bound>fixed_target+floor_bound:classification='fail'
        else:classification='unresolved_floor_bound'
        row=dict(cells=n,interval=ideal['interval'],ideal=ideal,fixed_coefficients=fixed,
            independent_endpoint_quadrature=independent,relative_error_percent=float(100*(value/target-1)),
            ideal_meets_target=value<=target,floor_bound_classification=classification,numerical_checks_passed=True)
        rows.append(row)
        print(n,mp.nstr(value,14),classification,flush=True)
    assert all(r['floor_bound_classification']=='fail' for r in rows[:-1])
    assert rows[-1]['floor_bound_classification']=='pass'
    result=dict(passed=True,baseline=baseline,rows=rows,minimum_passing_positive_integer_cell_count=10,
        all_smaller_positive_integer_counts_checked=True,limitations=['Only this fixed uniform Hermite formula and scope','No nonuniform or optimized-slope search','Numerical high-precision verification, not interval-arithmetic certificate','No new proof timing/memory measurements'])
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# 均勻Phi-Hermite較少格數逐一核對','',
        '維持[-4,2]、精確均勻節點、真實端點Phi值與解析斜率。門檻為直接Hermite GELU12格的曲線平均絕對誤差4.5637057348911737e-5；不是Phi本身誤差，也不是PPL。', '',
        '| 格數 | interval | GELU平均絕對誤差 | 相對門檻 | 判定含取整界 |','|---:|---:|---:|---:|---|']
    for r in rows:lines.append(f'| {r["cells"]} | {float(r["interval"]):.8g} | {float(r["ideal"]["mean_abs"]):.12e} | {r["relative_error_percent"]:+.4f}% | {r["floor_bound_classification"]} |')
    lines+=['','1至9格全部未達標，10格達標。因此在本次固定範圍、均勻節點及標準三次Hermite公式下，10格是最少達標的正整數格數。這個結論不涵蓋非均勻節點、改斜率或其他近似公式。', '',
        '每組以80位誤差根隔離與解析積分計算，並以另一套端點公式的自適應絕對誤差積分核對。係數按2^40取整，再以每點1/C的最終floor誤差界作保守比較，判定不變。輸入量化前後的分布影響未另做模型評估。', '',
        '此輪只核對數值，未建立新電路或重跑proof；未搜尋非均勻，未修改舊實驗或正式模型雙圖。']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    (out/'source').mkdir()
    for p in [Path(__file__),Path(accuracy.__file__),Path(accuracy.core.__file__),Path(__file__).with_name('phi_hermite_feasibility.py')]:shutil.copy2(p,out/'source'/p.name)
    (out/'artifact_hashes.json').write_text(json.dumps({str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='artifact_hashes.json'},indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();main(a.output)
