"""Hermite theory-budget check, separately over [-5,5] and [-64,64].

No model inference/proofs. All arithmetic checks below are high-precision
numerical checks, NOT directed-rounding interval-arithmetic certificates.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import numpy as np
import mpmath as mp

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'YCThesisRepo-macos/results/gelu_uniform_hermite_mae'
FOLDERS = {1:'2026-09-22-h1', .5:'2026-09-10-h0.5',
           .25:'2026-09-09-v2', .125:'2026-09-10-h0.125'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def ds(x, digits=65):
    return mp.nstr(x, digits)


def residual_value(x):
    # GELU(x)=max(x,0)+GELU(-abs(x)), avoiding subtraction of almost equal values.
    z=-abs(x)
    return z*mp.erfc(-z/mp.sqrt(2))/2


def negative_derivative(z):
    assert z <= 0
    return mp.erfc(-z/mp.sqrt(2))/2+z*mp.exp(-z*z/2)/mp.sqrt(2*mp.pi)


def residual_slope(x, positive_cell):
    # Derivative of f(x)-x for a wholly nonnegative cell, or f(x) on the left.
    return -negative_derivative(-x) if positive_cell else negative_derivative(x)


def f4(x):
    return (-x**4+7*x*x-4)*mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)


def generator_values(x, A, C):
    # Exact float64 operation order used in the existing cost experiment.
    xf=float(x)
    value=round(xf*(.5*(1+math.erf(xf/math.sqrt(2))))*A)
    slope=round((.5*(1+math.erf(xf/math.sqrt(2)))+
                 xf*math.exp(-xf**2/2)/math.sqrt(2*math.pi))*C)
    return value,slope


def value_error(x, quantized, A):
    return abs((mp.mpf(quantized)/A-max(x,0))-residual_value(x))


def slope_error(x, quantized, C):
    # Keep tiny positive-tail residuals even when f'(x) rounds to 1 at current dps.
    if x>=0:
        return abs((mp.mpf(quantized)/C-1)+negative_derivative(-x))
    return abs(mp.mpf(quantized)/C-negative_derivative(x))


def cell(a, b, u_text):
    h=b-a;positive=a>=0
    va,vb=residual_value(a),residual_value(b)
    ma,mb=h*residual_slope(a,positive),h*residual_slope(b,positive)
    coeff=[va,ma,-3*va+3*vb-2*ma-mb,2*va-2*vb+ma+mb]
    linear=mp.mpf(1) if positive else mp.mpf(0)
    dh=lambda t:linear+(coeff[1]+2*coeff[2]*t+3*coeff[3]*t*t)/h
    hp=[mp.mpf(0),mp.mpf(1)]
    if coeff[3]:
        t=-coeff[2]/(3*coeff[3])
        if 0<t<1:hp.append(t)
    L=max(abs(dh(t)) for t in hp)
    # f5=x(x²-2)(x²-9)phi(x): all possible non-endpoint extrema of f4.
    candidates=[a,b]+[x for x in [0,-mp.sqrt(2),mp.sqrt(2),-3,3] if a<x<b]
    M=max(abs(f4(x)) for x in candidates)
    B=M*h**4/720;U=mp.mpf(u_text)
    assert 0<=U<=B
    # Independent candidate generation using a polynomial-root solver.
    roots=np.roots([1.,0.,-11.,0.,18.,0.])
    second=[a,b]+[mp.mpf(float(r.real)) for r in roots if abs(r.imag)<1e-12 and a<float(r.real)<b]
    M2=max(abs(f4(x)) for x in second)
    assert abs(M2-M)<=max(M,mp.mpf('1e-1000'))*mp.mpf('1e-27')
    # Independent endpoint-basis derivative, sampled at all extrema plus 17 grid points.
    def alternate(t):
        return linear+((6*t*t-6*t)*va+(3*t*t-4*t+1)*ma+
                       (-6*t*t+6*t)*vb+(3*t*t-2*t)*mb)/h
    worst=mp.mpf(0)
    for t in hp+[mp.mpf(k)/16 for k in range(17)]:
        diff=abs(alternate(t)-dh(t));worst=max(worst,diff)
        assert diff<mp.mpf('1e-60')
        assert abs(alternate(t))<=L+mp.mpf('1e-60')
        x=a+h*t
        assert abs(f4(x))<=M*(1+mp.mpf('1e-60'))
    return dict(left=a,right=b,h=h,U=U,B=B,M4=M,L_H=L,
                M4_second_method_relative_difference=abs(M2-M)/M,
                derivative_formula_max_difference=worst)


def calculate(rows_by_h, dps):
    results=[];per_cells={}
    with mp.workdps(dps):
        # Analytic f4 formula and f5 roots also cross-check through numerical differentiation.
        def exact(x):return x*mp.erfc(-x/mp.sqrt(2))/2
        for x in [mp.mpf('-4'),mp.mpf('-.7'),mp.mpf('0'),mp.mpf('1.5'),mp.mpf('3')]:
            assert abs(mp.diff(exact,x,4)-f4(x))<mp.mpf('1e-60')
        for x in [0,-mp.sqrt(2),mp.sqrt(2),-3,3]:
            assert abs(mp.diff(f4,x))<mp.mpf('1e-60')
        for h_float,source_rows in rows_by_h.items():
            h=mp.mpf(h_float)
            cells=[cell(mp.mpf(r['left']),mp.mpf(r['right']),r['uniform_interval_mae']) for r in source_rows]
            assert len(cells)==int(128/h)
            per_cells[str(h_float)]=cells
            for lo,hi in [(-5,5),(-64,64)]:
                chosen=[c for c in cells if c['left']>=lo and c['right']<=hi]
                length=mp.mpf(hi-lo)
                assert mp.fsum(c['h'] for c in chosen)==length
                U=mp.fsum(c['h']*c['U'] for c in chosen)/length
                B=mp.fsum(c['h']*c['B'] for c in chosen)/length
                L=max(c['L_H'] for c in chosen);slack=B-U
                assert slack>0
                xs=[chosen[0]['left']]+[c['right'] for c in chosen]
                precision=[]
                for p in range(11,31):
                    A=2**p;S=int(A*h);C=S*S
                    deviations=[]
                    for x in xs:
                        v,m=generator_values(x,A,C)
                        deviations.append((value_error(x,v,A),slope_error(x,m,C),x))
                    vd=max(deviations,key=lambda t:t[0]);md=max(deviations,key=lambda t:t[1])
                    input_bound=L/(2*A)
                    value_bound=vd[0];slope_bound=h*md[1]/4
                    output_bound=mp.mpf(1)/A
                    Q_bound=input_bound+value_bound+slope_bound+output_bound
                    precision.append(dict(power=p,A=A,C=C,
                        input_rounding_bound=ds(input_bound),endpoint_value_bound=ds(value_bound),
                        endpoint_slope_bound=ds(slope_bound),max_slope_error=ds(md[1]),
                        final_floor_bound=ds(output_bound),Q_bound=ds(Q_bound),
                        Q_bound_over_U=ds(Q_bound/U),total_error_upper_bound=ds(U+Q_bound),
                        value_maximizer=ds(vd[2]),slope_maximizer=ds(md[2]),
                        passes_sufficient_condition=bool(Q_bound<=slack),
                        bound_margin=ds(slack-Q_bound)))
                passing=[p for p in precision if p['passes_sufficient_condition']]
                results.append(dict(h=h_float,domain=[lo,hi],cells=len(chosen),
                    U=ds(U),B=ds(B),slack=ds(slack),allowed_ratio=ds(slack/U),
                    allowed_percent=float(100*slack/U),L_H=ds(L),
                    first_bound_passing=passing[0] if passing else None,precisions=precision))
            print('completed',dps,'digits, h=',h_float,flush=True)
    return results,per_cells


def main(out):
    out.mkdir(exist_ok=False)
    (out/'source').mkdir()
    sources={};rows_by_h={}
    shutil.copyfile(__file__,out/'source/theory_budget.py')
    for h,folder in FOLDERS.items():
        p=BASE/folder/'uniform_interval_stats.csv'
        rows=list(csv.DictReader(p.open()))
        rows.sort(key=lambda r:float(r['left']))
        assert float(rows[0]['left'])==-64 and float(rows[-1]['right'])==64
        for a,b in zip(rows,rows[1:]):assert a['right']==b['left'] or float(a['right'])==float(b['left'])
        rows_by_h[h]=rows;sources[str(p.relative_to(ROOT))]=sha(p)
        shutil.copyfile(p,out/'source'/f'h{h:g}_uniform_interval_stats.csv')
        for name in ['precision_checks.json','independent_integral_checks.json','reference_checks.json','manifest.json']:
            p=BASE/folder/name
            if p.exists():sources[str(p.relative_to(ROOT))]=sha(p)
    for relative in ['scripts/hermite_precision_bench/run.py','output/gelu-quantization-threshold-2026-09-22/experiment.py']:
        p=ROOT/relative;sources[relative]=sha(p)
        shutil.copyfile(p,out/'source'/('generator_reference.py' if p.name=='run.py' else 'historical_experiment.py'))
    protocol=dict(domains=[[-5,5],[-64,64]],widths=list(FOLDERS),powers=list(range(11,31)),
        target='Preserve classical unquantized Hermite mean-error upper bound B; NOT retain actual error within 2%',
        B_cell='h^4 * max_cell(abs(f4)) / 720',
        criterion='Q_bound <= B-U (sufficient, not necessary)',
        Q_bound='L_H/(2*A) + max_endpoint_value_error + h*max_endpoint_slope_error/4 + 1/A',
        precision='A=input/output and endpoint values; S=A*h; C=S^2 slopes; no float32 casts',
        generator='exact operation order in scripts/hermite_precision_bench/run.py; float64 generation error included',
        reference_U='existing high-precision uniform_interval_stats.csv; weighted by interval length',
        arithmetic='mpmath 80 and 120 decimal digits; no directed-rounding interval certificate',
        interpretation='First conservative-bound passing power in 11..30; not smallest actual passing precision',
        source_sha256=sources,analysis_sha256=sha(__file__))
    save(out/'protocol.json',protocol);(out/'protocol.sha256').write_text(sha(out/'protocol.json')+'\n')
    low,_=calculate(rows_by_h,80)
    high,cells=calculate(rows_by_h,120)
    checks=[]
    with mp.workdps(100):
        for a,b in zip(low,high):
            assert a['h']==b['h'] and a['domain']==b['domain']
            for name in ['U','B','slack','allowed_ratio','L_H']:
                assert abs(mp.mpf(a[name])-mp.mpf(b[name]))<abs(mp.mpf(b[name]))*mp.mpf('1e-55')
            for p,q in zip(a['precisions'],b['precisions']):
                assert p['passes_sufficient_condition']==q['passes_sufficient_condition']
                assert abs(mp.mpf(p['Q_bound'])-mp.mpf(q['Q_bound']))<mp.mpf(q['Q_bound'])*mp.mpf('1e-55')
            checks.append(dict(h=a['h'],domain=a['domain'],precision_decisions_identical=True,
                aggregate_values_relative_agreement='better than 1e-55'))
    percell=[]
    for h,items in cells.items():
        percell.append(dict(h=float(h),cells=[{k:ds(v) for k,v in c.items()} for c in items]))
    save(out/'per_cell.json',percell)
    minima=[]
    for domain in [[-5,5],[-64,64]]:
        rr=[r for r in high if r['domain']==domain]
        limiting=min(rr,key=lambda r:float(r['allowed_ratio']))
        minima.append(dict(domain=domain,common_ratio=limiting['allowed_ratio'],common_percent=limiting['allowed_percent'],limiting_h=limiting['h'],covers_only_widths=list(FOLDERS)))
        with mp.workdps(100):
            for r in rr:
                passing=[p for p in r['precisions'] if mp.mpf(p['Q_bound_over_U'])<=mp.mpf(limiting['allowed_ratio'])]
                r['first_bound_passing_common_threshold']=passing[0] if passing else None
    save(out/'results.json',dict(results=high,common_thresholds=minima,
        numerical_audit=dict(passed=True,precision_checks=checks,
            f4_verified_by_independent_differentiation=True,
            extrema_candidates_checked_by_polynomial_roots_and_dense_grid=True,
            Hermite_derivative_checked_by_independent_basis_formula=True,
            interval_arithmetic_certificate=False),
        important='This verifies a numerically evaluated conservative sufficient condition, not an exact minimum or a sample-only average claim.'))
    lines=['Hermite 理論誤差上限檢查','目標：量化後仍保住原本 Hermite 理論平均誤差上限。',
        '量化界包含輸入取整、實際端點與斜率儲存誤差、最後輸出向下取整。',
        '首個通過倍率是「依保守界數值核對通過」的最低掃描倍率，不是實際最低精度。',
        '80/120位數值核對通過；不是區間算術的嚴格認證。','']
    for domain in [[-5,5],[-64,64]]:
        lines.append(f'範圍 {domain}，均勻連續輸入：')
        lines.append('格寬 | 原插值平均誤差 U | 理論上限 B | 各格寬可用量化額度比例 | 依自身額度首過倍率 | 依四種共用門檻首過倍率')
        for r in high:
            if r['domain']!=domain:continue
            f=r['first_bound_passing'];first=f"2^{f['power']}={f['A']:,}" if f else '2^11至2^30無法確認'
            c=r['first_bound_passing_common_threshold'];common_first=f"2^{c['power']}={c['A']:,}" if c else '2^11至2^30無法確認'
            lines.append(f"{r['h']:g} | {float(r['U']):.9e} | {float(r['B']):.9e} | {r['allowed_percent']:.6f}% | {first} | {common_first}")
        common=next(v for v in minima if v['domain']==domain)
        lines.append(f"四種格寬共用門檻：{common['common_percent']:.6f}%（受格寬{common['limiting_h']:g}限制）")
        lines.append('')
    lines+=['這些額度是原理論界與實際插值誤差之間的餘裕，不能當成最佳誤差比例。',
        '共同門檻只涵蓋這四種格寬；不能直接宣稱所有更細格寬也適用。',
        '理論適用標準Hermite的真實端點值與導數，不直接套用其他近似公式。',
        '本次未跑模型推論、ZKP成本、或改動任何既有總覽。']
    (out/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    save(out/'artifact_hashes.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='artifact_hashes.json'})
    print('\n'.join(lines),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);args=p.parse_args();main(args.out.resolve())
