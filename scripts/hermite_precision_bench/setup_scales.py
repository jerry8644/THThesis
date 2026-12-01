"""Prepare seven shared-scale Hermite tables using measured Q <= U/10.

Run with the project Python and a NEW output directory. No model/proof runs.
"""
from pathlib import Path
from fractions import Fraction
import argparse
import ctypes
import json
import math
import shutil
import subprocess
import numpy as np
import mpmath as mp
from scipy.integrate import quad
from scipy.optimize import brentq
from shared_scale import ROOT, f, fp, save, sha

OLD = ROOT / 'output/hermite-shared-scale-2026-11-18'
WIDTHS = [8., 4., 2., 1., .5, .25, .125]


def hermite(x, h):
    a = np.floor(x/h)*h
    t = (x-a)/h
    return ((2*t**3-3*t*t+1)*f(a)+(-2*t**3+3*t*t)*f(a+h)
            +h*((t**3-2*t*t+t)*fp(a)+(t**3-t*t)*fp(a+h)))


def coarse_integral(h):
    """Independent double quadrature / 70-digit endpoint-form integration."""
    mp.mp.dps = 70
    mf = lambda x: x*mp.erfc(-x/mp.sqrt(2))/2
    md = lambda x: mp.erfc(-x/mp.sqrt(2))/2+x*mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
    total = mp.mpf(0)
    double_total = 0.
    cells = []
    for a in np.arange(math.floor(-5/h)*h, 5, h):
        lo, hi = max(-5., a), min(5., a+h)
        aa, hh = mp.mpf(float(a)), mp.mpf(h)
        va, vb, ma, mb = mf(aa), mf(aa+hh), md(aa), md(aa+hh)
        def err(x):
            t = (x-aa)/hh
            return mf(x)-((2*t**3-3*t*t+1)*va+(-2*t**3+3*t*t)*vb
                          +hh*((t**3-2*t*t+t)*ma+(t**3-t*t)*mb))
        # Locate sign changes, refine with arbitrary precision; endpoints excluded.
        grid = np.linspace(lo, hi, 257)
        vals = [err(mp.mpf(float(x))) for x in grid]
        roots = []
        for l, r, el, er in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
            if el*er < 0:
                root = mp.findroot(err, (float(l), float(r)), solver='anderson')
                if lo < root < hi and all(abs(root-z)>mp.mpf('1e-30') for z in roots):
                    roots.append(root)
        bounds = [mp.mpf(lo), *sorted(roots), mp.mpf(hi)]
        val = sum(abs(mp.quad(err, [l, r])) for l, r in zip(bounds[:-1], bounds[1:]))
        dq = quad(lambda x: abs(float(f(x)-hermite(x, h))), lo, hi,
                  points=[float(r) for r in roots], epsabs=1e-13, epsrel=1e-11)[0]
        assert abs(float(val)-dq) < 1e-11
        total += val
        double_total += dq
        cells.append(dict(left=lo, right=hi, roots=[str(r) for r in roots], integral=str(val)))
    return float(total/10), dict(high_precision_U=str(total/10), independent_U=double_total/10, cells=cells)


def oracle(X, v, m, A, h):
    S = int(A*h)
    j = min((int(X)+64*A)//S, len(v)-2)
    t = Fraction(int(X)+64*A-j*S, S)
    z = ((2*t**3-3*t*t+1)*int(v[j])+(-2*t**3+3*t*t)*int(v[j+1])
         +Fraction(h)*((t**3-2*t*t+t)*int(m[j])+(t**3-t*t)*int(m[j+1])))
    return z.numerator//z.denominator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'tables').mkdir()
    (out/'source').mkdir()
    sources = [Path(__file__), Path(__file__).with_suffix('.cpp'), Path(__file__).with_name('shared_scale.py')]
    oldfiles = [OLD/'results.json', OLD/'plan.json', OLD/'one_vs_two_orders.json',
                OLD/'inputs_screen.npy', OLD/'inputs_confirm.npy']
    plan = dict(widths=WIDTHS, table_domain=[-64,64], evaluation_domain=[-5,5],
                input_scale_equals_output_scale_equals_value_scale_equals_slope_scale=True,
                selection='For each h, smallest p in max(0,-log2(h))..26 passing Q<=U/10 in BOTH existing batches; scan all powers.',
                threshold_ratio=.1, rounding='nearest-even input/values/slopes; floor output ONCE; exact integer intermediates',
                scope='GELU function accuracy only; no model/proof benchmark; sampled criterion, not pointwise bound',
                source_hashes={str(p.relative_to(ROOT)):sha(p) for p in sources},
                input_source_hashes={str(p.relative_to(ROOT)):sha(p) for p in oldfiles})
    save(out/'plan.json', plan)
    (out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
    for p in sources: shutil.copy2(p, out/'source'/p.name)
    for batch in ['screen', 'confirm']: shutil.copy2(OLD/f'inputs_{batch}.npy', out/f'inputs_{batch}.npy')
    subprocess.run(['clang++','-std=c++17','-O3','-shared','-fPIC',str(sources[1]),'-o',str(out/'setup_scales.dylib')],check=True)
    lib = ctypes.CDLL(str(out/'setup_scales.dylib'))
    arr = np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags='C_CONTIGUOUS')
    lib.setup_eval.argtypes = [arr,ctypes.c_int64,arr,arr,*([ctypes.c_int64]*4),arr]
    lib.setup_eval.restype = ctypes.c_int
    def evaluate(X,v,m,A,h):
        Y = np.empty(len(X),dtype=np.int64)
        hn,hd = Fraction(h).as_integer_ratio()
        assert lib.setup_eval(X,len(X),v,m,len(v)-1,A,hn,hd,Y)==0
        return Y
    old = json.loads((OLD/'results.json').read_text())['rows']
    inputs = {b:np.load(out/f'inputs_{b}.npy') for b in ['screen','confirm']}
    rows, selected, checks, integrals = [], [], [], {}
    replay_count = 0
    for h in WIDTHS:
        if h<=1: U = next(r['U'] for r in old if r['h']==h)
        else: U, integrals[str(h)] = coarse_integral(h)
        knots = np.arange(-64,64+h/2,h)
        # Preserve the existing endpoint generator's exact operation order.
        fv = np.array([float(z)*(.5*(1+math.erf(float(z)/math.sqrt(2)))) for z in knots])
        fm = np.array([.5*(1+math.erf(float(z)/math.sqrt(2)))+float(z)*math.exp(-float(z)**2/2)/math.sqrt(2*math.pi) for z in knots])
        references = {b:(f(x),hermite(x,h)) for b,x in inputs.items()}
        groups = []
        for p in range(max(0,-round(math.log2(h))),27):
            A = 2**p
            S = int(A*h)
            hn,hd = Fraction(h).as_integer_ratio()
            v,m = np.rint(A*fv).astype(np.int64),np.rint(A*fm).astype(np.int64)
            # Absolute sums of all expanded terms, including transient products.
            bound = (11*hd*max(abs(int(z)) for z in v)+6*hn*max(abs(int(z)) for z in m))*S**3
            assert bound < 2**127 and hd*S**3 < 2**127
            per_batch = {}
            for batch,x in inputs.items():
                F,H = references[batch]
                X = np.rint(A*x).astype(np.int64)
                yi = evaluate(X,v,m,A,h)
                Y = yi.astype(np.float64)/A
                us = float(np.mean(abs(F-H)))
                E,Q = float(np.mean(abs(F-Y))),float(np.mean(abs(H-Y)))
                assert abs(E-us)<=Q+1e-16
                row = dict(h=h,power=p,A=A,C=A,batch=batch,n=len(x),U=U,U_sample=us,E=E,Q=Q,
                           Q_over_U=Q/U,passed=Q<=U/10,output_int_sha256=__import__('hashlib').sha256(yi.tobytes()).hexdigest())
                prior = next((r for r in old if r['h']==h and r['power']==p and r['batch']==batch),None)
                if prior:
                    assert row['output_int_sha256']==prior['output_int_sha256']
                    assert E==prior['E'] and Q==prior['Q']
                    replay_count += 1
                rows.append(row)
                per_batch[batch]=row
            groups.append(per_batch)
        chosen = next(g for g in groups if all(r['passed'] for r in g.values()))
        r = chosen['confirm']; p,A = r['power'],r['A']
        lower = [g for g in groups if g['confirm']['power']<p]
        assert all(not all(z['passed'] for z in g.values()) for g in lower)
        v,m = np.rint(A*fv).astype(np.int64),np.rint(A*fm).astype(np.int64)
        table = dict(h=h,power=p,A=A,C=A,input_scale=A,output_scale=A,value_scale=A,slope_scale=A,
                     domain=[-64,64],cells=len(knots)-1,step_int=int(A*h),knots=knots.tolist(),
                     knots_int=np.rint(knots*A).astype(np.int64).tolist(),values=v.tolist(),slopes=m.tolist(),
                     representation='Hermite endpoint values and raw derivatives; slope is NOT pre-multiplied by h',
                     rounding=plan['rounding'])
        filename=f'tables/h{h:g}.json'
        save(out/filename,table)
        # Check every boundary and adjacent tick, plus independent interior points.
        for cp in sorted({max(0,p-1),p}):
            ca=2**cp; cs=int(ca*h)
            if cs<1: continue
            cv,cm=np.rint(ca*fv).astype(np.int64),np.rint(ca*fm).astype(np.int64)
            xx=sorted({q for k in range(-64*ca,64*ca+1,cs) for q in [k-1,k,k+1] if -64*ca<=q<=64*ca})
            xx+=list(np.random.default_rng(20261118+cp).integers(-64*ca,64*ca+1,256))
            xx=np.array(xx,dtype=np.int64)
            yy=evaluate(xx,cv,cm,ca,h)
            assert all(int(y)==oracle(x,cv,cm,ca,h) for x,y in zip(xx,yy))
            checks.append(dict(h=h,power=cp,fraction_checks=len(xx)))
        selected.append(dict(interval=h,power=p,A=A,input_scale=A,output_scale=A,value_scale=A,slope_scale=A,
                             table=filename,table_sha256=sha(out/filename),measurements=chosen,
                             previous_power=lower[-1] if lower else None,all_lower_tested_powers_failed=True))
        print(f'h={h:g}: A=2^{p}={A}, Q/U={100*r["Q_over_U"]:.6f}%',flush=True)
        save(out/'results.json',dict(rows=rows))
        save(out/'integrals.json',integrals)
    save(out/'precision_config.json',dict(schema_version=1,threshold_ratio=.1,table_domain=[-64,64],evaluation_domain=[-5,5],configs=selected))
    for path,digest in plan['input_source_hashes'].items(): assert sha(ROOT/path)==digest
    save(out/'audit.json',dict(all_passed=True,all_seven_scales_equal=True,selected_count=len(selected),
                               settings_evaluated=len(rows),exact_old_result_replays=replay_count,
                               fraction_checks=checks,all_integer_bounds_passed=True,old_sources_unchanged=True))
    lines=['# 七種 interval 的共用精度倍率','',
           '每個 interval 各用一個 A；input、output、端點值、斜率全部同 A。',
           '選擇條件：平均量化誤差 Q ≤ 平均插值誤差 U / 10，兩批都需通過。',
           '表格範圍 [-64,64]；平均評估範圍 [-5,5]，沿用兩批共同均勻分層輸入（81,920／163,840 點）。',
           'U 為未量化 Hermite 與精確 GELU 的平均絕對誤差；Q 為量化輸出與未量化 Hermite 的平均絕對差。',
           'E 為量化輸出與精確 GELU 的總平均絕對誤差。主表數字採第二批。','',
           '| interval | 共用倍率 A | U | 門檻 U/10 | Q | Q/U | E |',
           '|---|---:|---:|---:|---:|---:|---:|']
    def sci(v):
        mant,ex=f'{v:.10e}'.split('e')
        return f'{mant} × 10^{int(ex)}'
    for c in selected:
        r=c['measurements']['confirm']
        lines.append(f'| {c["interval"]:g} | 2^{c["power"]} = {c["A"]:,} | {sci(r["U"])} | {sci(r["U"]/10)} | {sci(r["Q"])} | {100*r["Q_over_U"]:.6f}% | {sci(r["E"])} |')
    lines += ['', '## 使用方式','',
              '`precision_config.json` 提供七種 interval 的倍率與對應表格路徑；`tables/` 保存完整端點值及斜率整數。',
              '輸入 X = round_even(A*x)；端點值 V = round_even(A*f(x))；斜率 M = round_even(A*f\'(x))。',
              '斜率保存原始導數的倍率 A，公式中的 h 是幾何格寬，不能再當成另一個斜率倍率。',
              '令 S=A*h，j=min((X+64*A)//S, cells-1)，t=(X+64*A-j*S)/S。',
              'Y_int = floor((2t³−3t²+1)V[j] + (−2t³+3t²)V[j+1] + h((t³−2t²+t)M[j] + (t³−t²)M[j+1]))。',
              '實數輸出 Y=Y_int/A。中間使用精確整數／有理數，不可逐步取整。',
              '範圍外輸入拒絕；內部端點選右格，64 選最後一格。不同 interval 切換時需依目標 A 重新表示 input。','',
              '## 核對與限制','',
              '所有合法較小 2^p（從可表示格寬的非負 p 開始）均已掃描，選兩批均通過的最低倍率。',
              '四種既有 interval 的重疊設定，全部整數輸出指紋與 E/Q 逐值重現。',
              '新增 8/4/2 的 U 使用 70 位數值積分，並用另一個積分器核對；粗格跨出評估範圍的部分不納入平均。',
              '已核對整數上界、全部端點與相鄰刻度、隨機內點的獨立有理數計算。',
              '這是均勻函數樣本上的平均門檻，不是每點誤差保證，也未驗證完整模型表現或證明成本。',
              '端點值與斜率沿用既有雙精度生成順序，原始資料及正式模型雙圖不變。','',
              '重現：`.venv/bin/python scripts/hermite_precision_bench/setup_scales.py output/NEW_DIRECTORY`。']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print('All seven tables and audits completed.',flush=True)


if __name__=='__main__': main()
