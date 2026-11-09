"""Numerical layout proposal, not a proof benchmark or a model experiment.

One symmetric central cell; density-guided subdivisions on each side.
All final nodes snap to 2^-24 and final curve MAE is independently integrated.
"""
import argparse
import hashlib
import json
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

ROOT=Path(__file__).resolve().parents[2]
S=1<<24
SOURCE=ROOT/'output/gelu-equal-mae-small-proof-2026-11-03/accuracy.json'
U=np.linspace(0,4,200001)
RHO=(U*U*np.exp(-U*U/2)/np.sqrt(2*np.pi))**(1/3)
CDF=cumulative_trapezoid(RHO,U,initial=0)

def density_integral(x): return np.interp(x,U,CDF)
def primitive(x): return ((x*x-1)*ndtr(x)+x*np.exp(-x*x/2)/np.sqrt(2*np.pi))/2
def error(nodes):
    a,b=nodes[:-1],nodes[1:]
    # Both one-sided cells and the symmetric central cell underestimate GELU.
    return float(np.sum(primitive(b)-primitive(a)-(b-a)/6*((2*a+b)*ndtr(a)+(a+2*b)*ndtr(b)))/6)

def candidate(n):
    def build(b,left_count):
        right_count=n-1-left_count
        left=np.interp(np.linspace(density_integral(b),density_integral(4),left_count+1),CDF,U)
        right=np.interp(np.linspace(density_integral(b),density_integral(2),right_count+1),CDF,U)
        return np.r_[-left[::-1],right]
    guess=round((n-1)*density_integral(4)/(density_integral(4)+density_integral(2)))
    best=None
    for left in range(max(1,guess-2),min(n-2,guess+2)+1):
        opt=minimize_scalar(lambda b:error(build(b,left)),bounds=(.00001,min(.9,3/n**.6)),method='bounded',options={'xatol':1e-10})
        result=(opt.fun,build(opt.x,left),left)
        if best is None or result[0]<best[0]:best=result
    return best

def main(out):
    assert not out.exists()
    out.mkdir(parents=True);(out/'nodes').mkdir()
    ref=json.loads(SOURCE.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    plan=dict(scope=[-4,2],targets={n:ref['cases'][n]['ideal']['mean_abs'] for n in ['PL98','PL381','PL1526']},
        source=str(SOURCE),source_sha256=sha(SOURCE),script_sha256=sha(Path(__file__)),
        rule='density proportional to (x^2*normal_pdf(x))^(1/3), one symmetric central cell; optimize central half-width and five nearby left/right cell allocations',
        search='integer binary search in this family, then check adjacent count; not global minimum proof',
        node_quantum='1/16777216',only_numerical_curve_analysis=True,no_proof_or_model_run=True)
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    mp.mp.dps=70
    phi=lambda x:mp.erfc(-x/mp.sqrt(2))/2
    F=lambda x:((x*x-1)*phi(x)+x*mp.exp(-x*x/2)/mp.sqrt(2*mp.pi))/2
    gl,gw=np.polynomial.legendre.leggauss(48)
    cache={};results={}
    def get(n):
        if n not in cache:cache[n]=candidate(n)
        return cache[n]
    for name,target_text in plan['targets'].items():
        target=float(target_text);lo,hi=5,1600
        while hi-lo>1:
            mid=(hi+lo)//2
            if get(mid)[0]<=target:hi=mid
            else:lo=mid
        _,raw,left_count=get(hi)
        integers=np.rint(raw*S).astype(np.int64)
        assert integers[0]==-4*S and integers[-1]==2*S and np.all(np.diff(integers)>0)
        assert integers[left_count]==-integers[left_count+1]
        nodes=[mp.mpf(int(v))/S for v in integers]
        signed=mp.mpf(0);absolute=mp.mpf(0)
        contributions=[]
        for a,b in zip(nodes[:-1],nodes[1:]):
            pa,pb=phi(a),phi(b)
            exact=F(b)-F(a)-(b-a)/6*((2*a+b)*pa+(a+2*b)*pb)
            assert exact>=0
            numerical=mp.mpf(0)
            for t,w in zip(gl,gw):
                x=(a+b)/2+(b-a)/2*mp.mpf(float(t));v=mp.mpf(float(w))
                e=x*(phi(x)-(pa+(pb-pa)*(x-a)/(b-a)))
                assert e>=-mp.mpf('1e-60')
                numerical+=v*abs(e)*(b-a)/2
            signed+=exact;absolute+=numerical;contributions.append(float(exact/6))
        mae=signed/6
        assert abs(mae-absolute/6)<mp.mpf('1e-17')
        assert mae<=mp.mpf(target_text)
        n=len(nodes)-1;uniform=ref['cases'][name]['ideal']['cells']
        result=dict(cells=n,uniform_reference=name,uniform_cells=uniform,uniform_mean_abs=target_text,
            mean_abs=mp.nstr(mae,55),independent_abs_quadrature_mean=mp.nstr(absolute/6,55),
            mean_change_percent=float(100*(mae/mp.mpf(target_text)-1)),cells_saved_percent=100*(1-n/uniform),
            left_cells=left_count,right_cells=n-1-left_count,
            head=[float(nodes[0]),float(nodes[1])],middle=[float(nodes[left_count]),float(nodes[left_count+1])],tail=[float(nodes[-2]),float(nodes[-1])],
            min_width=float(min(b-a for a,b in zip(nodes[:-1],nodes[1:]))),max_width=float(max(b-a for a,b in zip(nodes[:-1],nodes[1:]))),
            previous_count_family_error=get(n-1)[0],passed=True,
            main_table_capacity_estimate=2**int(np.ceil(np.log2(n+1+6))),
            note='capacity estimate assumes same 6 reserved rows and one row/cell; nonuniform circuit not built or timed')
        results[name]=result
        (out/'nodes'/f'{name}_nonuniform.json').write_text(json.dumps([float(x) for x in nodes],indent=2)+'\n')
        (out/'nodes'/f'{name}_cell_errors.json').write_text(json.dumps(contributions,indent=2)+'\n')
    result=dict(passed=True,cases=results,search_evaluations={str(n):dict(mean_abs=v[0],left_cells=v[2]) for n,v in sorted(cache.items())},
        sources=['https://dlmf.nist.gov/3.3.E5','https://itl.nist.gov/div898/handbook/eda/section3/eda3661.htm'],
        limits=['Candidate family, not globally optimal','Curve accuracy only; no proving time or memory measurements','Final node positions snapped, coefficient/output quantization not simulated','Not a PPL/model experiment'])
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    first=results['PL98'];nodefile=out/'nodes/PL98_nonuniform.json';nodes=np.array(json.loads(nodefile.read_text()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,1,figsize=(10,6),layout='constrained',sharex=True)
    x=np.linspace(-4,2,2001)
    axs[0].plot(x,ndtr(x),color='#333333',label='Exact Phi(x)')
    axs[0].plot(nodes,ndtr(nodes),'o-',color='#dd8933',ms=2,lw=.7,label='82-cell endpoint interpolation')
    axs[0].set_ylabel('Phi(x)');axs[0].legend();axs[0].set_title('Wider center, denser bends; scope [-4, 2]')
    axs[1].stairs(np.diff(nodes),nodes,color='#3167a5');axs[1].set_ylabel('Cell width');axs[1].set_xlabel('x')
    for a in axs:a.spines[['top','right']].set_visible(False)
    fig.savefig(out/'layout.png',dpi=160);plt.close(fig)
    lines=['# Φ線性插值：中央單格與轉彎處加密','',
        '沿用[-4,2]與前輪線性Φ的三個曲線平均絕對誤差目標。只做數值配置，未實作新電路或量測proving time、memory、PPL。','',
        '| 原均勻格數 | 新配置格數 | 省格數 | 新GELU平均絕對誤差 | 相對原誤差變化 |',
        '|---|---:|---:|---:|---:|']
    for r in results.values():lines.append(f'| {r["uniform_cells"]} | {r["cells"]} | {r["cells_saved_percent"]:.2f}% | {float(r["mean_abs"]):.12e} | {r["mean_change_percent"]:+.4f}% |')
    l=first['left_cells'];b=first['middle'];head=first['head'];tail=first['tail']
    lines+=['','## 82格配置','', '| 區域 | 格數 | 說明 |','|---|---:|---|',
        f'| [{head[0]:.8f},{head[1]:.8f}] | 1 | 左端 |',
        f'| [{head[1]:.8f},{b[0]:.8f}] | {l-1} | 不等距，轉彎處更密 |',
        f'| [{b[0]:.8f},{b[1]:.8f}] | 1 | 中央跨零點 |',
        f'| [{b[1]:.8f},{tail[0]:.8f}] | {first["right_cells"]-1} | 不等距，轉彎處更密 |',
        f'| [{tail[0]:.8f},{tail[1]:.8f}] | 1 | 右端仍有曲率，不能大幅放寬 |','',
        '表格小數僅供閱讀；正式節點以nodes/*.json為準，皆在2^-24刻度。所有格子均以左右端點的真實Φ值連線，再乘回x，未用常數截尾。', '',
        '推導：局部線性插值的GELU絕對誤差積分約為 |x Φ″(x)| h³/12。固定格數下，最小化平均誤差的漸近節點密度正比於 (x² φ(x))^(1/3)，φ(x)為標準常態密度；因此最密處約在±√2，而非只根據Φ的彎曲度選±1。這是本次推導的初始配置規則，有限格數需重新積分驗證。', '',
        '在每格一表列、6保留列的相同容量估算下，三組主表仍需128/512/2048列，未跨過前輪容量級距。非均勻選格需要證明左右邊界，不能從省約16%格數直接宣稱proving time或memory下降。', '',
        '70位原函數積分與獨立48點絕對誤差積分核對通過；本次只搜尋固定密度家族及附近左右格數分配，不宣稱全域最少格數。', '',
        '來源：[NIST插值誤差公式](https://dlmf.nist.gov/3.3.E5)、[NIST標準常態定義](https://itl.nist.gov/div898/handbook/eda/section3/eda3661.htm)。配置與數字由本地程式計算。']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    (out/'artifact_hashes.json').write_text(json.dumps({str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='artifact_hashes.json'},indent=2)+'\n')
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();main(a.output)
