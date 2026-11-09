"""Ideal curve feasibility: cubic Hermite(GELU) vs x*cubic Hermite(Phi).

No proving-time, memory, fixed-point or model measurements.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import mpmath as mp
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'output/gelu-equal-cells-small-proof-2026-11-03/comparison_summary.json'
TARGETS={12:'H05',24:'H025',48:'H0125'}

def fast(n,kind):
    density=lambda x:np.exp(-x*x/2)/np.sqrt(2*np.pi)
    total=0.;peak=0.
    for a in np.linspace(-4,2,n+1)[:-1]:
        h=6/n;b=a+h;f0,f1=ndtr(a),ndtr(b);d0,d1=density(a),density(b)
        if kind=='gelu':f0,f1,d0,d1=a*f0,b*f1,f0+a*d0,f1+b*d1
        def err(x):
            t=(x-a)/h
            v=(2*t**3-3*t*t+1)*f0+(t**3-2*t*t+t)*h*d0+(-2*t**3+3*t*t)*f1+(t**3-t*t)*h*d1
            return (x*v if kind=='phi' else v)-x*ndtr(x)
        total+=quad(lambda x:abs(err(x)),a,b,epsabs=1e-16,epsrel=1e-8,limit=100)[0]
        for l,r in zip(np.linspace(a,b,9)[:-1],np.linspace(a,b,9)[1:]):
            z=minimize_scalar(lambda x:-abs(err(x)),bounds=(l,r),method='bounded')
            peak=max(peak,abs(err(z.x)))
    return dict(cells=n,mean_abs=total/6,max_abs=peak)

def precise(n):
    mp.mp.dps=70
    phi=lambda x:mp.erfc(-x/mp.sqrt(2))/2
    pdf=lambda x:mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
    g=lambda x:x*phi(x)
    dg=lambda x:phi(x)+x*pdf(x)
    F=lambda x:((x*x-1)*phi(x)+x*pdf(x))/2
    h=mp.mpf(6)/n;area=mp.mpf(0);identity_error=mp.mpf(0);roots_count=0
    for j in range(n):
        a=mp.mpf(-4)+j*h;b=a+h
        def cubic(f,d):
            p,q=f(a),f(b);u,v=d(a),d(b)
            return [p,u,3*(q-p)/h**2-(2*u+v)/h,2*(p-q)/h**3+(u+v)/h**2]
        cp=cubic(phi,pdf);cg=cubic(g,dg)
        cq=[a*cp[0],cp[0]+a*cp[1],cp[1]+a*cp[2],cp[2]+a*cp[3],cp[3]]
        ev=lambda co,t:mp.fsum(c*t**k for k,c in enumerate(co))
        e=lambda t:g(a+t)-ev(cq,t)
        for i in range(17):
            t=h*i/16
            identity_error=max(identity_error,abs(ev(cq,t)-ev(cg,t)-cp[3]*t*t*(t-h)**2))
        roots=[];grid=[h*i/64 for i in range(1,64)]
        for l,r in zip(grid[:-1],grid[1:]):
            fl,fr=e(l),e(r)
            if fl*fr<0:
                for _ in range(180):
                    m=(l+r)/2;fm=e(m)
                    if fl*fm<0:r=m
                    else:l=m;fl=fm
                roots.append((l+r)/2)
        points=[mp.mpf(0),*roots,h];roots_count+=len(roots)
        for l,r in zip(points[:-1],points[1:]):
            signed=F(a+r)-F(a+l)-mp.fsum(c*(r**(k+1)-l**(k+1))/(k+1) for k,c in enumerate(cq))
            area+=abs(signed)
    assert identity_error<mp.mpf('1e-60')
    # Separate absolute-error integration of the endpoint basis, not the power basis.
    gl,gw=np.polynomial.legendre.leggauss(512);u=(gl+1)/2
    nodes=np.linspace(-4,2,n+1);a=nodes[:-1,None];b=nodes[1:,None];h=b-a;x=a+h*u
    pdfn=lambda x:np.exp(-x*x/2)/np.sqrt(2*np.pi)
    hp=(2*u**3-3*u*u+1)*ndtr(a)+(u**3-2*u*u+u)*h*pdfn(a)+(-2*u**3+3*u*u)*ndtr(b)+(u**3-u*u)*h*pdfn(b)
    independent=float(np.sum(abs(x*(ndtr(x)-hp))*gw*h/2)/6)
    value=float(area/6)
    assert abs(value-independent)<max(2e-14,value*2e-7)
    return dict(mean_abs=mp.nstr(area/6,60),independent_GL512=independent,
        quartic_identity_max_residual=mp.nstr(identity_error,10),interior_sign_changes=roots_count,
        method='70-digit analytic integrals split at numerically isolated sign changes; independent512-point absolute quadrature',passed=True)

def main(out):
    assert not out.exists();out.mkdir(parents=True)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    reference=json.loads(SOURCE.read_text())['variants']
    (out/'plan.json').write_text(json.dumps(dict(scope=[-4,2],uniform_cells=[12,24,48],
        compare='H3(GELU) versus x*H3(Phi); accurate analytic endpoint derivatives',
        source=str(SOURCE),source_sha256=sha(SOURCE),no_proofs_or_model=True,
        limitations='Ideal real-valued curves only; no fixed-point/proof timing estimates'),indent=2)+'\n')
    search={n:fast(n,'phi') for n in range(2,49)};pairs={};checks={}
    selected=set(TARGETS)
    for n,refid in TARGETS.items():
        target=reference[refid]['ideal_mean_abs']
        m=next(k for k in sorted(search) if search[k]['mean_abs']<=target)
        selected.update([m,m-1])
        pairs[str(n)]=dict(direct_hermite_cells=n,direct_hermite_mean=target,
            same_cells_phi_hermite=search[n],same_cells_error_ratio=search[n]['mean_abs']/target,
            phi_hermite_cells_meeting_target=m,matched_mean=search[m]['mean_abs'],
            previous_count=search[m-1],cell_reduction_percent=100*(1-m/n))
    for n in sorted(selected):
        checks[str(n)]=precise(n)
        assert abs(float(checks[str(n)]['mean_abs'])-search[n]['mean_abs'])<2e-13
    result=dict(passed=True,pairs=pairs,independent_checks=checks,search=search,
        identity='x*H3(Phi)(x)=H3(x*Phi)(x)+c3*(x-a)^2*(x-b)^2, c3=cubic coefficient of H3(Phi) in local x-a',
        proof_cost='Not measured. Four coefficients both; Phi-Hermite times x is a structured quartic, includes extra multiplication and potentially wider remainder bounds.',
        scope='Numerical feasibility in [-4,2]; not a universal dominance guarantee or globally optimized design')
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Hermite Φ再乘x：初步精度評估','',
        '範圍[-4,2]，相同均勻節點；H3使用真實端點值與解析斜率。本次只評估理想曲線，不是固定點電路或模型實測。','',
        '| 格數 | 直接Hermite GELU平均絕對誤差 | Hermite Φ乘x平均絕對誤差 | 誤差比例 |',
        '|---:|---:|---:|---:|']
    for n,p in pairs.items():lines.append(f'| {n} | {p["direct_hermite_mean"]:.12e} | {float(checks[n]["mean_abs"]):.12e} | {p["same_cells_error_ratio"]:.6f} |')
    lines+=['','| 直接Hermite格數 | Φ-Hermite達到同一誤差上限的候選格數 | 候選平均誤差 |','|---:|---:|---:|']
    for p in pairs.values():
        m=p['phi_hermite_cells_meeting_target'];lines.append(f'| {p["direct_hermite_cells"]} | {m} | {float(checks[str(m)]["mean_abs"]):.12e} |')
    lines+=['','結構：若Φ的三次Hermite局部最高係數為c3，則x*H3(Φ)=H3(GELU)+c3*(x-a)^2*(x-b)^2。兩種方式都吻合GELU端點值與斜率；乘x方案多了一項四次修正，這項修正在本次範圍降低了平均誤差，不保證任意函數/格點都更好。', '',
        '運算：兩組都可只存4係數，但乘x方案最終是四次式，需要額外乘法。固定點商餘數、約束次數或中間欄位也可能增加；不能把少16.7%～18.75%格數直接當成proving time或memory改善。', '',
        '若沿用每格一表列、6保留列，12→10與24→20仍需要32列，48→39仍需要64列；未跨容量級距。未建立新電路或量測時間/記憶體。', '',
        '已測均勻2至48格；表中的候選是此離散測試範圍內第一個達標者，不是所有非均勻/其他插值方案的全域最小。選定各組及相鄰較少格數以70位積分與獨立512點絕對誤差積分核對；非嚴格區間算術證書。']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n');shutil.copy2(__file__,out/Path(__file__).name)
    (out/'artifact_hashes.json').write_text(json.dumps({str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='artifact_hashes.json'},indent=2)+'\n')
    print(json.dumps(pairs,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();main(a.output)
