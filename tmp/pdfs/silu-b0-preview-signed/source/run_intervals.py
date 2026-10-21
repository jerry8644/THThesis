"""Fresh uniform continuous MAE, with root-split numerical/analytic checks.

The older <=1-fourth-derivative-root-per-cell assumption fails for h=4,8.
Here Rolle's theorem and monotonic derivative intervals isolate *all* roots.
"""
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time

import mpmath as mp

HERE = Path(__file__).resolve().parent
WIDTHS = [2,1,.5,.25,.125]


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def f(x):
    return x*mp.sigmoid(x)


def fd(x, order):
    s=mp.sigmoid(x);q=s*(1-s)
    derivatives=[s,q,q*(1-2*s),q*(1-6*s+6*s*s),q*(1-14*s+36*s*s-24*s**3)]
    return x*derivatives[order]+(order*derivatives[order-1] if order else 0)



def cell(a,h):
    b=a+h
    sign=1 if b<=0 else -1
    def g(x,k=0): return sign**k*fd(sign*x,k)
    ya,yb,ma,mb=g(a),g(b),g(a,1),g(b,1)
    c=[ya,h*ma,-3*ya+3*yb-2*h*ma-h*mb,2*ya-2*yb+h*ma+h*mb]
    def poly(x,k=0):
        t=(x-a)/h
        return mp.fsum(c[n]*mp.factorial(n)/mp.factorial(n-k)*t**(n-k)/h**k for n in range(k,4))
    def residual(x,k=0):
        if k<2 and x in (a,b): return mp.mpf(0)
        return g(x,k)-poly(x,k)
    roots4=sorted(sign*mp.findroot(lambda x:fd(x,4),bracket,solver="bisect",maxsteps=400) for sign in [-1,1] for bracket in [(1,1.5),(4,4.5)])
    critical=[x for x in roots4 if a<x<b]
    # With zero f'''' roots, double endpoint zeros exhaust the Rolle bound.
    if critical:
        for k in [3,2,1,0]:
            cuts=[a]+critical+[b]; roots=[]
            for x in critical:
                if residual(x,k)==0: roots.append(x)
            for left,right in zip(cuts,cuts[1:]):
                fl,fr=residual(left,k),residual(right,k)
                if fl*fr<0:
                    l,r=left,right
                    for _ in range(190):
                        mid=(l+r)/2; fm=residual(mid,k)
                        if fm == 0: l=r=mid;break
                        if mp.sign(fm)==mp.sign(fl): l=mid
                        else:r=mid
                    roots.append((l+r)/2)
            critical=sorted(roots)
    def primitive_g(x):
        z=sign*x
        return sign*(z*mp.log1p(mp.exp(z))+mp.polylog(2,-mp.exp(z)))
    def primitive_residual(x):
        t=(x-a)/h
        return primitive_g(x)-h*mp.fsum(c[n]*t**(n+1)/(n+1) for n in range(4))
    return residual,primitive_residual,critical


def evaluate(a,h,dps):
    with mp.workdps(dps):
        a,h=mp.mpf(a),mp.mpf(h);b=a+h
        residual,primitive,roots=cell(a,h)
        cuts=[a]+roots+[b]
        # Sum signed areas as positive pieces; no cusps remain in quadrature.
        analytic=mp.fsum(abs(primitive(r)-primitive(l)) for l,r in zip(cuts,cuts[1:]))/h
        numeric=mp.fsum(abs(mp.quad(lambda x:residual(x),[l,(l+r)/2,r],method='gauss-legendre',maxdegree=8))
                       for l,r in zip(cuts,cuts[1:]))/h
        relative=abs(numeric-analytic)/analytic
        assert analytic>0 and relative<mp.mpf('1e-35'),(a,h,dps,relative)
        return dict(mae=mp.nstr(analytic,70), quadrature_mae=mp.nstr(numeric,70),
                    relative_analytic_quadrature=mp.nstr(relative,20),
                    residual_roots=[mp.nstr(x,60) for x in roots])


def task(h,a):
    start=time.monotonic(); low=evaluate(a,h,60); high=evaluate(a,h,90)
    with mp.workdps(100):
        change=abs(mp.mpf(low['mae'])-mp.mpf(high['mae']))/mp.mpf(high['mae'])
        assert change<mp.mpf('1e-35'),(a,h,change)
    return dict(h=h,left=a,right=a+h,uniform_interval_mae=high['mae'],
                checks=dict(all_passed=True, decimal_precisions=[60,90],
                            relative_60_90=mp.nstr(change,20),low=low,high=high),
                seconds=time.monotonic()-start)


def main():
    global HERE
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path,required=True);args=parser.parse_args()
    HERE=args.output.resolve();HERE.mkdir(parents=True,exist_ok=True)
    assert not (HERE/'uniform_interval_stats.csv').exists(), 'Use a fresh output directory'
    jobs=[(h,-8+j*h) for h in WIDTHS for j in range(int(16/h))]
    rows=[];start=time.monotonic()
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(task,h,a):(h,a) for h,a in jobs}
        for future in as_completed(futures):
            row=future.result();rows.append(row)
            # Separate checkpoint files allow auditing partial progress.
            checkpoint=HERE/'integration_checkpoints';checkpoint.mkdir(exist_ok=True)
            save(checkpoint/f"h{row['h']:g}_a{row['left']:g}.json",row)
            if len(rows)%16==0 or len(rows)==len(jobs):
                print(f'intervals {len(rows)}/{len(jobs)}; {time.monotonic()-start:.1f}s',flush=True)
    rows.sort(key=lambda r:(-r['h'],r['left']))
    with mp.workdps(100):
        mirror_errors=[]
        for row in rows:
            mirror=next(r for r in rows if r['h']==row['h'] and r['left']==-row['right'])
            v,w=mp.mpf(row['uniform_interval_mae']),mp.mpf(mirror['uniform_interval_mae'])
            error=abs(v-w)/v;assert error<mp.mpf('1e-35');mirror_errors.append(error)
    with (HERE/'uniform_interval_stats.csv').open('w') as fstream:
        writer=csv.DictWriter(fstream,fieldnames=['h','left','right','uniform_interval_mae'])
        writer.writeheader();writer.writerows({k:r[k] for k in writer.fieldnames} for r in rows)
    save(HERE/'integration_validation.json',dict(
        all_passed=True,fresh_integration=True,historical_data_reused=False,
        widths=WIDTHS,plot_range=[-8,8],cells=len(rows),
        definition='U = integral_a^b abs(SiLU(x) - unquantized_endpoint_Hermite(x)) dx / h',
        independent_of_model_input_distribution=True,
        methods=['closed-form primitive split at all interior residual roots',
                 'independent Gauss-Legendre quadrature of residual on split half-intervals'],
        root_isolation='exact f fourth derivative roots; recursive monotone derivative intervals for orders 3,2,1,0; double endpoint zeros excluded',
        decimal_precisions=[60,90],relative_tolerance='1e-35',
        maximum_mirror_relative_difference=mp.nstr(max(mirror_errors),20),
        intervals=rows,seconds=time.monotonic()-start))
    print('INTERVALS COMPLETE',flush=True)


if __name__=='__main__':main()
