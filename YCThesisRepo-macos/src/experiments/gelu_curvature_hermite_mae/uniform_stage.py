"""Input-independent, scaled adaptive integration of absolute Hermite error.

No model/data imports. The residual has double endpoint zeros. Rolle's theorem
(counting multiplicity) bounds its interior zeros by the number of f'''' zeros.
Each grid cell contains at most one of the four simple f'''' zeros. Endpoint
quotient signs therefore decide whether there is exactly one interior crossing.
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import mpmath as mp
from numerics import H, curvature, decimal, f, fp

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / 'docs/research/2026-09-09-gelu-curvature-hermite-mae-spec.md'
OUT = ROOT / 'results/gelu_uniform_hermite_mae/2026-09-09-v2'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    tmp.replace(path)


def write_csv(path, rows):
    with open(path, 'w') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [mp.mpf(0)]*len(values)
    i = 0
    while i < len(order):
        k = i+1
        while k < len(order) and values[order[k]] == values[order[i]]:
            k += 1
        for q in order[i:k]:
            result[q] = mp.mpf(i+1+k)/2
        i = k
    return result


def relative(a, b):
    return abs(a-b)/abs(b) if b else abs(a)


def cell(j):
    a = -64+j*H; b = a+H
    # Independently evaluate each orientation. On the positive side remove x
    # analytically, interpolating g(x)=f(-x), g'(x)=-f'(-x).
    g = (lambda x: f(x)) if b <= 0 else (lambda x: f(-x))
    gp = (lambda x: fp(x)) if b <= 0 else (lambda x: -fp(-x))
    ya, yb, ma, mb = g(a), g(b), gp(a), gp(b)
    def hermite(t):
        return (2*t**3-3*t*t+1)*ya+(t**3-2*t*t+t)*H*ma+(-2*t**3+3*t*t)*yb+(t**3-t*t)*H*mb
    def residual(t):
        if t == 0 or t == 1:
            return mp.mpf(0)
        return g(a+H*t)-hermite(t)
    def fpp(x):
        return (2-x*x)*mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
    rpp0 = H*H*fpp(a)-(-6*ya-4*H*ma+6*yb-2*H*mb)
    rpp1 = H*H*fpp(b)-(6*ya+2*H*ma-6*yb+4*H*mb)
    return a, b, g, gp, hermite, residual, rpp0, rpp1


def evaluate(j, dps, subdivide=False):
    with mp.workdps(dps):
        a,b,g,gp,hermite,residual,r0,r1 = cell(j)
        density = mp.exp(-((a+b)/2)**2/2)/mp.sqrt(2*mp.pi)
        roots4 = sorted(s*mp.sqrt((7+t*mp.sqrt(33))/2) for s in [-1,1] for t in [-1,1])
        internal4 = [x for x in roots4 if a < x < b]
        assert len(internal4) <= 1 and r0 != 0 and r1 != 0
        cuts = [mp.mpf(0), mp.mpf(1)]; brackets=[]
        if r0*r1 < 0:
            assert len(internal4) == 1
            left,right=mp.mpf(0),mp.mpf(1); sign=mp.sign(r0)
            # 210 bisections locate the only possible crossing to < 1e-63
            # in t; the remaining tiny cusp area is quadratic in this width.
            for _ in range(210):
                mid=(left+right)/2
                if mp.sign(residual(mid)) == sign: left=mid
                else: right=mid
            cuts.insert(1,(left+right)/2)
            brackets.append([decimal(left,75),decimal(right,75)])
        elif not internal4:
            assert mp.sign(r0) == mp.sign(r1)
        original_cuts = list(cuts)
        if subdivide:
            cuts = sorted(set(cuts+[(l+r)/2 for l,r in zip(cuts,cuts[1:])]))
        # The refined 160-digit pass integrates in x rather than t, testing
        # both coordinate normalization and additional subinterval splitting.
        if subdivide:
            ucuts = [a+H*t for t in cuts]
            uv,ue=mp.quad(lambda x: abs(residual((x-a)/H))/density,ucuts,
                          method='gauss-legendre',error=True,maxdegree=9)
            uv/=H;ue/=H
        else:
            uv,ue=mp.quad(lambda t: abs(residual(t))/density,cuts,
                          method='gauss-legendre',error=True,maxdegree=9)
        kcuts=[a]+[x for x in [-mp.sqrt(2),mp.sqrt(2)] if a<x<b]+[b]
        if subdivide:
            kcuts=sorted(set(kcuts+[(l+r)/2 for l,r in zip(kcuts,kcuts[1:])]))
        kv,ke=mp.quad(lambda x: curvature(x)/density,kcuts,
                      method='gauss-legendre',error=True,maxdegree=9)
        kv/=H;ke/=H
        assert uv>0 and kv>0
        assert ue/uv < mp.mpf('1e-50') and ke/kv < mp.mpf('1e-50'), (j,dps,ue/uv,ke/kv)
        endpoint_residuals=[hermite(mp.mpf(0))-g(a),hermite(mp.mpf(1))-g(b),
                            mp.diff(hermite,mp.mpf(0))/H-gp(a),mp.diff(hermite,mp.mpf(1))/H-gp(b)]
        scales=[abs(g(a)),abs(g(b)),abs(gp(a)),abs(gp(b))]
        normalized=[abs(e)/max(s,mp.mpf('1e-1000')) for e,s in zip(endpoint_residuals,scales)]
        assert max(normalized)<mp.mpf('1e-60')
        return {'interval':j,'dps':dps,'subdivided':subdivide,
                'uniform_interval_mae':decimal(uv*density,dps+5),
                'interval_mean_curvature':decimal(kv*density,dps+5),
                'midpoint_curvature':decimal(curvature((a+b)/2),dps+5),
                'midpoint_error':decimal(abs(residual(mp.mpf('.5'))),dps+5),
                'endpoint_errors':['0','0'],
                'endpoint_condition_relative_residuals':[decimal(v) for v in normalized],
                'fourth_derivative_roots':[decimal(x,dps) for x in internal4],
                'residual_root_brackets_t':brackets,
                'endpoint_quotient_signs':[int(mp.sign(r0)),int(mp.sign(r1))],
                'residual_cuts_t':[decimal(t,75) for t in original_cuts],
                'actual_integral_cuts':[decimal(t,dps) for t in (ucuts if subdivide else cuts)],
                'curvature_cuts_x':[decimal(t,dps) for t in kcuts],
                'density_scale':decimal(density,dps+5),
                'quadrature_relative_estimates':{'U':decimal(ue/uv),'K':decimal(ke/kv)}}


def compute_interval(j):
    started=time.monotonic()
    values=[evaluate(j,80),evaluate(j,160),evaluate(j,160,True)]
    with mp.workdps(170):
        checks={}
        for field in ['uniform_interval_mae','interval_mean_curvature','midpoint_error']:
            low,high,refined=[mp.mpf(r[field]) for r in values]
            delta=relative(low,high); refinement=relative(high,refined)
            assert max(delta,refinement)<=mp.mpf('1e-20'),(j,field,delta,refinement)
            checks[field]={'relative_80_160':decimal(delta),'relative_160_refined':decimal(refinement),'passed':True}
        return {'interval':j,'evaluations':values,'checks':checks,'seconds':time.monotonic()-started,'passed':True}


def configure_width(h):
    """Set each worker's grid explicitly (macOS uses fresh spawned processes)."""
    global H
    H = mp.mpf(h)


def main():
    global OUT, SPEC
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--h', choices=['0.125','0.25','0.5','1'], default='0.25')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--spec', type=Path)
    args=parser.parse_args()
    if args.h != '0.25' and args.out is None:
        parser.error('A separate --out directory is required when changing h')
    configure_width(args.h)
    n = int(128/H)
    if args.out is not None: OUT=args.out.resolve()
    if args.spec is not None: SPEC=args.spec.resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    checkpoint=OUT/'uniform_checkpoints';checkpoint.mkdir(exist_ok=True)
    identity={'spec_sha256':sha(SPEC),'program_sha256':sha(Path(__file__)),
              'numerics_sha256':sha(Path(__file__).with_name('numerics.py')),
              'summary_sha256':sha(Path(__file__).with_name('uniform_summary.py')),
              'h':args.h}
    manifest_path=OUT/'manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text());assert manifest['identity']==identity,'Changed program/spec: use a fresh output directory'
    else:
        manifest={'identity':identity,'spec':str(SPEC),'status':'running','stage1':'running','stage2':'not_run',
                  'model_or_input_loaded_for_stage1':False,'function':'erf GELU','approximation':'unquantized cubic endpoint Hermite',
                  'settings':{'h':args.h,'range':['-64','64'],'intervals':n,'dps':80,'check_dps':160,'tolerance':'1e-20'},
                  'environment':{'python':sys.version,'platform':platform.platform(),'mpmath':mp.__version__},
                  'integration':{'method':'adaptive Gauss-Legendre','scale':'midpoint normal density',
                   'relative_estimate_required':'1e-50','cross_precision_required':'1e-20',
                   'refinement':'160 digits; bisect every subinterval; independently integrate in x and divide by h',
                   'root_isolation':'Rolle multiplicity bound: residual interior zeros <= number of f fourth derivative zeros; <=1 in every cell. Endpoint quotient signs certify absence or one crossing, then 210 bisections.',
                   'linear_cancellation':'positive-side g(x)=f(-x), with its own endpoints and orientation; no reflected U values reused during integration'}}
        save(manifest_path,manifest)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    missing=[j for j in range(n) if not (checkpoint/f'{j:03d}.json').exists()]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=configure_width, initargs=(args.h,)) as pool:
        futures={pool.submit(compute_interval,j):j for j in missing}
        completed=n-len(missing)
        for future in as_completed(futures):
            result=future.result();save(checkpoint/f"{result['interval']:03d}.json",result)
            completed+=1
            print(f"uniform {completed}/{n} | interval {result['interval']} | {result['seconds']:.1f}s",flush=True)
    mp.mp.dps=170
    checks=[json.loads((checkpoint/f'{j:03d}.json').read_text()) for j in range(n)]
    raw=[mp.mpf(r['evaluations'][1]['uniform_interval_mae']) for r in checks]
    shared=list(raw);mirrors=[]
    for j in range(n//2):
        k=n-1-j;delta=relative(raw[j],raw[k]);assert delta<=mp.mpf('1e-20')
        shared[j]=shared[k]=(raw[j]+raw[k])/2
        mirrors.append({'interval':j,'mirror_interval':k,'independent_left':decimal(raw[j],165),
                        'independent_right':decimal(raw[k],165),'relative_difference':decimal(delta),
                        'shared_representative':decimal(shared[j],100),'passed':True})
    ranking=ranks([-x for x in shared]);rows=[]
    ordered=sorted(set(shared))
    # Do not assign ranks when distinct values are within the conservative
    # requested precision tolerance. Mirror pairs were explicitly canonicalized.
    assert all((b-a)/b>mp.mpf('1e-20') for a,b in zip(ordered,ordered[1:]))
    for j,c in enumerate(checks):
        high=c['evaluations'][1]
        rows.append({'interval':j,'left':str(-64+j*H),'right':str(-64+(j+1)*H),
                     'uniform_interval_mae':decimal(shared[j],100),'uniform_mae_rank':str(ranking[j]),
                     'interval_mean_curvature':high['interval_mean_curvature'],
                     'midpoint_curvature':high['midpoint_curvature']})
    write_csv(OUT/'uniform_interval_stats.csv',rows)
    write_csv(OUT/'uniform_interval_ranking.csv',sorted(rows,key=lambda r:mp.mpf(r['uniform_mae_rank'])))
    save(OUT/'precision_checks.json',{'stage1':{'intervals':checks,'mirror_checks':mirrors,
         'all_positive':True,'all_passed':True,'rank_groups':len(set(shared)),
         'point_checks':f'all {n+1} endpoints and {n} midpoints; all four endpoint interpolation constraints'},'stage2':{'status':'not_run'}})
    manifest['stage1']='complete';manifest['status']='stage1_complete';save(manifest_path,manifest)
    # Produce stage-one artifacts without importing any model or data module.
    from uniform_summary import stage1_artifacts
    stage1_artifacts(OUT)
    print('Stage 1 complete',flush=True)


if __name__=='__main__':main()
