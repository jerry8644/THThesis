"""Build fixed-partition two-scenario comparisons; no PPL optimization."""
import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import subprocess

import mpmath as mp
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
from scipy.integrate import quad
from numerics import S,C,O,save,make_cell,evaluate,partition

HERE=Path(__file__).resolve().parent


def truth(kind,x):
    return np.exp(x) if kind=='exp' else x*ndtr(x)


def metrics(kind,cells,lib,domain):
    lo,hi=domain
    first,last=cells[0]['left'],cells[-1]['left']+cells[-1]['width']
    q=np.arange(first,last+1,dtype=np.int64)
    rows=np.array([[r['kind'],r['left'],r['width'],*r['coefficients'],r['left_value'],r['right_value']] for r in cells],dtype=np.int64)
    ys=np.empty(len(q),dtype=np.int64)
    assert lib.evaluate(rows.ctypes.data,len(rows),first,last,ys.ctypes.data)==0
    # Independent Python big-integer evaluation at every boundary +/- tick,
    # all near-zero values, and 2048 uniformly distributed points.
    check=set(np.linspace(first,last,2048,dtype=np.int64).tolist())
    for r in cells:
        for b in [r['left'],r['left']+r['width']]:
            check.update(x for x in [b-1,b,b+1] if first<=x<=last)
    check.update(range(max(first,-32),min(last,32)+1))
    ends=np.array([r['left'] for r in cells])
    for x in sorted(check):
        j=min(int(np.searchsorted(ends,x,side='right')-1),len(cells)-1)
        assert evaluate(cells[j],x)==int(ys[x-first]),(kind,x)
    if kind=='exp':assert (ys>=0).all()
    left=np.maximum((q-.5)/S,lo);right=np.minimum((q+.5)/S,hi)
    keep=right>left;left=left[keep];right=right[keep];v=ys[keep]/O
    # Split at GELU's only stationary point, making every bin monotone.
    if kind=='gelu':
        m=brentq(lambda x:ndtr(x)+x*np.exp(-x*x/2)/np.sqrt(2*np.pi),-1,0)
        i=np.flatnonzero((left<m)&(right>m))
        if len(i):
            j=i[0];left=np.append(left,m);right=np.append(right,right[j]);v=np.append(v,v[j]);right[j]=m
    fl=truth(kind,left)-v;fr=truth(kind,right)-v
    cross=fl*fr<0
    a,b=left[cross].copy(),right[cross].copy();vv=v[cross];fa=fl[cross].copy()
    for _ in range(40):
        mid=(a+b)/2;fm=truth(kind,mid)-vv;same=np.sign(fm)==np.sign(fa)
        a=np.where(same,mid,a);fa=np.where(same,fm,fa);b=np.where(same,b,mid)
    root=(a+b)/2
    ls=np.concatenate([left[~cross],left[cross],root]);rs=np.concatenate([right[~cross],root,right[cross]])
    vs=np.concatenate([v[~cross],vv,vv]);mid=(ls+rs)/2;half=(rs-ls)/2
    integrals=[]
    for order in [4,8]:
        nodes,weights=np.polynomial.legendre.leggauss(order)
        total=np.zeros(len(ls))
        for t,w in zip(nodes,weights):total+=w*np.abs(truth(kind,mid+half*t)-vs)
        integrals.append(float(np.sum(half*total,dtype=np.longdouble)/(hi-lo)))
    assert abs(integrals[0]-integrals[1])<1e-12,(kind,integrals)
    maximum=float(max(np.max(abs(fl)),np.max(abs(fr))))
    ideal_area=0.
    for r in cells:
        a=r['left']/S;b=(r['left']+r['width'])/S;w=b-a
        cs=np.array([float(c) for c in r['fit']['coefficients']])
        # Segmented quadrature prevents wide-tail lobes from being missed.
        cuts=np.linspace(a,b,max(17,int(math.ceil(w*8))+1))
        for l,u in zip(cuts,cuts[1:]):
            ideal_area+=quad(lambda x:abs(float(truth(kind,x))-np.polynomial.polynomial.polyval((x-a)/w,cs)),l,u,epsabs=1e-13,epsrel=1e-8,limit=100)[0]
    return dict(table_rows=len(cells),mean_absolute_error=integrals[1],maximum_absolute_error=maximum,
                ideal_before_quantization_mae=ideal_area/(hi-lo),
                continuous_domain=[lo,hi],integer_inputs_enumerated=len(q),
                independent_integer_checks=len(check),quadrature_order4=integrals[0],quadrature_order8=integrals[1],
                quadrature_absolute_difference=abs(integrals[0]-integrals[1]),
                includes_input_rounding=True,includes_endpoint_branch=True,includes_output_floor=True,
                exp_constant_adjustments=sum(r['exp_constant_adjustment_units']>0 for r in cells),
                exp_nonnegative_on_all_integer_inputs=bool((ys>=0).all()) if kind=='exp' else None),ys


def main(out,kind,exp_central):
    out.mkdir(parents=True,exist_ok=True)
    libpath=out/'integer_eval.dylib'
    subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(HERE/'integer_eval.cpp'),'-o',str(libpath)],check=True)
    lib=ctypes.CDLL(str(libpath));lib.evaluate.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int64,ctypes.c_int64,ctypes.c_void_p];lib.evaluate.restype=ctypes.c_int
    if kind=='gelu':
        lo,hi=-64.,64.;a,b=-64*S,64*S;central=(-4*S,4*S)
    else:
        ranges=json.loads((out/'ranges/ranges.json').read_text())['global_ranges']['exp']
        lo,hi=ranges['min'],ranges['max'];a,b=math.floor(lo*S),math.ceil(hi*S)
        assert exp_central is not None and lo<exp_central<hi
        central=(int(exp_central*S),b)
    settings=dict(kind=kind,input_scale=S,coefficient_scale=C,output_scale=O,
        scale_source='YC canonical hermite_erf_budget512_full_layer/config.windows.json',
        encoding='shared normalized cubic powers; YC-style control, not original endpoint/slope encoding',
        input_rounding='nearest, ties to even',coefficient_rounding='nearest, ties to even',output_rounding='floor once',
        domain=[lo,hi],table_domain=[a/S,b/S],central=[v/S for v in central],intervals=[1,.5,.25],
        mae='uniform continuous integral of abs(integer_output(round(S*x))/O - exact_function(x)); divided by domain length',
        range_check='width-dependent integer bounds; shared byte membership table, independent from coefficient table rows',
        exp_nonnegative='after coefficient quantization, raise c0 by ceil(-minimum) coefficient ticks if needed',
        output='function approximation comparison; no PPL claims',
        sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*') if p.is_file()})
    plan=out/f'{kind}_plan.json'
    if plan.exists():assert json.loads(plan.read_text())==settings,'Existing plan differs'
    else:save(plan,settings)
    results=[]
    for h in [1.,.5,.25]:
        for method in ['H_uniform','HR_uniform','HR_tails']:
            caseid=f'{kind}_{method}_h{h:g}';casepath=out/(caseid+'.json')
            if casepath.exists():
                row=json.loads(casepath.read_text());results.append(row['metrics']);continue
            width=int(h*S)
            nodes=partition(a,b,width) if method!='HR_tails' else sorted({a,b,*partition(*central,width)})
            cells=[]
            for left,right in zip(nodes,nodes[1:]):
                cells.append(make_cell(kind,left,right,method!='H_uniform'))
            report,ys=metrics(kind,cells,lib,(lo,hi));report.update(id=caseid,kind=kind,method=method,interval=h)
            save(casepath,dict(id=caseid,settings=settings,cells=cells,metrics=report))
            np.save(out/(caseid+'_outputs.npy'),ys)
            results.append(report)
            print(json.dumps(report),flush=True)
    save(out/f'{kind}_metrics.json',results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--kind',choices=['gelu','exp'],required=True);p.add_argument('--exp-central',type=float)
    args=p.parse_args();main(args.output,args.kind,args.exp_central)
