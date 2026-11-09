"""Uniform same-node Hermite versus linear Phi*x curve accuracy, no proofs.

Uses the already reviewed exact-rational-grid accuracy helper without modifying it.
Adds independent endpoint-basis coefficients and Gauss-Legendre quadrature checks.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import mpmath as mp
import numpy as np
from scipy.special import ndtr
import equal_mae_accuracy as core

SETTINGS=[('H05',12,False),('PL12',12,True),('H025',24,False),('PL24',24,True),('H0125',48,False),('PL48',48,True)]
PAIRS=[('H05','PL12'),('H025','PL24'),('H0125','PL48')]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def independent(n,factored):
    mp.mp.dps=100;co=[]
    for j in range(n):
        a=mp.mpf(-4)+mp.mpf(6)*j/n;b=mp.mpf(-4)+mp.mpf(6)*(j+1)/n;h=b-a
        if factored:c=[core.phi(a),(core.phi(b)-core.phi(a))/6]
        else:
            p,q=core.gelu(a),core.gelu(b);v,z=h*core.derivative(a,1),h*core.derivative(b,1)
            c=[p,v/6,(-3*p+3*q-2*v-z)/36,(2*p-2*q+v+z)/216]
        co.append([int(mp.nint(core.C*t)) for t in c])
    g,w=np.polynomial.legendre.leggauss(512);u=(g+1)/2
    nodes=np.linspace(-4,2,n+1);a=nodes[:-1,None];b=nodes[1:,None];h=b-a;x=a+h*u
    if factored:pred=x*((1-u)*ndtr(a)+u*ndtr(b))
    else:
        p,q=a*ndtr(a),b*ndtr(b)
        v=h*(ndtr(a)+a*np.exp(-a*a/2)/np.sqrt(2*np.pi));z=h*(ndtr(b)+b*np.exp(-b*b/2)/np.sqrt(2*np.pi))
        pred=(2*u**3-3*u**2+1)*p+(u**3-2*u**2+u)*v+(-2*u**3+3*u**2)*q+(u**3-u**2)*z
    cc=np.array(co,dtype=np.float64)/core.C
    fixed=sum(cc[:,i,None]*(6*u)**i for i in range(cc.shape[1]))
    if factored:fixed=x*fixed
    truth=x*ndtr(x)
    return dict(coefficients_sha256=hashlib.sha256(json.dumps(co,separators=(',',':')).encode()).hexdigest(),
        coefficient_digits=100,quadrature_points_per_cell=512,
        independent_ideal_mean=float(np.sum(abs(truth-pred)*w*h/2)/6),
        independent_fixed_mean=float(np.sum(abs(truth-fixed)*w*h/2)/6)),co

def main(out):
    assert not out.exists(),f'Refuse overwrite: {out}'
    mp.mp.dps=80
    out.parent.mkdir(parents=True,exist_ok=True)
    old=Path(core.__file__)
    snapshot=out.parent/'accuracy_source';snapshot.mkdir(exist_ok=True)
    assert not (snapshot/old.name).exists()
    shutil.copy2(old,snapshot/old.name)
    result=dict(scope=[-4,2],comparison='Uniform Hermite and endpoint-linear Phi times x share exactly the same nodes per pair; not equal-error matching.',
        mean_definition='integral(abs(exact_GELU(x)-approximation(x)),x=-4..2)/6',precision_digits=80,
        coordinate='t=M*(x-left), 0<=t<=6; left=-4+6*j/M exactly rational',input_scale=core.S,coefficient_output_scale=core.C,
        method='80-digit signed antiderivative integration split at isolated error roots; independent 100-digit endpoint-basis coefficients and 512-point Gauss-Legendre per-cell integration',
        max_method='Hermite derivative root isolation; Phi numerical bounded search within every cell and high-precision evaluation',
        final_floor_absolute_bound=str(mp.mpf(1)/core.C),
        limitations=['Numerical verification, not interval arithmetic certification','Uniform x-weighted curve MAE is not activation-distribution MAE or PPL','Fixed-coefficient curves omit final floor and input rounding; final floor changes pointwise output by less than 1/C','Same nodes and cell count do not imply equal curve errors or equal circuit column counts'],
        helper_source=str(old),helper_source_sha256=sha(old),cases={})
    independent_rows={}
    for name,n,factored in SETTINGS:
        mp.mp.dps=80
        ideal=core.analyze(n,factored,False);fixed=core.analyze(n,factored,True)
        independent_row,co=independent(n,factored)
        assert ideal['coefficients_sha256']==fixed['coefficients_sha256']==independent_row['coefficients_sha256']
        for key,ref in [('independent_ideal_mean',ideal),('independent_fixed_mean',fixed)]:
            assert abs(independent_row[key]-float(ref['mean_abs'])) < 2e-15+1e-8*float(ref['mean_abs'])
        assert abs(mp.mpf(ideal['mean_abs'])-mp.mpf(fixed['mean_abs']))<=mp.mpf(fixed['coefficient_perturbation_uniform_bound'])
        case=out.parent/f'{name}.json'
        if case.exists():
            actual=json.loads(case.read_text());assert actual['coefficients']==co and actual['cells']==n
            independent_row['prepared_case_matches']=True
        else:independent_row['prepared_case_matches']=None
        independent_row['passed']=True;independent_rows[name]=independent_row
        result['cases'][name]=dict(method='phi_linear_times_x' if factored else 'hermite3',ideal=ideal,fixed_coefficients=fixed)
        print(name,'mean',ideal['mean_abs'],'max',ideal['max_abs'],flush=True)
    result['pairs']=[]
    for h,p in PAIRS:
        hr,pr=result['cases'][h],result['cases'][p]
        assert hr['ideal']['cells']==pr['ideal']['cells']
        n=hr['ideal']['cells']
        ratio=mp.mpf(pr['ideal']['mean_abs'])/mp.mpf(hr['ideal']['mean_abs'])
        ratio_fixed=mp.mpf(pr['fixed_coefficients']['mean_abs'])/mp.mpf(hr['fixed_coefficients']['mean_abs'])
        result['pairs'].append(dict(hermite=h,phi=p,cells=n,same_exact_uniform_nodes=True,
            exact_nodes=[str(mp.mpf(-4)+mp.mpf(6)*j/n) for j in range(n+1)],
            phi_over_hermite_mean_abs=mp.nstr(ratio,35),fixed_phi_over_hermite_mean_abs=mp.nstr(ratio_fixed,35)))
    result['independent_checks']=independent_rows;result['passed']=True;result['script_sha256']=sha(__file__)
    out.write_text(json.dumps(result,indent=2)+'\n')
    shutil.copy2(Path(__file__),snapshot/Path(__file__).name)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path)
    main(p.parse_args().output)
