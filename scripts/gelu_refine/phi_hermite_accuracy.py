"""Direct cubic GELU-Hermite versus cubic Phi-Hermite multiplied by x.

Exact rational uniform grids and normalized t=M*(x-left), 0<=t<=6.
No proofs. Final Phi*x is quartic, so error-root isolation starts at fifth derivative.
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

S,C=core.S,core.C

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def phi_coefficients(n,j):
    a=mp.mpf(-4)+mp.mpf(6)*j/n;b=mp.mpf(-4)+mp.mpf(6)*(j+1)/n;h=b-a
    f0,f1=core.phi(a),core.phi(b);d0,d1=core.density(a),core.density(b)
    co=[f0,d0/n,(3*(f1-f0)/h**2-(2*d0+d1)/h)/n**2,
        (2*(f0-f1)/h**3+(d0+d1)/h**2)/n**3]
    return a,b,co

def analyze_phi(n,quantized):
    areas=[];max_abs=mp.mpf(0);max_at=None;root_count=0;coef_rows=[]
    fifth_roots=[mp.mpf(-3),-mp.sqrt(2),mp.mpf(0),mp.sqrt(2),mp.mpf(3)]
    for j in range(n):
        a,b,co=phi_coefficients(n,j);ints=[int(mp.nint(C*q)) for q in co];coef_rows.append(ints)
        if quantized:co=[mp.mpf(q)/C for q in ints]
        # Convert x*Phi_Hermite into a quartic in u=x-left; root method sees true degree4.
        pc=[mp.mpf(0)]*5
        for k,v in enumerate(co):pc[k]+=a*v*n**k;pc[k+1]+=v*n**k
        def error_d(x,d):
            u=x-a
            return core.derivative(x,d)-mp.fsum(pc[k]*mp.factorial(k)/mp.factorial(k-d)*u**(k-d) for k in range(d,len(pc)))
        critical=[x for x in fifth_roots if a<x<b];all_roots={}
        for d in [4,3,2,1,0]:
            critical=core.roots_monotonic(lambda x:error_d(x,d),[a]+[x for x in critical if a<x<b]+[b]);all_roots[d]=critical
        error=lambda x:core.gelu(x)-mp.fsum(v*(x-a)**k for k,v in enumerate(pc))
        primitive_error=lambda x:core.primitive(x)-mp.fsum(v*(x-a)**(k+1)/(k+1) for k,v in enumerate(pc))
        nodes=sorted(set([a,b]+[x for x in all_roots[0] if a<x<b]));root_count+=len(nodes)-2
        areas.append(mp.fsum(abs(primitive_error(r)-primitive_error(l)) for l,r in zip(nodes[:-1],nodes[1:])))
        for x in [a,b]+all_roots[1]:
            val=abs(error(x))
            if val>max_abs:max_abs=val;max_at=x
    return dict(cells=n,interval=mp.nstr(mp.mpf(6)/n,35),mean_abs=mp.nstr(mp.fsum(areas)/6,65),
        max_abs=mp.nstr(max_abs,65),max_at=mp.nstr(max_at,35),coefficient_rounding=quantized,interior_error_zeroes=root_count,
        coefficient_perturbation_uniform_bound=mp.nstr(mp.mpf(4*259)/(2*C),35),
        coefficients_sha256=hashlib.sha256(json.dumps(coef_rows,separators=(',',':')).encode()).hexdigest())

def independent(n,factored):
    mp.mp.dps=100;co=[]
    for j in range(n):
        a=mp.mpf(-4)+mp.mpf(6)*j/n;b=mp.mpf(-4)+mp.mpf(6)*(j+1)/n;h=b-a
        if factored:p,q,v,z=core.phi(a),core.phi(b),h*core.density(a),h*core.density(b)
        else:p,q,v,z=core.gelu(a),core.gelu(b),h*core.derivative(a,1),h*core.derivative(b,1)
        cs=[p,v/6,(-3*p+3*q-2*v-z)/36,(2*p-2*q+v+z)/216]
        co.append([int(mp.nint(C*t)) for t in cs])
    g,w=np.polynomial.legendre.leggauss(512);u=(g+1)/2
    ns=np.linspace(-4,2,n+1);a=ns[:-1,None];b=ns[1:,None];h=b-a;x=a+h*u
    if factored:p,q=ndtr(a),ndtr(b);v,z=h*np.exp(-a*a/2)/np.sqrt(2*np.pi),h*np.exp(-b*b/2)/np.sqrt(2*np.pi)
    else:
        p,q=a*ndtr(a),b*ndtr(b)
        v=h*(ndtr(a)+a*np.exp(-a*a/2)/np.sqrt(2*np.pi));z=h*(ndtr(b)+b*np.exp(-b*b/2)/np.sqrt(2*np.pi))
    ideal=(2*u**3-3*u**2+1)*p+(u**3-2*u**2+u)*v+(-2*u**3+3*u**2)*q+(u**3-u**2)*z
    cc=np.array(co,dtype=np.float64)/C;fixed=sum(cc[:,k,None]*(6*u)**k for k in range(4))
    if factored:ideal=x*ideal;fixed=x*fixed
    truth=x*ndtr(x)
    return dict(coefficient_digits=100,coefficients_sha256=hashlib.sha256(json.dumps(co,separators=(',',':')).encode()).hexdigest(),
        quadrature_points_per_cell=512,independent_ideal_mean=float(np.sum(abs(truth-ideal)*w*h/2)/6),
        independent_fixed_mean=float(np.sum(abs(truth-fixed)*w*h/2)/6)),co

def main(out):
    assert not out.exists(),f'Refuse overwrite: {out}'
    out.parent.mkdir(parents=True,exist_ok=True);snapshot=out.parent/'accuracy_source';snapshot.mkdir(exist_ok=True)
    mp.mp.dps=80
    result=dict(scope=[-4,2],comparison='Direct cubic GELU-Hermite12 versus cubic Phi-Hermite10 multiplied by x. Same MAE ceiling, not equal errors.',
        mean_definition='integral(abs(exact_GELU(x)-approximation(x)),x=-4..2)/6',precision_digits=80,input_scale=S,coefficient_output_scale=C,
        coordinate='t=M*(x-left), 0<=t<=6; left=-4+6*j/M exactly rational',
        method='80-digit analytic signed antiderivative integration split at error zeroes. Direct cubic starts at GELU fourth derivative roots; quartic Phi-times-x starts at GELU fifth derivative roots 0,+/-sqrt(2),+/-3.',
        max_method='Derivative root isolation plus endpoints for both polynomial forms',final_floor_absolute_bound=str(mp.mpf(1)/C),
        limitations=['Numerical verification, not interval arithmetic certification','Uniform curve MAE is not activation-distribution error or PPL','Fixed-coefficient curves omit final floor and discrete input rounding; floor changes pointwise value by less than1/C','PH10 is cubic interpolation of Phi, then multiplied by x; this differs from the previous linear-Phi design'],
        helper_source=str(Path(core.__file__)),helper_source_sha256=sha(core.__file__),cases={},independent_checks={})
    for name,n,factored in [('H05',12,False),('PH10',10,True)]:
        mp.mp.dps=80
        ideal=analyze_phi(n,False) if factored else core.analyze(n,False,False)
        fixed=analyze_phi(n,True) if factored else core.analyze(n,False,True)
        check,co=independent(n,factored)
        assert ideal['coefficients_sha256']==fixed['coefficients_sha256']==check['coefficients_sha256']
        for k,ref in [('independent_ideal_mean',ideal),('independent_fixed_mean',fixed)]:
            # GL512 is an independent absolute-value quadrature; isolated root integration is primary.
            assert abs(check[k]-float(ref['mean_abs'])) < 2e-15+1e-7*float(ref['mean_abs']),(name,k,check[k],ref['mean_abs'])
        assert abs(mp.mpf(ideal['mean_abs'])-mp.mpf(fixed['mean_abs']))<=mp.mpf(fixed['coefficient_perturbation_uniform_bound'])
        case=out.parent/f'{name}.json'
        if case.exists():a=json.loads(case.read_text());assert a['coefficients']==co and a['cells']==n;check['prepared_case_matches']=True
        else:check['prepared_case_matches']=None
        check['passed']=True;result['independent_checks'][name]=check
        result['cases'][name]=dict(method='phi_hermite3_times_x' if factored else 'hermite3',ideal=ideal,fixed_coefficients=fixed)
        print(name,'MAE',ideal['mean_abs'],'max',ideal['max_abs'],flush=True)
    h=result['cases']['H05'];p=result['cases']['PH10'];eps=mp.mpf(1)/C
    hi,pi=mp.mpf(h['ideal']['mean_abs']),mp.mpf(p['ideal']['mean_abs'])
    hf,pf=mp.mpf(h['fixed_coefficients']['mean_abs']),mp.mpf(p['fixed_coefficients']['mean_abs'])
    assert pi<=hi and pf+eps<hf-eps
    result['pairs']=[dict(hermite='H05',phi='PH10',ideal_phi_vs_hermite_percent=mp.nstr((pi/hi-1)*100,35),
        fixed_phi_vs_hermite_percent=mp.nstr((pf/hf-1)*100,35),phi_no_worse_even_after_floor_bound=True,
        matches_same_error_ceiling=True,literally_equal_errors=False)]
    result['passed']=True;result['script_sha256']=sha(__file__)
    out.write_text(json.dumps(result,indent=2)+'\n')
    for p in [Path(__file__),Path(core.__file__)]:
        assert not (snapshot/p.name).exists();shutil.copy2(p,snapshot/p.name)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);main(p.parse_args().output)
