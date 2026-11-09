"""Near-equal curve MAE for exact rational uniform Hermite / Phi grids.

No proofs or model inference. 80-digit analytic antiderivatives integrate signed
error between isolated zeroes. This is numerical verification, not interval arithmetic.
"""
import argparse
import hashlib
import json
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

S, C = 1 << 24, 1 << 40
SETTINGS = [("H05", 12, False), ("H025", 24, False), ("H0125", 48, False),
            ("PL98", 98, True), ("PL381", 381, True), ("PL1526", 1526, True),
            ("PL97", 97, True), ("PL380", 380, True), ("PL1525", 1525, True)]
PAIRS = [("H05", "PL98", "PL97"), ("H025", "PL381", "PL380"),
         ("H0125", "PL1526", "PL1525")]

def phi(x): return mp.erfc(-x / mp.sqrt(2)) / 2

def density(x): return mp.exp(-x*x/2) / mp.sqrt(2*mp.pi)

def gelu(x): return x*phi(x)

def derivative(x, order):
    if order == 0: return gelu(x)
    if order == 1: return phi(x) + x*density(x)
    if order == 2: return (2-x*x)*density(x)
    if order == 3: return (x**3-4*x)*density(x)
    return (-x**4+7*x*x-4)*density(x)

def primitive(x): return ((x*x-1)*phi(x)+x*density(x))/2

def sign(x): return 0 if abs(x) < mp.mpf("1e-65") else mp.sign(x)

def bisect(fn, a, b):
    fa = fn(a)
    assert sign(fa)*sign(fn(b)) < 0
    for _ in range(175):
        m=(a+b)/2; fm=fn(m)
        if fm == 0: return m
        if fa*fm < 0: b=m
        else: a=m; fa=fm
    return (a+b)/2

def roots_monotonic(fn, points):
    roots=[]
    for a,b in zip(points[:-1],points[1:]):
        fa,fb=fn(a),fn(b)
        if sign(fa)==0: roots.append(a)
        if sign(fa)*sign(fb)<0: roots.append(bisect(fn,a,b))
        if sign(fb)==0: roots.append(b)
    return sorted(set(roots))

def coeffs(n,j,factored):
    a=mp.mpf(-4)+mp.mpf(6)*j/n; b=mp.mpf(-4)+mp.mpf(6)*(j+1)/n
    if factored: co=[phi(a),(phi(b)-phi(a))/6]
    else:
        h=b-a; f0,f1=gelu(a),gelu(b); d0,d1=derivative(a,1),derivative(b,1)
        co=[f0,d0/n,(3*(f1-f0)/h**2-(2*d0+d1)/h)/n**2,
            (2*(f0-f1)/h**3+(d0+d1)/h**2)/n**3]
    return a,b,co

def analyze(n,factored,quantized):
    areas=[]; max_abs=mp.mpf(0); max_at=None; root_count=0
    coef_rows=[]
    fourth_roots=sorted([s*mp.sqrt((7+t*mp.sqrt(33))/2) for s in [-1,1] for t in [-1,1]])
    for j in range(n):
        a,b,co=coeffs(n,j,factored)
        ints=[int(mp.nint(C*q)) for q in co]
        coef_rows.append(ints)
        if quantized:co=[mp.mpf(q)/C for q in ints]
        if factored:
            # Polynomial in u=x-a, after multiplication by x.
            pc=[a*co[0],co[0]+a*n*co[1],n*co[1]]
            line=lambda x: phi(x)-co[0]-co[1]*n*(x-a)
            slope=n*co[1]
            critical=[]
            if 0<slope<1/mp.sqrt(2*mp.pi):
                r=mp.sqrt(-2*mp.log(slope*mp.sqrt(2*mp.pi)))
                critical=[x for x in [-r,r] if a<x<b]
            roots=roots_monotonic(line,[a]+critical+[b])
            if a<0<b:roots.append(mp.mpf(0))
            # Independent double-precision bounded search, then 80-digit evaluation.
            af,bf=float(a),float(b); cf=[float(q) for q in co]
            err_float=lambda x:x*(ndtr(x)-cf[0]-cf[1]*n*(x-af))
            opt=minimize_scalar(lambda x:-abs(err_float(x)),bounds=(af,bf),method="bounded",options={"xatol":1e-14})
            extremal=[a,b,mp.mpf(float(opt.x))]
        else:
            pc=[q*n**k for k,q in enumerate(co)]
            def error_d(x,d):
                u=x-a
                return derivative(x,d)-mp.fsum(pc[k]*mp.factorial(k)/mp.factorial(k-d)*u**(k-d) for k in range(d,len(pc)))
            critical=[x for x in fourth_roots if a<x<b]
            all_roots={}
            for d in [3,2,1,0]:
                critical=roots_monotonic(lambda x:error_d(x,d),[a]+[x for x in critical if a<x<b]+[b])
                all_roots[d]=critical
            roots=all_roots[0];extremal=[a,b]+all_roots[1]
        error=lambda x:gelu(x)-mp.fsum(v*(x-a)**k for k,v in enumerate(pc))
        primitive_error=lambda x:primitive(x)-mp.fsum(v*(x-a)**(k+1)/(k+1) for k,v in enumerate(pc))
        nodes=sorted(set([a,b]+[x for x in roots if a<x<b]))
        root_count+=len(nodes)-2
        areas.append(mp.fsum(abs(primitive_error(r)-primitive_error(l)) for l,r in zip(nodes[:-1],nodes[1:])))
        for x in extremal:
            value=abs(error(x))
            if value>max_abs:max_abs=value;max_at=x
    bound=mp.mpf((28 if factored else 259))/(2*C)
    return dict(cells=n,interval=str(mp.mpf(6)/n),mean_abs=mp.nstr(mp.fsum(areas)/6,65),
                max_abs=mp.nstr(max_abs,65),max_at=mp.nstr(max_at,35),
                coefficient_rounding=quantized,interior_error_zeroes=root_count,
                coefficient_perturbation_uniform_bound=mp.nstr(bound,35),
                coefficients_sha256=hashlib.sha256(json.dumps(coef_rows,separators=(",",":")).encode()).hexdigest())

def main(out):
    assert not out.exists(),f"Refuse overwrite: {out}"
    mp.mp.dps=80
    result=dict(scope=[-4,2],mean_definition="integral(abs(exact_GELU(x)-approximation(x)),x=-4..2)/6",precision_digits=80,
        coordinate="t=M*(x-left), 0<=t<=6; left=-4+6*j/M exactly rational",input_scale=S,coefficient_output_scale=C,
        method="80-digit analytic antiderivative split at error roots; Hermite roots recursively isolated from exact fourth derivative roots; Phi line-residual roots isolated using normal-density extrema",
        max_method="Hermite derivative root isolation; Phi numerical bounded search within every cell and high-precision evaluation",
        final_floor_absolute_bound=str(mp.mpf(1)/C),
        limitations=["Numerical verification, not interval-arithmetic certification", "Curve MAE has uniform x weighting, not the selected activation distribution", "Fixed-coefficient curve omits final floor and discrete input rounding; their bounds are reported separately", "Adjacent smaller counts checked; no exhaustive all-count proof"],cases={})
    for name,n,factored in SETTINGS:
        ideal=analyze(n,factored,False)
        fixed=analyze(n,factored,True)
        assert abs(mp.mpf(ideal['mean_abs'])-mp.mpf(fixed['mean_abs']))<=mp.mpf(fixed['coefficient_perturbation_uniform_bound'])
        result['cases'][name]=dict(method="phi_linear_times_x" if factored else "hermite3",ideal=ideal,fixed_coefficients=fixed)
        print(name,ideal['mean_abs'],fixed['mean_abs'],flush=True)
    result['pairs']=[]
    for h,p,prev in PAIRS:
        hm=mp.mpf(result['cases'][h]['ideal']['mean_abs']);pm=mp.mpf(result['cases'][p]['ideal']['mean_abs'])
        prevm=mp.mpf(result['cases'][prev]['ideal']['mean_abs'])
        hf=mp.mpf(result['cases'][h]['fixed_coefficients']['mean_abs']);pf=mp.mpf(result['cases'][p]['fixed_coefficients']['mean_abs'])
        assert prevm>hm>=pm and abs(pm/hm-1)<mp.mpf('.01')
        assert abs(pf/hf-1)<mp.mpf('.01')
        # Include floor in a conservative comparison interval.
        floor=mp.mpf(1)/C
        assert pf+floor<hf-floor
        result['pairs'].append(dict(hermite=h,phi=p,previous_phi=prev,
            ideal_phi_vs_hermite_percent=mp.nstr((pm/hm-1)*100,35),
            fixed_phi_vs_hermite_percent=mp.nstr((pf/hf-1)*100,35),
            matches_within_one_percent=True,phi_no_worse_even_after_floor_bound=True,previous_phi_fails_ideal_mean_target=True))
    result['passed']=True
    result['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("output",type=Path)
    main(parser.parse_args().output)
