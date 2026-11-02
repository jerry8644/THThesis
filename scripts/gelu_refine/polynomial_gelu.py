"""Degree-n GELU residual analysis and barycentric Remez, positive coordinates.

All derivative roots are isolated downwards from the analytic (n+1)st
derivative. High-precision numerical verification, not interval arithmetic.
"""
import functools
import mpmath as mp
import numpy as np
import remez_cubic as cubic


@functools.lru_cache(None)
def derivative_coefficients(n):
    if n == 2: return (2, 0, -1)
    p=derivative_coefficients(n-1)
    d=[(i+1)*p[i+1] for i in range(len(p)-1)]+[0,0]
    for i,v in enumerate(p): d[i+1]-=v
    return tuple(d)


def q(x,n=0):
    if n<2: return cubic.q(x,n)
    return mp.polyval(list(reversed(derivative_coefficients(n))),x)*mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)


def differentiated(c,n):
    return [c[k]*int(mp.factorial(k)/mp.factorial(k-n)) for k in range(n,len(c))]


def poly(c,t,n=0):
    d=differentiated(c,n)
    return mp.polyval(list(reversed(d)),t) if d else mp.mpf(0)


def reflect(c):
    """Coefficients of p(1-t), preserving high precision."""
    return [(-1)**j*mp.fsum(c[k]*mp.binomial(k,j) for k in range(j,len(c))) for j in range(len(c))]


def derivative_roots(n):
    p=derivative_coefficients(n)
    guesses=np.polynomial.polynomial.polyroots(p)
    roots=[]
    for z in guesses:
        if abs(z.imag)<1e-8:
            root=mp.findroot(lambda x:mp.polyval(list(reversed(p)),x),mp.mpf(float(z.real)))
            assert abs(mp.polyval(list(reversed(p)),root))<mp.mpf('1e-70')
            roots.append(root)
    assert len(roots)==len(p)-1  # GELU derivatives used here have all real roots.
    return sorted(roots)


def roots_by_order(a,c,endpoint_hermite=False,lowest=0):
    degree=len(c)-1;b=a+1
    critical=[x for x in derivative_roots(degree+1) if a<x<b]
    result={degree+1:critical}
    for k in range(degree,lowest-1,-1):
        dc=list(reversed(differentiated(c,k)))
        def error(x):
            if endpoint_hermite and k<2 and x in (a,b):return mp.mpf(0)
            return q(x,k)-mp.polyval(dc,x-a)
        cuts=[a]+critical+[b];roots=[]
        for x in critical:
            if error(x)==0:roots.append(x)
        for l,r in zip(cuts,cuts[1:]):
            if error(l)*error(r)<0:roots.append(cubic.bracket_root(error,l,r))
        critical=sorted(roots);result[k]=critical
    return result


def analyze(a,c,endpoint_hermite=False,quadrature=False):
    a=mp.mpf(a);b=a+1
    roots=roots_by_order(a,c,endpoint_hermite)
    error=lambda x:q(x)-poly(c,x-a)
    primitive=lambda x:cubic.primitive_q(x)-mp.fsum(c[k]*(x-a)**(k+1)/(k+1) for k in range(len(c)))
    extrema=[a]+roots[1]+[b];cuts=[a]+roots[0]+[b];pieces=[];diffs=[]
    for l,r in zip(cuts,cuts[1:]):
        area=primitive(r)-primitive(l)
        if quadrature:
            numeric=mp.quad(error,[l,(l+r)/2,r],method='gauss-legendre',maxdegree=8)
            relative=abs(area-numeric)/abs(area)
            assert relative<mp.mpf('1e-35'),(a,relative)
            diffs.append(relative)
        assert all(mp.sign(error(l+(r-l)*i/8))==mp.sign(area) for i in range(1,8))
        pieces.append(dict(left=mp.nstr(l,80),right=mp.nstr(r,80),signed_area=mp.nstr(area,80),
                           signed_mean_error=mp.nstr(area/(r-l),80),sign=int(mp.sign(area))))
    return dict(max_absolute_error=mp.nstr(max(abs(error(x)) for x in extrema),80),
                uniform_interval_mae=mp.nstr(mp.fsum(abs(mp.mpf(p['signed_area'])) for p in pieces),80),
                extrema=[dict(x=mp.nstr(x,80),error=mp.nstr(error(x),80)) for x in extrema],
                residual_roots=[mp.nstr(x,80) for x in roots[0]],pieces=pieces,
                quadrature_relative_difference=mp.nstr(max(diffs,default=mp.mpf(0)),30))


def fit(a,degree=8):
    a=mp.mpf(a);h=cubic.hermite(a);count=degree+2
    residual=lambda t:q(a+t)-poly(h,t)
    ref=[(1-mp.cos(mp.pi*i/(count-1)))/2 for i in range(count)];history=[]
    for iteration in range(60):
        weights=[1/mp.fprod(ref[i]-ref[j] for j in range(count) if j!=i) for i in range(count)]
        values=[residual(t) for t in ref]
        level=mp.fsum(w*v for w,v in zip(weights,values))/mp.fsum(w*(-1)**i for i,w in enumerate(weights))
        values=[v-level*(-1)**i for i,v in enumerate(values)]
        correction=list(mp.lu_solve(mp.matrix([[t**j for j in range(degree+1)] for t in ref[:-1]]),mp.matrix(values[:-1])))
        merged=[v+(h[j] if j<4 else 0) for j,v in enumerate(correction)]
        error=lambda t:q(a+t)-poly(merged,t)
        extrema=[mp.mpf(0)]+[x-a for x in roots_by_order(a,merged,lowest=1)[1]]+[mp.mpf(1)]
        upper=max(abs(error(t)) for t in extrema);runs=[]
        for t in sorted(set(extrema+ref)):
            v=error(t)
            if v==0:continue
            if runs and mp.sign(v)==mp.sign(runs[-1][1]):
                if abs(v)>abs(runs[-1][1]):runs[-1]=(t,v)
            else:runs.append((t,v))
        assert len(runs)>=count
        imax=max(range(len(runs)),key=lambda i:abs(runs[i][1]))
        options=[runs[i:i+count] for i in range(len(runs)-count+1) if i<=imax<i+count]
        selected=max(options,key=lambda row:min(abs(v) for _,v in row))
        lower=min(abs(v) for _,v in selected);gap=(upper-lower)/upper
        history.append(dict(iteration=iteration+1,upper=mp.nstr(upper,60),lower=mp.nstr(lower,60),relative_gap=mp.nstr(gap,30)))
        if gap<mp.mpf('1e-35'):
            return dict(merged=[mp.nstr(x,110) for x in merged],history=history,
                        alternating_x=[mp.nstr(a+t,90) for t,_ in selected],alternating_error=[mp.nstr(v,90) for _,v in selected])
        ref=[t for t,_ in selected]
    raise RuntimeError('Remez did not converge')
