"""Degree-three residual Remez with analytic GELU derivative root isolation.

Pachon & Trefethen (2009), Sections 2, 3.2--3.3. We use their barycentric
leveled-error formula and exchange, with high precision and GELU-specific
global root isolation instead of Chebfun's polynomial root finder.
All computations use u=abs(x); GELU(x)=max(x,0)+q(u).
"""
import itertools
import mpmath as mp


def q(x, order=0):
    phi = mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
    if order == 0: return -x*mp.erfc(x/mp.sqrt(2))/2
    if order == 1: return -mp.erfc(x/mp.sqrt(2))/2+x*phi
    if order == 2: return (2-x*x)*phi
    if order == 3: return x*(x*x-4)*phi
    if order == 4: return (-x**4+7*x*x-4)*phi
    raise ValueError(order)


def poly(c, t, order=0):
    return mp.fsum(c[k]*mp.factorial(k)/mp.factorial(k-order)*t**(k-order)
                   for k in range(order, 4))


def hermite(a):
    ya,yb,ma,mb=q(a),q(a+1),q(a,1),q(a+1,1)
    return [ya,ma,-3*ya+3*yb-2*ma-mb,2*ya-2*yb+ma+mb]


def bracket_root(fun, left, right):
    fl,fr=fun(left),fun(right)
    assert fl*fr<0
    # Bracketing keeps the root inside its proven monotonicity interval.
    for _ in range(230):
        mid=(left+right)/2; fm=fun(mid)
        if fm == 0: return mid
        if mp.sign(fm)==mp.sign(fl): left=mid; fl=fm
        else: right=mid
        if right-left<mp.mpf('1e-60'): break
    return (left+right)/2


def roots_by_order(a, c, endpoint_hermite=False, lowest=0):
    b=a+1
    critical=[x for x in sorted(mp.sqrt((7+s*mp.sqrt(33))/2) for s in [-1,1]) if a<x<b]
    result={4:critical}
    for k in range(3,lowest-1,-1):
        def err(x):
            if endpoint_hermite and k<2 and x in (a,b): return mp.mpf(0)
            return q(x,k)-poly(c,x-a,k)
        cuts=[a]+critical+[b]; roots=[]
        for x in critical:
            if err(x)==0: roots.append(x)
        for l,r in zip(cuts,cuts[1:]):
            if err(l)*err(r)<0: roots.append(bracket_root(err,l,r))
        critical=sorted(roots); result[k]=critical
    return result


def exchange(candidates, error):
    runs=[]
    for x in sorted(set(candidates)):
        value=error(x)
        if value==0: continue
        if runs and mp.sign(value)==mp.sign(runs[-1][1]):
            if abs(value)>abs(runs[-1][1]): runs[-1]=(x,value)
        else: runs.append((x,value))
    assert len(runs)>=5, len(runs)
    imax=max(range(len(runs)),key=lambda i:abs(runs[i][1]))
    options=[runs[i:i+5] for i in range(len(runs)-4) if i<=imax<i+5]
    best=max(options,key=lambda row:min(abs(v) for _,v in row))
    return [x for x,_ in best]


def fit_cell(a):
    a=mp.mpf(a); h=hermite(a)
    residual=lambda t:q(a+t)-poly(h,t)
    ref=[(1-mp.cos(mp.pi*i/4))/2 for i in range(5)]
    history=[]
    for iteration in range(60):
        weights=[1/mp.fprod(ref[i]-ref[j] for j in range(5) if j!=i) for i in range(5)]
        values=[residual(t) for t in ref]
        level=mp.fsum(w*v for w,v in zip(weights,values))/mp.fsum(w*(-1)**i for i,w in enumerate(weights))
        values=[v-level*(-1)**i for i,v in enumerate(values)]
        correction=list(mp.lu_solve(mp.matrix([[t**j for j in range(4)] for t in ref[:4]]),mp.matrix(values[:4])))
        merged=[u+v for u,v in zip(h,correction)]
        error=lambda t:q(a+t)-poly(merged,t)
        critical=roots_by_order(a,merged,lowest=1)[1]
        extrema=[mp.mpf(0)]+[x-a for x in critical]+[mp.mpf(1)]
        upper=max(abs(error(t)) for t in extrema)
        newref=exchange(extrema+ref,error)
        lower=min(abs(error(t)) for t in newref)
        gap=(upper-lower)/upper
        history.append(dict(iteration=iteration+1,upper=mp.nstr(upper,50),lower=mp.nstr(lower,50),relative_gap=mp.nstr(gap,30)))
        if gap<mp.mpf('1e-35'):
            return dict(left=int(a),right=int(a+1),hermite=[mp.nstr(x,100) for x in h],
                        correction=[mp.nstr(x,100) for x in correction],merged=[mp.nstr(x,100) for x in merged],
                        alternating_x=[mp.nstr(a+t,80) for t in newref],
                        alternating_error=[mp.nstr(error(t),80) for t in newref],history=history)
        ref=newref
    raise RuntimeError(f'Remez did not converge on [{a},{a+1}]')


def primitive_q(x):
    phi=mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
    return ((1-x*x)*mp.erfc(x/mp.sqrt(2))/2+x*phi)/2


def analyze_cell(a,c,endpoint_hermite=False,quadrature=False):
    a=mp.mpf(a);b=a+1
    roots=roots_by_order(a,c,endpoint_hermite)
    error=lambda x:q(x)-poly(c,x-a)
    primitive=lambda x:primitive_q(x)-mp.fsum(c[k]*(x-a)**(k+1)/(k+1) for k in range(4))
    extrema=[a]+roots[1]+[b]
    maximum=max(abs(error(x)) for x in extrema)
    cuts=[a]+roots[0]+[b]; pieces=[]; diffs=[]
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
    mae=mp.fsum(abs(mp.mpf(p['signed_area'])) for p in pieces)
    return dict(max_absolute_error=mp.nstr(maximum,80),uniform_interval_mae=mp.nstr(mae,80),
                extrema=[dict(x=mp.nstr(x,80),error=mp.nstr(error(x),80)) for x in extrema],
                residual_roots=[mp.nstr(x,80) for x in roots[0]],pieces=pieces,
                quadrature_relative_difference=mp.nstr(max(diffs,default=mp.mpf(0)),30))
