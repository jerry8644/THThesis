"""Shared cubic construction, fixed scaling and exact integer evaluation.

Hermite and Hermite+Remez use the same normalized-power coefficient format.
This is a fixed-scale controlled reimplementation, not YC's width-coupled
endpoint/slope encoding. Input/output=2048; polynomial coefficients=262144.
"""
import functools
import json
from pathlib import Path
import mpmath as mp

S, C, O = 2048, 262144, 2048


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def f(kind, x, n=0):
    if kind == 'exp':
        return mp.exp(x)
    # Stable nonlinear part of GELU on x >= 0, without subtracting x.
    phi=mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
    if n==0:return -x*mp.erfc(x/mp.sqrt(2))/2
    if n==1:return -mp.erfc(x/mp.sqrt(2))/2+x*phi
    if n==2:return (2-x*x)*phi
    if n==3:return x*(x*x-4)*phi
    if n==4:return (-x**4+7*x*x-4)*phi
    raise ValueError(n)


def full(kind, x):
    return mp.exp(x) if kind=='exp' else x*mp.erfc(-x/mp.sqrt(2))/2


def poly(c,t,n=0):
    d=[c[k]*mp.factorial(k)/mp.factorial(k-n) for k in range(n,len(c))]
    return mp.polyval(d[::-1],t) if d else mp.mpf(0)


def bisect(fn,a,b):
    fa=fn(a)
    for _ in range(150):
        mid=(a+b)/2;v=fn(mid)
        if v==0:return mid
        if mp.sign(v)==mp.sign(fa):a=mid;fa=v
        else:b=mid
        if b-a<mp.mpf('1e-34'):break
    return (a+b)/2


def critical(kind,a,b,c,lowest=1):
    h=b-a
    roots=[] if kind=='exp' else [v for v in [mp.sqrt((7-mp.sqrt(33))/2),mp.sqrt((7+mp.sqrt(33))/2)] if a<v<b]
    for n in range(3,lowest-1,-1):
        fn=lambda x:f(kind,x,n)-poly(c,(x-a)/h,n)/h**n
        cuts=[a]+roots+[b]
        roots=[x for x in roots if fn(x)==0]
        for l,r in zip(cuts,cuts[1:]):
            if fn(l)*fn(r)<0:roots.append(bisect(fn,l,r))
        roots=sorted(set(roots))
    return roots


@functools.lru_cache(None)
def fit(kind,left,right,remez):
    mp.mp.dps=80
    a,b=mp.mpf(left),mp.mpf(right);h=b-a
    # Negative GELU cells are reflected; every original cell is still stored.
    if kind=='gelu' and b<=0:
        row=fit(kind,str(-b),str(-a),remez)
        coeff=list(map(mp.mpf,row['coefficients']))
        reflected=[(-1)**j*mp.fsum(coeff[k]*mp.binomial(k,j) for k in range(j,4)) for j in range(4)]
        reflected[0]+=a;reflected[1]+=h
        return dict(row,coefficients=[mp.nstr(x,80) for x in reflected],reflected=True)
    ya,yb=f(kind,a),f(kind,b);ma,mb=h*f(kind,a,1),h*f(kind,b,1)
    base=[ya,ma,-3*ya+3*yb-2*ma-mb,2*ya-2*yb+ma+mb]
    merged=base[:];history=[];negligible=False
    # A conservative bound proves the entire nonlinear function and Hermite
    # coefficients are <1e-28 here. Returning zero has no coefficient rounding
    # effect at C=2^18. This is recorded, never labeled a converged Remez fit.
    if kind=='gelu' and a>=12:
        bound=abs(ya)+abs(yb)+2*abs(ma)+2*abs(mb)
        assert bound<mp.mpf('1e-28')
        merged=[mp.mpf(0)]*4;negligible=True
    elif remez:
        refs=[(1-mp.cos(mp.pi*i/4))/2 for i in range(5)]
        residual=lambda t:f(kind,a+h*t)-poly(base,t)
        for iteration in range(100):
            mat=mp.matrix([[t**k for k in range(4)]+[(-1)**i] for i,t in enumerate(refs)])
            sol=mp.lu_solve(mat,mp.matrix([residual(t) for t in refs]))
            merged=[base[k]+sol[k] for k in range(4)]
            error=lambda x:f(kind,x)-poly(merged,(x-a)/h)
            points=[a]+critical(kind,a,b,merged)+[b]
            runs=[]
            for x in sorted(set(points+[a+h*t for t in refs])):
                y=error(x)
                if y==0:continue
                if runs and mp.sign(y)==mp.sign(runs[-1][1]):
                    if abs(y)>abs(runs[-1][1]):runs[-1]=(x,y)
                else:runs.append((x,y))
            assert len(runs)>=5,(kind,a,b,len(runs))
            best=max([runs[i:i+5] for i in range(len(runs)-4)],key=lambda r:min(abs(y) for x,y in r))
            upper=max(abs(error(x)) for x in points);lower=min(abs(y) for x,y in best)
            gap=(upper-lower)/upper
            history.append(dict(iteration=iteration+1,upper=mp.nstr(upper,40),gap=mp.nstr(gap,30)))
            if gap<mp.mpf('1e-20'):break
            refs=[(x-a)/h for x,y in best]
        else:raise RuntimeError(f'Remez failed: {kind} {a} {b}')
    nonlinear=merged[:]
    if kind=='gelu':merged[0]+=a;merged[1]+=h
    return dict(coefficients=[mp.nstr(x,80) for x in merged],
                nonlinear_coefficients=[mp.nstr(x,80) for x in nonlinear],
                history=history,negligible_tail=negligible,
                negligible_error_bound=mp.nstr(bound,40) if negligible else None)


def min_poly(c):
    points=[mp.mpf(0),mp.mpf(1)]
    if c[3]!=0:
        disc=4*c[2]**2-12*c[3]*c[1]
        if disc>=0:
            points.extend(t for t in [(-2*c[2]+sign*mp.sqrt(disc))/(6*c[3]) for sign in [-1,1]] if 0<t<1)
    elif c[2]!=0:
        t=-c[1]/(2*c[2])
        if 0<t<1:points.append(t)
    return min(poly(c,t) for t in points)


def make_cell(kind,a,b,remez):
    result=fit(kind,str(mp.mpf(a)/S),str(mp.mpf(b)/S),remez)
    cs=[int(mp.nint(mp.mpf(v)*C)) for v in result['coefficients']]
    adjustment=0
    if kind=='exp':
        minimum=min_poly(list(map(mp.mpf,cs)))
        if minimum<0:
            adjustment=int(mp.ceil(-minimum));cs[0]+=adjustment
        assert min_poly(list(map(mp.mpf,cs)))>=0
    return dict(kind=1 if kind=='gelu' else 2,left=a,width=b-a,coefficients=cs,
        left_value=int(mp.nint(full(kind,mp.mpf(a)/S)*O)),
        right_value=int(mp.nint(full(kind,mp.mpf(b)/S)*O)),
        exp_constant_adjustment_units=adjustment,fit=result)


def evaluate(cell,x):
    a,w=cell['left'],cell['width'];t=x-a
    assert 0<=t<=w
    if t==0:return cell['left_value']
    if t==w:return cell['right_value']
    num=sum(v*t**k*w**(3-k) for k,v in enumerate(cell['coefficients']))
    return num//((C//O)*w**3)


def partition(a,b,width):
    """Anchor at the right endpoint (0 for exp); preserve measured left bound."""
    assert a<b and width>0
    return sorted({a,b,*range(b-width,a,-width)})
