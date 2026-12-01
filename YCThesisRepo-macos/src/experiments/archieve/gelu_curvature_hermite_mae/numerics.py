"""Stable reference arithmetic and certified series for high precision evaluation."""
import csv
import json
import math
from pathlib import Path
import mpmath as mp

H = mp.mpf('0.25')


def decimal(x, digits=85):
    return mp.nstr(x, digits, strip_zeros=False)


def f(x):
    if x > 0:
        return x + f(-x)
    return x * mp.erfc(-x / mp.sqrt(2)) / 2


def fp(x):
    if x > 0:
        return 1 - fp(-x)
    return mp.erfc(-x / mp.sqrt(2)) / 2 + x * mp.exp(-x*x/2) / mp.sqrt(2*mp.pi)


def curvature(x):
    return abs(2-x*x)*mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)/(1+fp(x)**2)**mp.mpf('1.5')


def integral(j, dps):
    with mp.workdps(dps):
        a = mp.mpf(-64) + j*H
        b = a+H
        # Scaling by midpoint density keeps even 10^-889 tails numerically visible.
        scale = mp.exp(-((a+b)/2)**2/2)/mp.sqrt(2*mp.pi)
        cuts = [a] + [v for v in [-mp.sqrt(2), mp.sqrt(2)] if a < v < b] + [b]
        value, err = mp.quad(lambda x: curvature(x)/scale, cuts, method='gauss-legendre',
                             error=True, maxdegree=9)
        assert err < mp.mpf('1e-60')*abs(value), (j, dps, err)
        return +(value*scale/H), +(err*scale/H)


def error(x, dps=80):
    with mp.workdps(dps):
        x = mp.mpf(float(x)) if not isinstance(x, mp.mpf) else +x
        assert abs(x) <= 64
        # Error only is reflection invariant; curvature is never reflected.
        x = -abs(x)
        a = mp.floor(x/H)*H
        if x == 0:
            a = -H
        b = a+H
        t = (x-a)/H
        if t in (0, 1):
            return mp.mpf(0)
        est = (2*t**3-3*t*t+1)*f(a)+(t**3-2*t*t+t)*H*fp(a)
        est += (-2*t**3+3*t*t)*f(b)+(t**3-t*t)*H*fp(b)
        return +abs(est-f(x))


def make_series(j):
    """Taylor evaluation of (f-H)/(z²-1/4)², with a Cauchy tail certificate.

    z=(x-midpoint)/h, |z|<=1/2. f'' is an entire function. On |z|=R,
    its modulus is <= density(mid)*((|mid|+hR)^2+2)*exp(|mid|hR+(hR)^2/2).
    Thus |c_n| <= B*h²/[n(n-1)*R^(n-2)]. Hermite monomial error divided
    by the endpoint factor is bounded by binom(n,4)*(1/2)^(n-4).
    The certificate bounds the omitted quotient, including near endpoints.
    """
    with mp.workdps(160):
        mid = -64+(mp.mpf(j)+mp.mpf('.5'))*H
        density = mp.exp(-mid*mid/2)/mp.sqrt(2*mp.pi)
        R = mp.mpf(4)
        B = density*((abs(mid)+H*R)**2+2)*mp.exp(abs(mid)*H*R+(H*R)**2/2)
        N = 80
        def omitted_bound(n):
            term = B*H**2/(n*(n-1)*R**(n-2))*mp.binomial(n,4)*mp.mpf('.5')**(n-4)
            ratio = mp.mpf('.5')/R * (n-1)/(n-3)
            return term/(1-ratio)
        while omitted_bound(N+1) > density*mp.mpf('1e-100'):
            N += 1
        ds = [mp.mpf(1), -mid]
        for k in range(2,N):
            ds.append((-mid*ds[-1]-ds[-2])/k)
        cs = [mp.mpf(0)]*(N+1)
        for n in range(2,N+1):
            d = lambda k: ds[k] if k >= 0 else mp.mpf(0)
            cs[n] = density*((2-mid*mid)*d(n-2)-2*mid*d(n-3)-d(n-4))*H**n/(n*(n-1))
        q = [mp.mpf(0)]*(N+1)
        for k in range(N-4,-1,-1):
            q[k] = cs[k+4]+mp.mpf('.5')*q[k+2]-mp.mpf('.0625')*q[k+4]
        q = q[:N-3]
        bound = omitted_bound(N+1)
        # Trim only when the uniform discarded contribution is certified tiny.
        while len(q)>1 and abs(q[-1])*mp.mpf('.5')**(len(q)-1) < density*mp.mpf('1e-95'):
            bound += abs(q[-1])*mp.mpf('.5')**(len(q)-1)
            q.pop()
        return {'interval':j, 'degree':len(q)-1, 'coefficients':[decimal(v,105) for v in q],
                'quotient_absolute_tail_bound':decimal(bound,105), 'density':decimal(density,105), 'taylor_degree':N}


def prepare(out):
    out = Path(out)
    mp.mp.dps=100
    records, checks, series = [], [], []
    for j in range(512):
        low, elow = integral(j,80)
        high, ehigh = integral(j,160)
        rel = abs(low-high)/high
        assert low > 0 and high > 0 and rel <= mp.mpf('1e-20')
        a = mp.mpf(-64)+j*H
        records.append({'interval':j,'left':str(a),'right':str(a+H),
                        'interval_mean_curvature':decimal(low),'midpoint_curvature':decimal(curvature(a+H/2))})
        checks.append({'interval':j,'value_80':decimal(low),'value_160':decimal(high,165),
                       'relative_difference':decimal(rel),'passed':True,
                       'estimated_absolute_quadrature_error_80':decimal(elow),
                       'estimated_absolute_quadrature_error_160':decimal(ehigh)})
        if j < 256:
            series.append(make_series(j))
        if j%32==0:
            print(f'curvature {j}/512',flush=True)
    with open(out/'interval_curvature.csv','w') as fobj:
        writer=csv.DictWriter(fobj,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    (out/'curvature_checks.json').write_text(json.dumps(checks,indent=2))
    (out/'series.json').write_text(json.dumps(series))
    with open(out/'series.txt','w') as fobj:
        for row in series:
            fobj.write(str(len(row['coefficients']))+'\n'+'\n'.join(row['coefficients'])+'\n')
    print('curvature and coefficients complete',flush=True)


if __name__=='__main__':
    import sys
    prepare(sys.argv[1])
