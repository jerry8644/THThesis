"""Independent dense derivative bracketing and alternation checks (SciPy).

This audit does not call the fitting code or its derivative root isolation.
High precision re-evaluation checks all distinct non-negligible cubic fits.
"""
import argparse,json
from pathlib import Path
import mpmath as mp
import numpy as np
from scipy.special import erfc
from scipy.optimize import brentq
from numerics import S,save


def main(out,extension=False,wide=False):
    mp.mp.dps=90;seen=set();checks=[]
    for kind in ['gelu','exp']:
        for h in ([2.,4.] if wide else [1.,.5,.25]):
            for method in (['H_uniform','HR_tails'] if wide else ['H_tails'] if extension else ['H_uniform','HR_uniform','HR_tails']):
                data=json.loads((out/f'{kind}_{method}_h{h:g}.json').read_text())
                for cell in data['cells']:
                    fit=cell['fit'];a=cell['left']/S;b=(cell['left']+cell['width'])/S
                    if kind=='gelu' and b<=0:a,b=-b,-a
                    key=(kind,a,b,method.startswith('HR'))
                    if key in seen:continue
                    seen.add(key)
                    if fit['negligible_tail']:
                        assert mp.mpf(fit['negligible_error_bound'])<mp.mpf('1e-28');continue
                    cs=list(map(mp.mpf,fit['nonlinear_coefficients']));w=mp.mpf(b)-a
                    def value(x,n=0):
                        if kind=='exp':return mp.exp(x)
                        if n==0:return -x*mp.erfc(x/mp.sqrt(2))/2
                        return -mp.erfc(x/mp.sqrt(2))/2+x*mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
                    if not fit['history']:
                        for t,x in [(0,a),(1,b)]:
                            p=mp.polyval(cs[::-1],t);dp=mp.polyval([3*cs[3],2*cs[2],cs[1]],t)/w
                            assert abs(p-value(mp.mpf(x)))<mp.mpf('1e-60')
                            assert abs(dp-value(mp.mpf(x),1))<mp.mpf('1e-60')
                        checks.append(dict(key=key,kind='Hermite endpoint identity',passed=True));continue
                    scale=max(abs(value(mp.mpf(a))),abs(value(mp.mpf(b))),mp.mpf('1e-100'))
                    cf=np.array([float(v/scale) for v in cs]);ss=float(scale)
                    def derivative(t):
                        x=a+(b-a)*t
                        df=np.exp(x) if kind=='exp' else -.5*erfc(x/np.sqrt(2))+x*np.exp(-x*x/2)/np.sqrt(2*np.pi)
                        return (b-a)*df/ss-np.polynomial.polynomial.polyval(t,[cf[1],2*cf[2],3*cf[3]])
                    grid=np.linspace(0,1,2049);dv=derivative(grid);roots=[]
                    for j in np.flatnonzero(dv[:-1]*dv[1:]<0):roots.append(brentq(derivative,grid[j],grid[j+1],xtol=5e-15))
                    points=[mp.mpf(0)]+[mp.mpf(t) for t in roots]+[mp.mpf(1)]
                    errors=[value(mp.mpf(a)+w*t)-mp.polyval(cs[::-1],t) for t in points]
                    upper=max(map(abs,errors));expected=mp.mpf(fit['history'][-1]['upper'])
                    assert abs(upper/expected-1)<mp.mpf('1e-12'),(key,upper,expected)
                    runs=[]
                    for y in errors:
                        if y==0:continue
                        if runs and mp.sign(y)==mp.sign(runs[-1]):
                            if abs(y)>abs(runs[-1]):runs[-1]=y
                        else:runs.append(y)
                    assert len(runs)>=5,(key,len(runs))
                    best=max(min(abs(y) for y in runs[j:j+5]) for j in range(len(runs)-4))
                    gap=float((upper-best)/upper);assert gap<1e-10,(key,gap)
                    checks.append(dict(key=key,kind='independent derivative bracketing plus five alternating extrema',
                        relative_alternation_gap=gap,relative_maximum_difference=float(abs(upper/expected-1)),passed=True))
    save(out/('wide_fit_audit.json' if wide else 'hermite_tails_fit_audit.json' if extension else 'fit_audit.json'),dict(all_passed=True,distinct_cells=len(seen),nonnegligible_checks=checks,
        limitation='high-precision numerical audit; not an interval-arithmetic certificate'))
    print(f'{len(checks)} independent fit checks passed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--hermite-tails',action='store_true');p.add_argument('--wide',action='store_true');args=p.parse_args();main(args.output,args.hermite_tails,args.wide)
