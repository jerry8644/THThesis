"""Independent exhaustive integer replay plus high-precision bin integration."""
import argparse
import hashlib
import json
from pathlib import Path
import mpmath as mp
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from numerics import S,C,O,save


def ref(kind,x):return mp.exp(x) if kind=='exp' else x*(1+mp.erf(x/mp.sqrt(2)))/2


def main(out,extension=False,wide=False):
    mp.mp.dps=70
    reports=[]
    for kind in ['gelu','exp']:
        for h in ([2.,4.] if wide else [1.,.5,.25]):
            for method in (['H_uniform','HR_tails'] if wide else ['H_tails'] if extension else ['H_uniform','HR_uniform','HR_tails']):
                name=f'{kind}_{method}_h{h:g}';path=out/(name+'.json');row=json.loads(path.read_text())
                cells=row['cells'];saved=np.load(out/(name+'_outputs.npy'));first=cells[0]['left']
                assert len(saved)==cells[-1]['left']+cells[-1]['width']-first+1
                count=0
                for i,cell in enumerate(cells):
                    a,w=cell['left'],cell['width'];cs=cell['coefficients']
                    if i:assert a==cells[i-1]['left']+cells[i-1]['width']
                    for x,key in [(a,'left_value'),(a+w,'right_value')]:
                        assert cell[key]==int(mp.nint(ref(kind,mp.mpf(x)/S)*O))
                    raw=[int(mp.nint(mp.mpf(v)*C)) for v in cell['fit']['coefficients']]
                    raw[0]+=cell['exp_constant_adjustment_units'];assert raw==cs
                    # Different form: exact object-integer Horner, then final
                    # rational scaling. No calls to implementation evaluate().
                    t=np.arange(1,w,dtype=np.int64).astype(object)
                    num=((cs[3]*t+cs[2]*w)*t+cs[1]*w*w)*t+cs[0]*w*w*w
                    expected=np.asarray(num//(128*w**3),dtype=np.int64)
                    assert np.array_equal(expected,saved[a-first+1:a-first+w]),name
                    assert saved[a-first]==cell['left_value'] and saved[a-first+w]==cell['right_value']
                    count+=w
                # Repeat continuous MAE using independent midpoint-linear
                # absolute-value integration over every quantization bin.
                # Taylor remainder gives a rigorous mathematical <= M2*d^2/24
                # mean bound, apart from floating-point evaluation roundoff.
                lo,hi=row['metrics']['continuous_domain'];q=np.arange(first,first+len(saved));x=q/S
                left=np.maximum((q-.5)/S,lo);right=np.minimum((q+.5)/S,hi);keep=right>left
                mid=(left[keep]+right[keep])/2;half=(right[keep]-left[keep])/2;y=saved[keep]/O
                if kind=='exp':f=np.exp(mid);slope=f;m2=1.
                else:
                    f=mid*ndtr(mid);slope=ndtr(mid)+mid*np.exp(-mid*mid/2)/np.sqrt(2*np.pi);m2=1.
                e=f-y;radius=np.abs(slope)*half
                linear=np.abs(e);cross=np.abs(e)<radius
                linear[cross]=(e[cross]**2+radius[cross]**2)/(2*radius[cross])
                linear_mae=float(np.sum(linear*(right[keep]-left[keep]),dtype=np.longdouble)/(hi-lo))
                bound=m2/(24*S*S)
                measured=row['metrics']['mean_absolute_error']
                assert abs(linear_mae-measured)<=bound+1e-12,(name,linear_mae,measured,bound)
                # High precision direct integration in deterministic original
                # input rounding bins, including edges and central regions.
                selected=set(np.linspace(first,first+len(saved)-1,20,dtype=int).tolist())
                for v in [-4,-1,0,1,4,-8]:
                    if first<=int(v*S)<first+len(saved):selected.add(int(v*S))
                deltas=[]
                for k in sorted(selected):
                    l=max(mp.mpf(lo),(mp.mpf(k)-mp.mpf('.5'))/S);r=min(mp.mpf(hi),(mp.mpf(k)+mp.mpf('.5'))/S)
                    if l>=r:continue
                    yy=mp.mpf(int(saved[k-first]))/O;err=lambda z:ref(kind,z)-yy
                    cuts=[l,r]
                    if err(l)*err(r)<0:
                        a,b=l,r;fa=err(a)
                        for _ in range(130):
                            m=(a+b)/2;fm=err(m)
                            if mp.sign(fa)==mp.sign(fm):a=m;fa=fm
                            else:b=m
                        cuts.insert(1,(a+b)/2)
                    exact=mp.fsum(abs(mp.quad(err,[a,b])) for a,b in zip(cuts,cuts[1:]))/(r-l)
                    target=(lambda z:np.exp(z)) if kind=='exp' else (lambda z:z*ndtr(z))
                    numerical=sum(quad(lambda z:abs(target(z)-float(yy)),float(a),float(b),epsabs=1e-16)[0] for a,b in zip(cuts,cuts[1:]))/float(r-l)
                    delta=abs(float(exact)-numerical);assert delta<2e-12,(name,k,delta);deltas.append(delta)
                reports.append(dict(id=name,all_integer_outputs_matched=True,integer_inputs_checked=len(saved),
                    continuous_mae_independent_linear_check=linear_mae,linearization_error_bound=bound,
                    high_precision_bins=len(deltas),max_bin_mae_difference=max(deltas),
                    case_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),passed=True))
                print(name+' independent audit passed',flush=True)
    save(out/('wide_numerical_audit.json' if wide else 'hermite_tails_numerical_audit.json' if extension else 'numerical_audit.json'),dict(all_passed=True,cases=reports))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--hermite-tails',action='store_true');p.add_argument('--wide',action='store_true');args=p.parse_args();main(args.output,args.hermite_tails,args.wide)
