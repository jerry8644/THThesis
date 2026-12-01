"""Fresh common-scale Hermite sweep. No float32 casts, no proof benchmark."""
from pathlib import Path
from fractions import Fraction
import ctypes
import csv
import hashlib
import json
import math
import subprocess
import time
import numpy as np
from scipy.special import ndtr

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/hermite-shared-scale-2026-11-18'
SOURCE=Path(__file__).with_suffix('.cpp')
WIDTHS=[1.,.5,.25,.125]
POWERS=list(range(11,31))
FOLDERS={1.:'2026-09-22-h1',.5:'2026-09-10-h0.5',.25:'2026-09-09-v2',.125:'2026-09-10-h0.125'}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,o):Path(p).write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def f(x):return x*ndtr(x)
def fp(x):return ndtr(x)+x*np.exp(-x*x/2)/np.sqrt(2*np.pi)

def main():
    start=time.perf_counter()
    OUT.mkdir(exist_ok=False)
    (OUT/'source').mkdir();(OUT/'cases').mkdir()
    for p in [Path(__file__),SOURCE]:(OUT/'source'/p.name).write_bytes(p.read_bytes())
    plan=dict(widths=WIDTHS,powers=POWERS,table_domain=[-64,64],evaluation_domain=[-5,5],
              scales='A=2^p for input, output, endpoint values and slopes; C=A',
              arithmetic='Exact signed integer polynomial, nearest-even input/value/slope, floor final output once',
              storage='float64 reference and dequantized plotting only; no float32 casts; integer input/output',
              batches=[dict(name='screen',n=81920,seed=2026111801),dict(name='confirm',n=163840,seed=2026111802)],
              shared_inputs='Each batch uses exactly the same stratified uniform x for every h and p',
              selection='No early stop. Report all 80 settings in both batches. Descriptive plateau candidates only.',
              scope='Function accuracy only; no full-model inference, proof timing or claim of optimality',
              source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),SOURCE]})
    save(OUT/'plan.json',plan);(OUT/'plan.sha256').write_text(sha(OUT/'plan.json')+'\n')
    subprocess.run(['clang++','-std=c++17','-O3','-shared','-fPIC',str(SOURCE),'-o',str(OUT/'shared_scale.dylib')],check=True)
    lib=ctypes.CDLL(str(OUT/'shared_scale.dylib'))
    arr=np.ctypeslib.ndpointer(dtype=np.int64,ndim=1,flags='C_CONTIGUOUS')
    lib.shared_scale_eval.argtypes=[arr,ctypes.c_int64,arr,arr,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,arr]
    lib.shared_scale_eval.restype=ctypes.c_int
    def evaluate(x,v,m,A,K):
        y=np.empty(len(x),dtype=np.int64)
        assert lib.shared_scale_eval(x,len(x),v,m,len(v)-1,A,K,y)==0
        return y
    def oracle(x,v,m,A,K):
        S=A//K;j=min((int(x)+64*A)//S,len(v)-2);t=Fraction(int(x)+64*A-j*S,S)
        z=(2*t**3-3*t*t+1)*int(v[j])+(-2*t**3+3*t*t)*int(v[j+1])
        z+=Fraction(1,K)*((t**3-2*t*t+t)*int(m[j])+(t**3-t*t)*int(m[j+1]))
        return z.numerator//z.denominator
    tables={};U={};sources={};checks=[]
    for h in WIDTHS:
        K=round(1/h);knots=np.arange(-64,64+h/2,h)
        path=ROOT/'YCThesisRepo-macos/results/gelu_uniform_hermite_mae'/FOLDERS[h]/'uniform_interval_stats.csv'
        cells=[r for r in csv.DictReader(path.open()) if float(r['left'])>=-5 and float(r['right'])<=5]
        assert len(cells)==int(10/h)
        U[h]=math.fsum(float(r['uniform_interval_mae'])*h for r in cells)/10
        sources[str(path.relative_to(ROOT))]=sha(path)
        # Preserve the historical float64 coefficient generator's operation order.
        fv=np.array([float(z)*(.5*(1+math.erf(float(z)/math.sqrt(2)))) for z in knots])
        fm=np.array([.5*(1+math.erf(float(z)/math.sqrt(2)))+float(z)*math.exp(-float(z)**2/2)/math.sqrt(2*math.pi) for z in knots])
        for p in POWERS:
            A=2**p;S=A//K
            v=np.rint(A*fv).astype(np.int64);m=np.rint(A*fm).astype(np.int64)
            assert max(abs(v))<=64*A and max(abs(m))<=2*A
            bound=(K*int(max(abs(v)))+2*int(max(abs(m))))*S**3
            assert bound<2**127
            tables[h,p]=(v,m,A,K)
            # Every knot and its neighboring ticks across the complete LUT,
            # plus interior points, independently checked with exact Fractions.
            bx=sorted({q for b in range(-64*A,64*A+1,S) for q in [b-1,b,b+1] if -64*A<=q<=64*A})
            bx+=list(np.random.default_rng(71+p).integers(-64*A,64*A+1,64))
            bx=np.array(bx,dtype=np.int64);by=evaluate(bx,v,m,A,K)
            for x,y in zip(bx,by):assert int(y)==oracle(x,v,m,A,K)
            checks.append(dict(h=h,power=p,exact_fraction_checks=len(bx),integer_bound=str(bound)))
            save(OUT/'cases'/f'h{h:g}_p{p}_lut.json',dict(h=h,power=p,A=A,C=A,values=v.tolist(),slopes=m.tolist()))
        print(f'table and boundary checks h={h:g}',flush=True)
    results=[]
    for batch in plan['batches']:
        n=batch['n'];rng=np.random.default_rng(batch['seed'])
        x=-5+(np.arange(n)+rng.random(n))*(10/n)
        np.save(OUT/f"inputs_{batch['name']}.npy",x)
        F=f(x)
        for h in WIDTHS:
            a=np.floor(x/h)*h;t=(x-a)/h
            H=(2*t**3-3*t*t+1)*f(a)+(-2*t**3+3*t*t)*f(a+h)
            H+=h*((t**3-2*t*t+t)*fp(a)+(t**3-t*t)*fp(a+h))
            us=float(np.mean(abs(F-H)));group=[]
            for p in POWERS:
                v,m,A,K=tables[h,p];X=np.rint(A*x).astype(np.int64)
                yi=evaluate(X,v,m,A,K);Y=yi.astype(np.float64)/A
                eabs=abs(F-Y);qabs=abs(H-Y)
                E=float(np.mean(eabs));Q=float(np.mean(qabs))
                assert abs(E-us)<=Q+1e-16
                row=dict(batch=batch['name'],h=h,power=p,A=A,C=A,n=n,U=U[h],U_sample=us,E=E,Q=Q,
                         E_over_U_pct=100*E/U[h],Q_over_U_pct=100*Q/U[h],
                         U_sampling_relative_pct=100*(us-U[h])/U[h],
                         max_absolute_error=float(max(eabs)),max_quantization_discrepancy=float(max(qabs)),
                         output_int_sha256=hashlib.sha256(yi.tobytes()).hexdigest(),
                         decrease_over_U_pct=None,decrease_over_previous_E_pct=None,
                         per_cell_E=eabs.reshape(int(10/h),-1).mean(axis=1).tolist(),
                         per_cell_Q=qabs.reshape(int(10/h),-1).mean(axis=1).tolist())
                if group:
                    delta=group[-1]['E']-E
                    row['decrease_over_U_pct']=100*delta/U[h]
                    row['decrease_over_previous_E_pct']=100*delta/group[-1]['E']
                # Audit actual sampled interior outputs separately from boundaries.
                for i in np.linspace(0,n-1,24,dtype=int):
                    assert int(yi[i])==oracle(X[i],v,m,A,K)
                group.append(row)
            results.extend(group)
            print(f"{batch['name']} h={h:g} complete; sampled U difference={100*(us-U[h])/U[h]:+.6f}%",flush=True)
        save(OUT/'results.json',dict(plan=plan,rows=results,baseline_sources=sources))
    stability=[]
    for h in WIDTHS:
        a=[r for r in results if r['h']==h and r['batch']=='screen'];b=[r for r in results if r['h']==h and r['batch']=='confirm']
        stability.append(dict(h=h,max_E_difference_over_U_pct=max(abs(l['E']-r['E'])/U[h]*100 for l,r in zip(a,b)),
                              differences_by_power=[dict(power=l['power'],E_difference_over_U_pct=100*(l['E']-r['E'])/U[h]) for l,r in zip(a,b)]))
    for p,digest in sources.items():assert sha(ROOT/p)==digest
    audit=dict(all_scales_equal=True,no_float32_casts=True,all_160_settings_completed=len(results)==160,
               all_fraction_checks_passed=True,checks=checks,
               sampled_fraction_checks=160*24,all_intermediates_within_int128=True,
               independent_batches=stability,baseline_sources_unchanged=True,
               elapsed_seconds=time.perf_counter()-start)
    save(OUT/'audit.json',audit)
    for h in WIDTHS:
        print('\nh',h,'p E/U% Q/U% delta/U%')
        for r in results:
            if r['h']==h and r['batch']=='confirm':print(r['power'],f"{r['E_over_U_pct']:.6f}",f"{r['Q_over_U_pct']:.6f}",r['decrease_over_U_pct'])
    print('elapsed_seconds',audit['elapsed_seconds'],flush=True)

if __name__=='__main__':main()
