"""One true [-4,2] cell: endpoint Hermite and degree 3..10 Remez.

Reuse the frozen common GPT-2 inputs; independently fit/validate the whole cell.
For degrees 9/10, certify uniqueness with the field plus modulo 2^48 checks.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import mpmath as mp
import degree_error_table as study
import polynomial_gelu as pg
from prepare_proof_benchmark import hermite, integer_eval, S, C
from run_proof_benchmark import sha, save, ROOT

ORDER=['H6']+[f'H6R{d}' for d in range(3,11)]
MODULUS=21888242871839275222246405745257275088548364400416034343698204186575808495617


def extrema(coeff, tolerance, left=-4, right=2):
    a,b=mp.mpf(left),mp.mpf(right)
    d=len(coeff)-1
    critical=[x for x in study.top_roots(d+1) if a<x<b]
    counts={}
    for order in range(d,0,-1):
        dc=pg.differentiated(coeff,order)
        fun=lambda x: study.f_derivative(x,order)-mp.polyval(list(reversed(dc)),x-a)
        cuts=[a]+critical+[b]
        roots=[x for x in critical if fun(x)==0]
        for lo,hi in zip(cuts,cuts[1:]):
            fl,fh=fun(lo),fun(hi)
            if fl*fh>=0: continue
            while hi-lo>tolerance:
                mid=(lo+hi)/2;fm=fun(mid)
                if fm==0:lo=hi=mid;break
                if fl*fm>0:lo,fl=mid,fm
                else:hi=mid
            roots.append((lo+hi)/2)
        critical=sorted(roots);counts[str(order)]=len(critical)
    points=[a]+critical+[b]
    errors=[study.gelu(x)-pg.poly(coeff,x-a) for x in points]
    return points,errors,counts


def alternating(points,errors):
    runs=[]
    for x,e in zip(points,errors):
        if not e:continue
        if runs and mp.sign(e)==mp.sign(runs[-1][1]):
            if abs(e)>abs(runs[-1][1]):runs[-1]=(x,e)
        else:runs.append((x,e))
    return runs


def fit(degree):
    h=hermite(mp.mpf(-4),mp.mpf(6));n=degree+2
    ref=[3*(1-mp.cos(mp.pi*i/(n-1))) for i in range(n)]
    history=[]
    for iteration in range(80):
        weights=[1/mp.fprod(ref[i]-ref[j] for j in range(n) if j!=i) for i in range(n)]
        values=[study.gelu(t-4)-pg.poly(h,t) for t in ref]
        level=mp.fsum(w*v for w,v in zip(weights,values))/mp.fsum(w*(-1)**i for i,w in enumerate(weights))
        values=[v-level*(-1)**i for i,v in enumerate(values)]
        correction=list(mp.lu_solve(mp.matrix([[t**j for j in range(degree+1)] for t in ref[:-1]]),mp.matrix(values[:-1])))
        coeff=[v+(h[j] if j<4 else 0) for j,v in enumerate(correction)]
        points,errors,_=extrema(coeff,mp.mpf('1e-50'))
        upper=max(map(abs,errors))
        candidates=sorted(set(points+[t-4 for t in ref]))
        runs=alternating(candidates,[study.gelu(x)-pg.poly(coeff,x+4) for x in candidates])
        assert len(runs)>=n,(degree,iteration,len(runs))
        imax=max(range(len(runs)),key=lambda i:abs(runs[i][1]))
        options=[runs[i:i+n] for i in range(len(runs)-n+1) if i<=imax<i+n]
        selected=max(options,key=lambda r:min(abs(e) for _,e in r))
        lower=min(abs(e) for _,e in selected);gap=(upper-lower)/upper
        history.append(dict(iteration=iteration+1,upper=mp.nstr(upper,90),lower=mp.nstr(lower,90),relative_gap=mp.nstr(gap,40)))
        if gap<mp.mpf('1e-40'):
            return dict(hermite=study.strings(h),correction=study.strings(correction),merged=study.strings(coeff),history=history,
                        maximum_at_fit_precision=mp.nstr(upper,90))
        ref=[x+4 for x,_ in selected]
    raise RuntimeError(f'Whole-cell Remez degree {degree} did not converge')


def main(out,base,reuse_fits=None):
    out.mkdir(parents=True,exist_ok=False)
    for name,digest in json.loads((base/'artifact_hashes.json').read_text()).items():
        assert sha(base/name)==digest,name
    original=json.loads((base/'H1.json').read_text())
    inputs=original['inputs']
    assert len(inputs)==16384
    plan=dict(created_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),kind='single_cell_proof_extension',
        order=ORDER,scope=[-4,2],interval=6,cells=1,degrees=list(range(3,11)),
        input_count=len(inputs),input_source=str(base),source_case_sha256=sha(base/'H1.json'),
        prior_aggregate_hashes_sha256=sha(base/'artifact_hashes.json'),
        primary_metrics=['proving_seconds','peak_proving_resident_bytes'],input_scale=S,coefficient_and_output_scale=C,
        fit_digits=110,audit_digits=140,relative_alternation_gap='1e-35',endpoint_constraints_on_compensation=False,
        fit='whole [-4,2] residual exact erf GELU minus one endpoint cubic Hermite; merge into degree d',
        evaluation='exact integer numerator then one final floor, same as original six cases',
        wide_integer_check='degrees 9/10: field equation plus bounded modulo 2^48 Horner, |integer difference| < field_modulus*2^48',
        reused_frozen_fits=str(reuse_fits) if reuse_fits else None,
        threads=4,warmups=1,timed_repeats=3,memory='same process RSS sampled every 5 ms during proof generation',
        old_results='preserved unchanged; add new measurements; no full-model PPL or error-overview changes')
    save(out/'plan.json',plan);(out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
    (out/'source').mkdir();(out/'fits').mkdir();(out/'checks').mkdir()
    for name in ['prepare_single_cell_proof.py','prepare_proof_benchmark.py','degree_error_table.py','polynomial_gelu.py']:
        shutil.copy2(Path(__file__).parent/name,out/'source'/name)
    shutil.copy2(base/'selected_inputs.npz',out/'selected_inputs.npz')
    shutil.copy2(base/'input_manifest.json',out/'input_manifest.json')
    fit_results={}
    with mp.workdps(110):
        for degree in range(3,11):
            if reuse_fits:
                name=f'degree{degree}.json'
                assert sha(reuse_fits/'fits'/name)==json.loads((reuse_fits/'coefficient_freeze.json').read_text())[name]
                result=json.loads((reuse_fits/'fits'/name).read_text())
                shutil.copy2(reuse_fits/'fits'/name,out/'fits'/name)
            else:
                print(f'Fitting one [-4,2] cell: degree {degree}',flush=True)
                result=fit(degree);save(out/'fits'/f'degree{degree}.json',result)
            fit_results[degree]=result
    save(out/'coefficient_freeze.json',{p.name:sha(p) for p in sorted((out/'fits').glob('*.json'))})
    checks=[]
    with mp.workdps(140):
        study.top_roots.cache_clear()
        for name in ORDER:
            degree=3 if name=='H6' else int(name[3:])
            if name=='H6': coeff=hermite(mp.mpf(-4),mp.mpf(6))
            else:coeff=list(map(mp.mpf,fit_results[degree]['merged']))
            points,errors,counts=extrema(coeff,mp.mpf('1e-75'))
            maximum=max(map(abs,errors))
            if name!='H6':
                runs=alternating(points,errors);assert len(runs)>=degree+2
                lower=max(min(abs(e) for _,e in runs[j:j+degree+2]) for j in range(len(runs)-degree-1))
                gap=(maximum-lower)/maximum;assert gap<mp.mpf('1e-35')
                assert abs(maximum/mp.mpf(fit_results[degree]['maximum_at_fit_precision'])-1)<mp.mpf('1e-65')
                h=list(map(mp.mpf,fit_results[degree]['hermite']));c=list(map(mp.mpf,fit_results[degree]['correction']))
                assert max(abs(coeff[k]-c[k]-(h[k] if k<4 else 0)) for k in range(degree+1))<mp.mpf('1e-100')
            else:
                gap=None
                for t in [mp.mpf(0),mp.mpf(6)]:
                    assert abs(pg.poly(coeff,t)-study.gelu(t-4))<mp.mpf('1e-125')
                    assert abs(pg.poly(coeff,t,1)-study.f_derivative(t-4,1))<mp.mpf('1e-125')
            quantized=[int(mp.nint(c*C)) for c in coeff]
            assert all(-(1<<63)<c<(1<<63) for c in quantized)
            outputs=[integer_eval(q,6*S,[quantized])[2] for q in inputs]
            boundary=[-4*S,-4*S+1,-3*S,-2*S,-S,0,S,2*S-1,2*S]
            boundary_outputs=[integer_eval(q,6*S,[quantized])[2] for q in boundary]
            numerator_bound=sum(abs(c)*(6*S)**k*S**(degree-k) for k,c in enumerate(quantized))
            bound=numerator_bound+((1<<47)+1)*S**degree
            uniqueness_modulus=MODULUS*((1<<48) if degree>=9 else 1)
            assert bound<uniqueness_modulus,(name,bound.bit_length())
            rounding_bound=(mp.fsum(mp.mpf(6)**k for k in range(degree+1))/2+1)/C
            max_sampled_rounding=mp.mpf(0)
            for q in boundary+inputs[:128]:
                j,t,y,r=integer_eval(q,6*S,[quantized])
                value=mp.fsum(mp.mpf(c)*(mp.mpf(t)/S)**k for k,c in enumerate(quantized))
                assert y==int(mp.floor(value))
                error=abs(mp.mpf(y)/C-pg.poly(coeff,mp.mpf(t)/S))
                assert error<=rounding_bound
                max_sampled_rounding=max(max_sampled_rounding,error)
            validation=dict(id=name,passed=True,degree=degree,extrema=[mp.nstr(x,90) for x in points],
                errors=[mp.nstr(e,90) for e in errors],maximum_absolute_error=mp.nstr(maximum,90),
                relative_alternation_gap=mp.nstr(gap,40) if gap is not None else None,derivative_root_counts=counts,
                integer_difference_bound=str(bound),uniqueness_modulus=str(uniqueness_modulus),no_wrap=True,
                rounding_bound=mp.nstr(rounding_bound,60),max_sampled_fixed_vs_ideal=mp.nstr(max_sampled_rounding,60),
                independent_precision_check=True,numerical_not_interval_certificate=True)
            save(out/'checks'/f'{name}.json',validation);checks.append(validation)
            save(out/f'{name}.json',dict(id=name,interval=6,degree=degree,cells=1,input_scale=S,coefficient_scale=C,
                width_units=6*S,coefficients=[quantized],ideal_coefficients=[study.strings(coeff)],
                inputs=inputs,expected_outputs=outputs,boundary_inputs=boundary,boundary_outputs=boundary_outputs))
            print(f'{name}: whole-cell coefficients and integer bounds validated',flush=True)
    save(out/'preparation_validation.json',dict(all_passed=True,cases=checks))
    save(out/'input_freeze.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    p.add_argument('--base',type=Path,default=ROOT/'output/gelu-hermite-remez-proof-benchmark-2026-11-02')
    p.add_argument('--reuse-fits',type=Path)
    a=p.parse_args();main(a.output.resolve(),a.base.resolve(),a.reuse_fits.resolve() if a.reuse_fits else None)
