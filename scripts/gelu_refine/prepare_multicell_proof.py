"""Freeze width-three/two proof cases using previously verified curve fits."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import mpmath as mp
import degree_error_table as study
import polynomial_gelu as pg
from prepare_proof_benchmark import hermite,integer_eval,S,C
from prepare_single_cell_proof import extrema,alternating,MODULUS
from run_proof_benchmark import ROOT,sha,save

SOURCES={3:'gelu-two-cell-minus4-plus2-remez-2026-11-02',2:'gelu-three-cell-minus4-plus2-remez-2026-11-02'}
ORDER=[name for h in [3,2] for name in [f'H{h}']+[f'H{h}R{d}' for d in range(3,11)]]


def main(out,base):
    out.mkdir(parents=True,exist_ok=False)
    for name,digest in json.loads((base/'artifact_hashes.json').read_text()).items():assert sha(base/name)==digest,name
    inputs=json.loads((base/'H1.json').read_text())['inputs'];assert len(inputs)==16384
    provenance={}
    for width,relative in SOURCES.items():
        folder=ROOT/'output'/relative
        assert json.loads((folder/'validation.json').read_text())['all_passed']
        for name,digest in json.loads((folder/'artifact_hashes.json').read_text()).items():assert sha(folder/name)==digest,name
        provenance[str(width)]=dict(path=str(folder),artifact_hashes_sha256=sha(folder/'artifact_hashes.json'),
            cell_coefficients_sha256={f'cell_{j:02}':sha(folder/f'cell_{j:02}/coefficients.json') for j in range(6//width)})
    plan=dict(created_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),kind='multicell_proof_extension',
        order=ORDER,scope=[-4,2],intervals=[3,2],boundaries={'3':[-4,-1,2],'2':[-4,-2,0,2]},
        input_count=len(inputs),input_source=str(base),source_case_sha256=sha(base/'H1.json'),
        prior_aggregate_hashes_sha256=sha(base/'artifact_hashes.json'),coefficient_sources=provenance,
        coefficient_conversion='source u=(x-left)/h -> t=x-left, coefficient[k] divided by h^k; no refitting',
        primary_metrics=['proving_seconds','peak_proving_resident_bytes'],input_scale=S,coefficient_and_output_scale=C,
        evaluation='same exact integer numerator and one final floor as all earlier rows',
        audit_digits=140,relative_alternation_gap='1e-35',threads=4,warmups=1,timed_repeats=3,
        wide_integer_check='degrees 9/10 keep bounded modulo 2^48 chain and integer uniqueness bound',
        memory='same process RSS sampled every 5 ms only during proof generation',
        model_ppl=False,old_results='preserve previous 15 result rows and raw proofs')
    save(out/'plan.json',plan);(out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
    (out/'source').mkdir();(out/'checks').mkdir();(out/'source_coefficients').mkdir()
    for name in ['prepare_multicell_proof.py','prepare_single_cell_proof.py','prepare_proof_benchmark.py','degree_error_table.py','polynomial_gelu.py']:
        shutil.copy2(Path(__file__).parent/name,out/'source'/name)
    for name in ['selected_inputs.npz','input_manifest.json']:shutil.copy2(base/name,out/name)
    validations=[]
    with mp.workdps(140):
        study.top_roots.cache_clear()
        for width in [3,2]:
            source=ROOT/'output'/SOURCES[width]
            cell_data=[]
            for j in range(6//width):
                f=source/f'cell_{j:02}/coefficients.json'
                shutil.copy2(f,out/'source_coefficients'/f'h{width}_cell{j}.json')
                cell_data.append(json.loads(f.read_text()))
            for degree,baseline in [(3,True)]+[(d,False) for d in range(3,11)]:
                name=f'H{width}'+('' if baseline else f'R{degree}')
                table=[];ideal=[];cell_checks=[]
                for j,data in enumerate(cell_data):
                    a=mp.mpf(-4+j*width);b=a+width
                    row=data['baseline'] if baseline else next(r for r in data['compensated'] if r['degree']==degree)
                    normalized=list(map(mp.mpf,row['merged']))
                    physical=[v/mp.mpf(width)**k for k,v in enumerate(normalized)]
                    if baseline:
                        exact=hermite(a,mp.mpf(width))
                        assert max(abs(x-y) for x,y in zip(physical,exact))<mp.mpf('1e-100')
                        physical=exact
                    for fraction in [mp.mpf(0),mp.mpf('.17'),mp.mpf('.5'),mp.mpf('.83'),mp.mpf(1)]:
                        assert abs(pg.poly(physical,fraction*width)-pg.poly(normalized,fraction))<mp.mpf('1e-100')
                        assert abs(pg.poly(physical,fraction*width,1)-pg.poly(normalized,fraction,1)/width)<mp.mpf('1e-100')
                    points,errors,counts=extrema(physical,mp.mpf('1e-75'),a,b)
                    maximum=max(map(abs,errors))
                    check_name='hermite' if baseline else f'degree{degree:02}'
                    prior=json.loads((source/f'cell_{j:02}/checks/{check_name}.json').read_text())
                    assert abs(maximum/mp.mpf(prior['maximum_absolute_error'])-1)<mp.mpf('1e-65')
                    if not baseline:
                        runs=alternating(points,errors);assert len(runs)>=degree+2
                        lower=max(min(abs(e) for _,e in runs[k:k+degree+2]) for k in range(len(runs)-degree-1))
                        gap=(maximum-lower)/maximum;assert gap<mp.mpf('1e-35')
                    else:
                        gap=None
                        for t in [mp.mpf(0),mp.mpf(width)]:
                            assert abs(pg.poly(physical,t)-study.gelu(a+t))<mp.mpf('1e-125')
                            assert abs(pg.poly(physical,t,1)-study.f_derivative(a+t,1))<mp.mpf('1e-125')
                    q=[int(mp.nint(v*C)) for v in physical]
                    assert all(-(1<<63)<v<(1<<63) for v in q)
                    bound=sum(abs(v)*(width*S)**k*S**(degree-k) for k,v in enumerate(q))+((1<<47)+1)*S**degree
                    uniqueness=MODULUS*((1<<48) if degree>=9 else 1);assert bound<uniqueness
                    cell_checks.append(dict(left=int(a),right=int(b),maximum_absolute_error=mp.nstr(maximum,90),
                        relative_alternation_gap=mp.nstr(gap,40) if gap is not None else None,
                        normalized_to_physical_values_and_derivatives_agree=True,previous_maximum_agrees=True,
                        integer_difference_bound=str(bound),uniqueness_modulus=str(uniqueness),no_wrap=True,
                        derivative_root_counts=counts))
                    table.append(q);ideal.append(study.strings(physical))
                boundary=sorted({q for node in range(-4*S,2*S+1,width*S) for q in [node-1,node,node+1] if -4*S<=q<=2*S})
                outputs=[integer_eval(q,width*S,table)[2] for q in inputs]
                boundary_outputs=[integer_eval(q,width*S,table)[2] for q in boundary]
                bound=(mp.fsum(mp.mpf(width)**k for k in range(degree+1))/2+1)/C
                observed=mp.mpf(0)
                for q in boundary+inputs[:128]:
                    j,t,y,r=integer_eval(q,width*S,table)
                    unrounded=mp.fsum(mp.mpf(v)*(mp.mpf(t)/S)**k for k,v in enumerate(table[j]))
                    assert y==int(mp.floor(unrounded))
                    error=abs(mp.mpf(y)/C-pg.poly(list(map(mp.mpf,ideal[j])),mp.mpf(t)/S))
                    assert error<=bound;observed=max(observed,error)
                validation=dict(id=name,passed=True,interval=width,cells=cell_checks,baseline=baseline,
                    rounding_bound=mp.nstr(bound,60),sampled_fixed_vs_ideal_max=mp.nstr(observed,60),
                    boundary_cases=len(boundary),all_cells_preserved=True)
                save(out/'checks'/f'{name}.json',validation);validations.append(validation)
                save(out/f'{name}.json',dict(id=name,interval=width,degree=degree,cells=6//width,input_scale=S,
                    coefficient_scale=C,width_units=width*S,coefficients=table,ideal_coefficients=ideal,
                    inputs=inputs,expected_outputs=outputs,boundary_inputs=boundary,boundary_outputs=boundary_outputs))
                print(f'{name}: {6//width} cells, all coefficient conversions, extrema and integer bounds passed',flush=True)
    save(out/'preparation_validation.json',dict(all_passed=True,cases=validations,cell_checks=45,no_refitting=True))
    save(out/'input_freeze.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    p.add_argument('--base',type=Path,default=ROOT/'output/gelu-hermite-remez-proof-benchmark-2026-11-02')
    a=p.parse_args();main(a.output.resolve(),a.base.resolve())
