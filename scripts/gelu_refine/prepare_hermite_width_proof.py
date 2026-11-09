"""Prepare three cubic-Hermite proof cases; never run a proof or model.

Each coefficient is rounded to nearest-even at C=2^40. The relation is
N=sum(a[k]*T**k*S**(3-k))=Y*S**3+R; only the final output is floored.
H05/H025 preserve the archived case values; H0125 is generated at 110 digits.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import mpmath as mp
import numpy as np

from prepare_phi_pair_proof import S, C, MODULUS, sha, save, gelu, dgelu, hermite, evaluate

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'output/gelu-hermite-remez-proof-benchmark-2026-11-02'
OUT=ROOT/'output/gelu-hermite-width-proof-2026-11-03'
FEASIBILITY=ROOT/'output/gelu-phi-linear-feasibility-2026-11-02/accuracy'
SETTINGS=[('H05',2),('H025',4),('H0125',8)]
ORDERS=[['H05','H025','H0125'],['H025','H0125','H05'],['H0125','H05','H025'],
        ['H05','H0125','H025'],['H0125','H025','H05'],['H025','H05','H0125']]


def metrics(errors):
    return dict(max_abs=mp.nstr(max(map(abs,errors)),70),
                mean_abs=mp.nstr(mp.fsum(map(abs,errors))/len(errors),70),
                signed_mean=mp.nstr(mp.fsum(errors)/len(errors),70))


def main(out,base):
    assert not out.exists(), f'Output must be new: {out}'
    source_manifest=json.loads((base/'artifact_hashes.json').read_text())
    source_freeze=json.loads((base/'input_freeze.json').read_text())
    needed=['H05.json','H025.json','selected_inputs.npz','input_manifest.json','params/k15.bin']
    sources={}
    for name in needed:
        sources[name]=sha(base/name)
        assert source_manifest[name]==sources[name],name
        if name in source_freeze:assert source_freeze[name]==sources[name],name
    originals={name:json.loads((base/f'{name}.json').read_text()) for name in ['H05','H025']}
    inputs=originals['H05']['inputs']
    assert len(inputs)==16384 and originals['H025']['inputs']==inputs
    z=np.load(base/'selected_inputs.npz')
    assert z['quantized'].tolist()==inputs==np.rint(z['raw']*S).astype(np.int64).tolist()
    assert all(-4*S<=q<=2*S for q in inputs)
    assert json.loads((base/'input_manifest.json').read_text())['selected_sha256']==sources['selected_inputs.npz']
    accuracy_manifest=json.loads((FEASIBILITY/'final_manifest.json').read_text())
    accuracy_names=['uniform_results.json','existing_and_integer_audit.json','validation.json']
    for name in accuracy_names:assert sha(FEASIBILITY/name)==accuracy_manifest[name],name
    assert json.loads((FEASIBILITY/'existing_and_integer_audit.json').read_text())['all_passed']
    assert json.loads((FEASIBILITY/'validation.json').read_text())['high_precision_checks_passed']
    prior=json.loads((FEASIBILITY/'uniform_results.json').read_text())
    curve_rows=[];references=[]
    for name,denom in SETTINGS:
        row=next(r for r in prior if r['scope']==[-4.,2.] and r['method']=='hermite3' and r['width']==1/denom)
        assert row['cells']==6*denom
        curve_rows.append(dict(id=name,scope=[-4,2],cells=row['cells'],max_abs=row['max_abs'],mean_abs=row['mean_abs'],
                               raw_coefficient_bytes=6*denom*4*8,source_method='hermite3',source_width=1/denom))
        references.append(row)

    # The plan and every source fingerprint are saved before calculating outputs.
    out.mkdir(parents=True,exist_ok=False)
    rounds=[dict(round=i,order=order) for i,order in enumerate(ORDERS,1)]
    plan=dict(created_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),kind='hermite_three_width_proof',
        scope=[-4,2],order=[name for name,_ in SETTINGS],input_count=len(inputs),input_source=str(base),
        source_hashes=sources,source_artifact_hashes_sha256=sha(base/'artifact_hashes.json'),
        source_input_freeze_sha256=sha(base/'input_freeze.json'),
        cases=[dict(id=name,cells=6*denom,interval=1/denom,degree=3,formula_kind='hermite3',phi_factored=False,
                    source_case_sha256=sources.get(f'{name}.json')) for name,denom in SETTINGS],
        coefficient_format='[a0,a1,a2,a3] in t=x-left',coefficient_digits=110,
        input_scale=S,coefficient_and_output_scale=C,
        rounding='nearest ties to even inputs/coefficients; one final floor for output',
        evaluation='N=sum(a[k]*T^k*S^(3-k)); Y=floor(N/S^3), no intermediate rounding',
        selection='Internal boundary chooses right cell; x=2 uses final cell right endpoint',
        range_check='All methods require direct integer short top-byte lookup; historical scaled-only constraint forbidden',
        rounds=rounds,permutation_count=6,processes_per_case=6,fresh_process_per_round_and_case=True,
        warmups_per_process=1,timed_repeats_per_process=1,total_expected_warmup_proofs=18,
        total_expected_formal_proofs=18,total_expected_proofs=36,threads=4,k=15,
        shared_parameters_sha256=sources['params/k15.bin'],
        primary_metrics=['proving_seconds','peak_proving_resident_bytes'],
        backend='PSE Halo2 v0.3.0 BN254 KZG SHPLONK; shared archived parameters',
        proving_time='create_proof through transcript.finalize; excludes witness construction, setup, keygen, writes, verification',
        memory='Absolute process RSS sampled during proving; includes resident keys, parameters and witnesses; not raw table bytes',
        prior_accuracy_source=str(FEASIBILITY),prior_accuracy_sha256=sha(FEASIBILITY/'uniform_results.json'),
        prior_accuracy_manifest_sha256=sha(FEASIBILITY/'final_manifest.json'),
        preparation_script_sha256=sha(__file__),helper_script_sha256=sha(Path(__file__).with_name('prepare_phi_pair_proof.py')),
        no_new_model_ppl=True,no_old_data_overwrite=True)
    save(out/'plan.json',plan);(out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
    for directory in ['source','checks','params']:(out/directory).mkdir()
    for path in [Path(__file__),Path(__file__).with_name('prepare_phi_pair_proof.py')]:shutil.copy2(path,out/'source'/path.name)
    for name in originals:shutil.copy2(base/f'{name}.json',out/'source'/f'{name}.original.json')
    shutil.copy2(base/'artifact_hashes.json',out/'source/original_artifact_hashes.json')
    shutil.copy2(base/'input_freeze.json',out/'source/original_input_freeze.json')
    for name in ['selected_inputs.npz','input_manifest.json','params/k15.bin']:
        shutil.copy2(base/name,out/name);assert sha(out/name)==sources[name]
    save(out/'source/source_fingerprints.json',sources)
    for name in accuracy_names+['final_manifest.json']:shutil.copy2(FEASIBILITY/name,out/'source'/f'accuracy_{name}')
    save(out/'source/accuracy_source_hashes.json',{name:sha(FEASIBILITY/name) for name in accuracy_names+['final_manifest.json']})
    save(out/'accuracy_reference.json',dict(source=str(FEASIBILITY/'uniform_results.json'),
        source_sha256=sha(FEASIBILITY/'uniform_results.json'),cases=references,
        limitations='Manifest-verified preliminary numerical extrema/integration; not rigorous interval certification'))
    save(out/'curve_accuracy.json',dict(scope=[-4,2],cases=curve_rows,source_sha256=sha(FEASIBILITY/'uniform_results.json'),
        source_manifest_sha256=sha(FEASIBILITY/'final_manifest.json'),
        method='Reuse manifest-verified numerical extrema and integral(abs(error))/6; no new curve fitting'))

    cases=[];checks=[];sample_errors={}
    with mp.workdps(110):
        exact_quant=[gelu(mp.mpf(q)/S) for q in inputs]
        exact_raw=[gelu(mp.mpf(float(x))) for x in z['raw']]
        for name,denom in SETTINGS:
            width=mp.mpf(1)/denom;wu=S//denom;cells=6*denom
            ideal=[hermite(mp.mpf(-4)+j*width,width) for j in range(cells)]
            endpoints=[(gelu(mp.mpf(-4)+j*width),gelu(mp.mpf(-4)+(j+1)*width),
                        dgelu(mp.mpf(-4)+j*width),dgelu(mp.mpf(-4)+(j+1)*width)) for j in range(cells)]
            coefficients=[[int(mp.nint(C*v)) for v in row] for row in ideal]
            assert all(-(1<<63)<=v<(1<<63) for row in coefficients for v in row)
            if name in originals:
                case={**originals[name], 'formula_kind':'hermite3','phi_factored':False}
                assert case['id']==name and case['degree']==3 and case['cells']==cells
                assert case['input_scale']==S and case['coefficient_scale']==C and case['width_units']==wu
                assert case['interval']==1/denom and case['coefficients']==coefficients
                assert {k:v for k,v in case.items() if k not in ['formula_kind','phi_factored']}==originals[name]
            else:
                case=dict(id=name,interval=1/denom,degree=3,cells=cells,input_scale=S,coefficient_scale=C,
                          width_units=wu,formula_kind='hermite3',phi_factored=False,coefficients=coefficients,
                          ideal_coefficients=[[mp.nstr(v,110) for v in row] for row in ideal],inputs=inputs)
                case['expected_outputs']=[evaluate(q,case)[2] for q in inputs]
                case['boundary_inputs']=sorted({q for q0 in range(-4*S,2*S+1,wu) for q in [q0-1,q0,q0+1] if -4*S<=q<=2*S})
                case['boundary_outputs']=[evaluate(q,case)[2] for q in case['boundary_inputs']]
            expected_boundaries=sorted({q for q0 in range(-4*S,2*S+1,wu) for q in [q0-1,q0,q0+1] if -4*S<=q<=2*S})
            assert case['boundary_inputs']==expected_boundaries
            # Full-domain conservative bounds include any allowed signed Y and remainder.
            bounds=[]
            for j,row in enumerate(coefficients):
                nbound=sum(abs(v)*wu**k*S**(3-k) for k,v in enumerate(row))
                equation_bound=nbound+(1<<47)*S**3+S**3-1
                ybound=(nbound+S**3-1)//S**3
                assert equation_bound<MODULUS and ybound<(1<<47)
                bounds.append(dict(cell=j,numerator_absolute_bound=str(nbound),integer_equation_difference_bound=str(equation_bound),
                                   output_absolute_bound=str(ybound),signed_output_range_valid=True,no_modular_wrap=True))
            quant_errors=[];raw_errors=[];fixed_vs_ideal=[]
            allq=inputs+case['boundary_inputs'];answers=case['expected_outputs']+case['boundary_outputs']
            for i,(q,expected) in enumerate(zip(allq,answers)):
                j,t,y,r,numerator=evaluate(q,case)
                assert y==expected
                tm=mp.mpf(t)/S
                direct_unscaled=mp.fsum(mp.mpf(v)*tm**k for k,v in enumerate(coefficients[j]))
                assert direct_unscaled==mp.mpf(numerator)/S**3 and int(mp.floor(direct_unscaled))==y
                direct_ideal=mp.fsum(v*tm**k for k,v in enumerate(ideal[j]))
                # Independent endpoint-basis formula, rather than the power-basis coefficients.
                u=tm/width
                f0,f1,d0,d1=endpoints[j]
                endpoint_basis=(2*u**3-3*u**2+1)*f0+(u**3-2*u**2+u)*width*d0+(-2*u**3+3*u**2)*f1+(u**3-u**2)*width*d1
                assert abs(direct_ideal-endpoint_basis)<mp.mpf('1e-100')
                saved_ideal=mp.fsum(mp.mpf(v)*tm**k for k,v in enumerate(case['ideal_coefficients'][j]))
                assert abs(saved_ideal-direct_ideal)<mp.mpf('1e-70')
                fixed_vs_ideal.append(abs(mp.mpf(y)/C-direct_ideal))
                if i<len(inputs):
                    quant_errors.append(mp.mpf(y)/C-exact_quant[i]);raw_errors.append(mp.mpf(y)/C-exact_raw[i])
            bound_detail=dict(cells=bounds,max_integer_equation_difference_bound=str(max(int(v['integer_equation_difference_bound']) for v in bounds)),
                assumptions=dict(X=[-4*S,2*S],T=[0,wu],Y=[-(1<<47),(1<<47)-1],R=[0,S**3-1]),
                field_modulus=str(MODULUS),signed_output_range_valid=True,no_modular_wrap=True)
            check=dict(id=name,passed=True,raw_coefficient_bytes=cells*4*8,coefficient_digits=110,all_16384_outputs_checked=True,
                boundary_points=len(case['boundary_inputs']),high_precision_formula_checks=len(allq),
                independent_endpoint_basis_checked=True,integer_quotient_remainder_checked=True,integer_bound=bound_detail,
                fixed_vs_ideal_max=mp.nstr(max(fixed_vs_ideal),70),real_input_error_at_quantized_input=metrics(quant_errors),
                real_input_error_at_raw_input=metrics(raw_errors),source_case_unchanged_except_formula_metadata=name in originals,
                original_source_sha256=sources.get(f'{name}.json'),coefficient_order='[a0,a1,a2,a3]')
            save(out/f'{name}.json',case);save(out/'checks'/f'{name}.json',check)
            cases.append(case);checks.append(check)
            sample_errors[f'{name}_error_at_quantized_input']=np.array(list(map(float,quant_errors)))
            sample_errors[f'{name}_error_at_raw_input']=np.array(list(map(float,raw_errors)))
            print(f'{name}: {cells} cells, {len(inputs)} samples + {len(case["boundary_inputs"])} boundaries passed.',flush=True)
    np.savez(out/'fixed_sample_errors.npz',**sample_errors)
    save(out/'coefficient_fingerprints.json',{c['id']:dict(case_sha256=sha(out/f'{c["id"]}.json'),
        coefficients_sha256=hashlib.sha256(json.dumps(c['coefficients'],separators=(',',':')).encode()).hexdigest(),
        ideal_coefficients_sha256=hashlib.sha256(json.dumps(c['ideal_coefficients'],separators=(',',':')).encode()).hexdigest()) for c in cases})
    save(out/'preparation_validation.json',dict(all_passed=True,cases=checks,input_count=len(inputs),all_case_inputs_identical=True,
        same_original_parameters=True,curve_reference_hash_verified=True,original_H05_H025_only_added_metadata=['formula_kind','phi_factored'],
        new_proofs_run=False,new_model_inference=False))
    save(out/'input_freeze.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()})
    print(f'Ready: {out}; no proof or model inference has been run.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,nargs='?',default=OUT)
    parser.add_argument('--base',type=Path,default=BASE)
    args=parser.parse_args();main(args.output.resolve(),args.base.resolve())
