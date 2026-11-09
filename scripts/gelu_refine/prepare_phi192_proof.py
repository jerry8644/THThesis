"""Freeze an authorized H05/PL192 paired proof comparison, without running proofs.

H05 is copied byte-for-byte semantically except two explicit formula metadata keys.
PL192 stores [B=round(C*Phi(left)), A=round(C*secant_slope)] in each row.
Its integer relation is N=X*(B*S+A*T)=Y*S**2+R, 0<=R<S**2.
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

ROOT = Path(__file__).resolve().parents[2]
S, C = 1 << 24, 1 << 40
MODULUS = 21888242871839275222246405745257275088548364400416034343698204186575808495617
DEFAULT_BASE = ROOT / 'output/gelu-hermite-remez-proof-benchmark-2026-11-02'
DEFAULT_OUT = ROOT / 'output/gelu-phi192-hermite-proof-2026-11-03'
FEASIBILITY = ROOT / 'output/gelu-phi-linear-feasibility-2026-11-02/accuracy'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def phi_cdf(x):
    return mp.erfc(-x / mp.sqrt(2)) / 2


def gelu(x):
    return x * phi_cdf(x)


def dgelu(x):
    return phi_cdf(x) + x * mp.exp(-x*x/2) / mp.sqrt(2*mp.pi)


def hermite(left, width):
    f0, f1 = gelu(left), gelu(left+width)
    d0, d1 = dgelu(left), dgelu(left+width)
    return [f0,d0,3*(f1-f0)/width**2-(2*d0+d1)/width,
            2*(f0-f1)/width**3+(d0+d1)/width**2]


def evaluate(q, case):
    width = case['width_units']
    assert -4*S <= q <= 2*S
    j = min((q+4*S)//width,case['cells']-1)
    t = q+4*S-j*width
    assert 0 <= j < case['cells'] and 0 <= t <= width
    row = case['coefficients'][j]
    if case['formula_kind'] == 'phi_linear_times_x':
        assert case['degree']==2 and len(row)==2 and case['phi_factored']
        B,A=row
        numerator=q*(B*S+A*t)
    else:
        assert case['formula_kind']=='hermite3' and len(row)==4 and not case['phi_factored']
        numerator=sum(v*t**k*S**(3-k) for k,v in enumerate(row))
    denominator=S**case['degree']
    y,r=divmod(numerator,denominator)
    assert -(1<<47)<=y<(1<<47)
    assert numerator==y*denominator+r and 0<=r<denominator
    return j,t,y,r,numerator


def main(out, base):
    # Concurrent Rust preparation may have created only these build logs.
    # They are execution artifacts, not prepared-input artifacts; never replace them.
    existing_build_logs=[]
    if out.exists():
        existing_build_logs=sorted(p.name for p in out.iterdir())
        assert set(existing_build_logs)<=set(['build_initial.log','build_final.log']), f'Output contains existing data: {out}'
        assert all((out/name).is_file() for name in existing_build_logs)
    artifact_hashes=json.loads((base/'artifact_hashes.json').read_text())
    original_freeze=json.loads((base/'input_freeze.json').read_text())
    needed=['H05.json','selected_inputs.npz','input_manifest.json','params/k15.bin']
    sources={}
    for name in needed:
        digest=sha(base/name)
        assert artifact_hashes[name]==digest,name
        if name in original_freeze:assert original_freeze[name]==digest,name
        sources[name]=digest
    original=json.loads((base/'H05.json').read_text())
    inputs=original['inputs']
    assert len(inputs)==16384 and original['degree']==3 and original['cells']==12
    assert original['input_scale']==S and original['coefficient_scale']==C
    assert original['width_units']==S//2 and original['interval']==.5
    z=np.load(base/'selected_inputs.npz')
    assert inputs==z['quantized'].tolist()
    assert np.rint(z['raw']*S).astype(np.int64).tolist()==inputs
    assert json.loads((base/'input_manifest.json').read_text())['selected_sha256']==sources['selected_inputs.npz']
    accuracy_manifest=json.loads((FEASIBILITY/'final_manifest.json').read_text())
    for name in ['uniform_results.json','existing_and_integer_audit.json','validation.json']:
        assert sha(FEASIBILITY/name)==accuracy_manifest[name],name
    prior=json.loads((FEASIBILITY/'uniform_results.json').read_text())
    old_checks=json.loads((FEASIBILITY/'existing_and_integer_audit.json').read_text())
    assert old_checks['all_passed'] and old_checks['source_input_sha256']==sources['selected_inputs.npz']
    assert json.loads((FEASIBILITY/'validation.json').read_text())['high_precision_checks_passed']

    out.mkdir(parents=True,exist_ok=bool(existing_build_logs))
    rounds=[dict(round=i,order=['H05','PL192'] if i%2 else ['PL192','H05']) for i in range(1,7)]
    plan=dict(created_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),kind='phi_linear_paired_proof',
        preserved_preexisting_build_logs={name:sha(out/name) for name in existing_build_logs},
        scope=[-4,2],order=['H05','PL192'],input_count=len(inputs),input_source=str(base),
        source_hashes=sources,source_artifact_hashes_sha256=sha(base/'artifact_hashes.json'),
        source_input_freeze_sha256=sha(base/'input_freeze.json'),
        prior_accuracy_source=str(FEASIBILITY),prior_accuracy_sha256=sha(FEASIBILITY/'uniform_results.json'),
        baseline=dict(id='H05',formula_kind='hermite3',phi_factored=False,cells=12,interval=.5,degree=3,
                      coefficient_format='[a0,a1,a2,a3], t=x-left',source_case_sha256=sources['H05.json']),
        candidate=dict(id='PL192',formula_kind='phi_linear_times_x',phi_factored=True,cells=192,interval=.03125,degree=2,
                       coefficient_format='[B=round(C Phi(left)), A=round(C (Phi(right)-Phi(left))/h)]',
                       evaluation='X*(B*S+A*T), T=X-left*S; one final floor by S^2; no intermediate rounding'),
        input_scale=S,coefficient_and_output_scale=C,coefficient_digits=110,
        rounding='nearest ties to even inputs/coefficients; one final floor for output',
        baseline_range_check='H05 must use repaired direct short top-byte lookup, not historical scaled-only constraint',
        selection='Same 16,384 existing GPT-2 inputs; internal boundary picks right cell; x=2 uses final right endpoint',
        primary_metrics=['proving_seconds','peak_proving_resident_bytes'],
        rounds=rounds,paired_rounds=rounds,paired_round_count=6,processes_per_case=6,
        fresh_process_per_round_and_case=True,warmups_per_process=1,timed_repeats_per_process=1,
        total_expected_warmup_proofs=12,total_expected_formal_proofs=12,
        threads=4,k=15,shared_parameters_sha256=sources['params/k15.bin'],
        backend='PSE Halo2 v0.3.0 BN254 KZG SHPLONK; same existing parameter file',
        proving_time='create_proof through transcript.finalize; excludes witness construction, setup, keygen, writes, verification',
        memory='Absolute process RSS sampled during proving; includes resident keys, parameters and witnesses; not raw table bytes or proof size',
        no_new_model_ppl=True,no_old_data_overwrite=True,
        preparation_script_sha256=sha(__file__))
    save(out/'plan.json',plan)
    (out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
    (out/'source').mkdir();(out/'checks').mkdir();(out/'params').mkdir()
    shutil.copy2(__file__,out/'source'/Path(__file__).name)
    shutil.copy2(base/'H05.json',out/'source/H05.original.json')
    shutil.copy2(base/'artifact_hashes.json',out/'source/original_artifact_hashes.json')
    shutil.copy2(base/'input_freeze.json',out/'source/original_input_freeze.json')
    shutil.copy2(FEASIBILITY/'final_manifest.json',out/'source/accuracy_final_manifest.json')
    shutil.copy2(FEASIBILITY/'uniform_results.json',out/'source/accuracy_uniform_results.json')
    save(out/'source/accuracy_source_hashes.json',{name:sha(FEASIBILITY/name) for name in ['final_manifest.json','uniform_results.json','existing_and_integer_audit.json','validation.json']})
    for name in ['selected_inputs.npz','input_manifest.json']:
        shutil.copy2(base/name,out/name);assert sha(out/name)==sources[name]
    shutil.copy2(base/'params/k15.bin',out/'params/k15.bin')
    assert sha(out/'params/k15.bin')==sources['params/k15.bin']
    save(out/'source/source_fingerprints.json',sources)
    source_accuracy=[]
    for method,width in [('hermite3',.5),('phi_linear_times_x',.03125)]:
        row=next(r for r in prior if r['scope']==[-4.,2.] and r['method']==method and r['width']==width)
        source_accuracy.append(row)
    save(out/'accuracy_reference.json',dict(source=str(FEASIBILITY/'uniform_results.json'),
        source_sha256=sha(FEASIBILITY/'uniform_results.json'),cases=source_accuracy,
        limitations='Curve errors copied from preliminary numerical extrema/integration checks, not new model PPL or proof result'))

    save(out/'curve_accuracy.json',dict(scope=[-4,2],cases=[dict(id=name,scope=[-4,2],cells=row['cells'],max_abs=row['max_abs'],mean_abs=row['mean_abs'],raw_coefficient_bytes=row['raw_coefficients_64bit_bytes'],source_method=row['method'],source_width=row['width']) for name,row in zip(['H05','PL192'],source_accuracy)],source_sha256=sha(FEASIBILITY/'uniform_results.json'),source_manifest_sha256=sha(FEASIBILITY/'final_manifest.json'),method='Reuse manifest-verified preliminary numerical extrema and integration; not a rigorous interval certificate'))

    cases=[];checks=[];sample_errors={}
    with mp.workdps(110):
        h05={**original,'formula_kind':'hermite3','phi_factored':False}
        assert {k:v for k,v in h05.items() if k not in ['formula_kind','phi_factored']}==original
        for j,row in enumerate(h05['coefficients']):
            independent=[int(mp.nint(C*v)) for v in hermite(mp.mpf(-4)+mp.mpf(j)/2,mp.mpf(1)/2)]
            assert row==independent
            assert all(-(1<<63)<=v<(1<<63) for v in row)
        cases.append(h05)
        table=[];ideal=[];cell_bounds=[]
        for j in range(192):
            left=mp.mpf(-4)+mp.mpf(j)/32;right=left+mp.mpf(1)/32
            B=phi_cdf(left);A=(phi_cdf(right)-B)*32
            row=[int(mp.nint(C*B)),int(mp.nint(C*A))]
            assert all(-(1<<63)<=v<(1<<63) for v in row)
            for x in [left,right]:
                assert abs(B+A*(x-left)-phi_cdf(x))<mp.mpf('1e-100')
            table.append(row);ideal.append([mp.nstr(B,110),mp.nstr(A,110)])
            # Bound the full integer equality for EVERY allowed X,T,Y,R, not merely saved outputs.
            nbound=4*S*(abs(row[0])*S+abs(row[1])*(S//32))
            difference_bound=nbound+(1<<47)*S*S+(S*S-1)
            assert difference_bound<MODULUS
            assert (nbound+S*S-1)//(S*S)<(1<<47)
            cell_bounds.append(dict(cell=j,left=mp.nstr(left,30),right=mp.nstr(right,30),
                numerator_absolute_bound=str(nbound),integer_equation_difference_bound=str(difference_bound),
                output_absolute_bound=str((nbound+S*S-1)//(S*S)),signed_output_range_valid=True,
                field_modulus=str(MODULUS),no_modular_wrap=True))
        pl=dict(id='PL192',interval=.03125,degree=2,cells=192,input_scale=S,coefficient_scale=C,
                width_units=S//32,formula_kind='phi_linear_times_x',phi_factored=True,
                coefficients=table,ideal_coefficients=ideal,inputs=inputs)
        pl['expected_outputs']=[evaluate(q,pl)[2] for q in inputs]
        pl['boundary_inputs']=sorted({q for q0 in range(-4*S,2*S+1,S//32)
                                     for q in [q0-1,q0,q0+1] if -4*S<=q<=2*S})
        pl['boundary_outputs']=[evaluate(q,pl)[2] for q in pl['boundary_inputs']]
        cases.append(pl)

        # Cache exact erf reference only once for both cases. All 16,384 values checked.
        true_quant=[gelu(mp.mpf(q)/S) for q in inputs]
        true_raw=[gelu(mp.mpf(float(x))) for x in z['raw']]
        for case in cases:
            name=case['id'];merged_q=[];merged_raw=[];fixed_vs_ideal=[]
            allq=inputs+case['boundary_inputs']
            expected=case['expected_outputs']+case['boundary_outputs']
            for k,(q,y_expected) in enumerate(zip(allq,expected)):
                j,t,y,r,N=evaluate(q,case)
                assert y==y_expected
                x=mp.mpf(q)/S;tm=mp.mpf(t)/S
                if case['phi_factored']:
                    B,A=case['coefficients'][j]
                    direct_unscaled=x*(mp.mpf(B)+mp.mpf(A)*tm)
                    left=mp.mpf(-4)+mp.mpf(j)/32
                    Bi,Ai=map(mp.mpf,case['ideal_coefficients'][j])
                    direct_ideal=x*(Bi+Ai*tm)
                    geometric=x*(phi_cdf(left)+(phi_cdf(left+mp.mpf(1)/32)-phi_cdf(left))*32*tm)
                    assert abs(direct_ideal-geometric)<mp.mpf('1e-100')
                else:
                    direct_unscaled=mp.fsum(mp.mpf(v)*tm**kk for kk,v in enumerate(case['coefficients'][j]))
                    direct_ideal=mp.fsum(mp.mpf(v)*tm**kk for kk,v in enumerate(case['ideal_coefficients'][j]))
                assert y==int(mp.floor(direct_unscaled))
                assert mp.mpf(N)/S**case['degree']==direct_unscaled
                fixed_vs_ideal.append(abs(mp.mpf(y)/C-direct_ideal))
                if k<len(inputs):
                    merged_q.append(mp.mpf(y)/C-true_quant[k])
                    merged_raw.append(mp.mpf(y)/C-true_raw[k])
            if name=='H05':
                assert case['expected_outputs']==original['expected_outputs']
                nbound=max(sum(abs(v)*(S//2)**k*S**(3-k) for k,v in enumerate(row)) for row in case['coefficients'])
                bound=nbound+(1<<47)*S**3+(S**3-1)
                assert bound<MODULUS
                assert (nbound+S**3-1)//S**3<(1<<47)
                bound_detail=dict(integer_equation_difference_bound=str(bound),numerator_absolute_bound=str(nbound),
                    output_absolute_bound=str((nbound+S**3-1)//S**3),signed_output_range_valid=True,
                    assumptions=dict(X=[-4*S,2*S],T=[0,S//2],Y=[-(1<<47),(1<<47)-1],R=[0,S**3-1]),
                    field_modulus=str(MODULUS),no_modular_wrap=True)
            else:
                bound_detail=dict(cells=cell_bounds,max_integer_equation_difference_bound=str(max(int(v['integer_equation_difference_bound']) for v in cell_bounds)),
                    assumptions=dict(X=[-4*S,2*S],T=[0,S//32],Y=[-(1<<47),(1<<47)-1],R=[0,S*S-1]),
                    field_modulus=str(MODULUS),no_modular_wrap=True)
            def metrics(ee):
                return dict(max_abs=mp.nstr(max(map(abs,ee)),70),
                            mean_abs=mp.nstr(mp.fsum(map(abs,ee))/len(ee),70),
                            signed_mean=mp.nstr(mp.fsum(ee)/len(ee),70))
            check=dict(id=name,passed=True,raw_coefficient_bytes=case['cells']*(2 if case['phi_factored'] else 4)*8,coefficient_digits=110,all_16384_outputs_checked=True,
                boundary_points=len(case['boundary_inputs']),high_precision_formula_checks=len(allq),
                integer_quotient_remainder_checked=True,integer_bound=bound_detail,
                fixed_vs_ideal_max=mp.nstr(max(fixed_vs_ideal),70),
                real_input_error_at_quantized_input=metrics(merged_q),real_input_error_at_raw_input=metrics(merged_raw),
                original_H05_outputs_unchanged=(name=='H05'),
                coefficient_order='[B,A]' if case['phi_factored'] else '[a0,a1,a2,a3]')
            save(out/'checks'/f'{name}.json',check);checks.append(check)
            save(out/f'{name}.json',case)
            sample_errors[f'{name}_error_at_quantized_input']=np.array(list(map(float,merged_q)))
            sample_errors[f'{name}_error_at_raw_input']=np.array(list(map(float,merged_raw)))
            print(f'{name}: {case["cells"]} cells; all 16384 integers and {len(case["boundary_inputs"])} boundary points passed.',flush=True)
    np.savez(out/'fixed_sample_errors.npz',**sample_errors)
    save(out/'coefficient_fingerprints.json',{c['id']:dict(case_sha256=sha(out/f'{c["id"]}.json'),
        coefficients_sha256=hashlib.sha256(json.dumps(c['coefficients'],separators=(',',':')).encode()).hexdigest(),
        ideal_coefficients_sha256=hashlib.sha256(json.dumps(c['ideal_coefficients'],separators=(',',':')).encode()).hexdigest()) for c in cases})
    save(out/'preparation_validation.json',dict(all_passed=True,cases=checks,input_count=len(inputs),
        both_case_inputs_identical=True,same_original_parameters=True,curve_reference_hash_verified=True,
        original_H05_only_added_metadata=['formula_kind','phi_factored'],new_proofs_run=False,new_model_inference=False))
    save(out/'input_freeze.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name not in existing_build_logs})
    print(f'Ready: {out}; no proof has been run.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,nargs='?',default=DEFAULT_OUT)
    parser.add_argument('--base',type=Path,default=DEFAULT_BASE)
    args=parser.parse_args();main(args.output.resolve(),args.base.resolve())
