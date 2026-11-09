"""Prepare H1/H05/P18 local proof inputs; no proof generation or model inference.

P18 uses the positive-magnitude Phi table and reflection, with a tail at u>=3.5.
Only the final fused GELU output is floored; no intermediate Phi rounding.
"""
import argparse
from bisect import bisect_right
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import mpmath as mp
import numpy as np

from prepare_phi_pair_proof import ROOT,S,C,MODULUS,sha,save,phi_cdf,gelu,dgelu,hermite

BASE=ROOT/'output/gelu-hermite-remez-proof-benchmark-2026-11-02'
PRIOR_PAIR=ROOT/'output/gelu-phi-linear-proof-pair-2026-11-02'
OUT=ROOT/'output/gelu-phi18-hermite-proof-2026-11-02'
NODES=[k*S//4 for k in range(5)]+[S+k*S//8 for k in range(1,9)]+[2*S+k*S//4 for k in range(1,7)]
ROUNDS=[['H1','H05','P18'],['H05','P18','H1'],['P18','H1','H05'],
        ['H1','P18','H05'],['P18','H05','H1'],['H05','H1','P18']]


def eval_int(q,case):
    assert -4*S<=q<=2*S
    if case['formula_kind']=='hermite3':
        width=case['width_units'];j=min((q+4*S)//width,case['cells']-1)
        t=q+4*S-j*width
        assert 0<=t<=width
        N=sum(v*t**k*S**(3-k) for k,v in enumerate(case['coefficients'][j]))
        d=S**3;tail=False;tag=j+1
    else:
        assert case['formula_kind']=='phi_linear_abs_tail'
        u=abs(q);tail=u>=NODES[-1]
        if tail:
            j=18;tag=19;t=u-NODES[-1]
            assert 0<=t<=S//2
            N=q*C*S if q>=0 else 0
        else:
            j=bisect_right(NODES,u)-1;tag=j+1;t=u-NODES[j]
            assert 0<=j<18 and 0<=t<NODES[j+1]-NODES[j]
            B,A=case['coefficients'][j];Q=B*S+A*t
            N=q*Q if q>=0 else q*(C*S-Q)
        d=S*S
    y,r=divmod(N,d)
    assert -(1<<47)<=y<(1<<47) and 0<=r<d and N==y*d+r
    return j,t,tag,tail,y,r,N


def mp_poly(c,t):
    return mp.fsum(v*t**k for k,v in enumerate(c))


def ideal_p18(x,ideal):
    u=abs(x)
    if u>=mp.mpf('3.5'):return x if x>=0 else mp.mpf(0)
    # All table boundaries are dyadic and exactly represented at 110 digits.
    nodes=[mp.mpf(n)/S for n in NODES]
    j=bisect_right(nodes,u)-1;B,A=map(mp.mpf,ideal[j]);P=B+A*(u-nodes[j])
    return x*P if x>=0 else x*(1-P)


def high_precision_curve(cases):
    """Numerical root isolation at 110 digits; not an interval-arithmetic proof."""
    def roots(f,a,b):
        xx=[a+(b-a)*k/128 for k in range(1,128)]
        vv=[f(x) for x in xx];out=[]
        for x0,x1,y0,y1 in zip(xx[:-1],xx[1:],vv[:-1],vv[1:]):
            if y0*y1<0:
                lo,hi=x0,x1;sign=mp.sign(y0)
                for _ in range(240):
                    mid=(lo+hi)/2;v=f(mid)
                    if v==0:lo=hi=mid;break
                    if mp.sign(v)==sign:lo=mid
                    else:hi=mid
                root=(lo+hi)/2
                assert a<root<b
                out.append(root)
        return out
    result=[]
    for case in cases:
        maximum=mp.mpf(0);integral=mp.mpf(0);cells=[]
        if case['id']=='P18':
            for j,(na,nb) in enumerate(zip(NODES[:-1],NODES[1:])):
                a,b=mp.mpf(na)/S,mp.mpf(nb)/S;B,A=map(mp.mpf,case['ideal_coefficients'][j])
                E=lambda x:gelu(x)-x*(B+A*(x-a))
                D=lambda x:dgelu(x)-(B+A*(2*x-a))
                rr=roots(D,a,b);pts=[a,b]+rr
                errs=[abs(E(x)) for x in pts];mx=max(errs);xmax=pts[errs.index(mx)]
                area=mp.quad(E,[a,b]);assert area>=0
                weight=2 if b<=2 else 1
                integral+=weight*area;maximum=max(maximum,mx)
                cells.append(dict(table_id=j+1,left=mp.nstr(a,30),right=mp.nstr(b,30),
                    multiplicity_in_minus4_plus2=weight,max_abs=mp.nstr(mx,70),maximum_at_positive_magnitude=mp.nstr(xmax,70),absolute_integral=mp.nstr(area,70)))
            tail=lambda u:u*mp.erfc(u/mp.sqrt(2))/2
            tailmax=tail(mp.mpf('3.5'));tailarea=mp.quad(tail,[mp.mpf('3.5'),mp.mpf(4)])
            maximum=max(maximum,tailmax);integral+=tailarea
            extra=dict(tail_interval=[-4,-3.5],tail_max_abs=mp.nstr(tailmax,70),tail_max_x=-3.5,
                tail_absolute_integral=mp.nstr(tailarea,70),tail_jump_at_negative_3_5=mp.nstr(tailmax,70),
                positive_tail_not_in_proved_input_scope=True)
        else:
            width=mp.mpf(str(case['interval']))
            for j in range(case['cells']):
                a=mp.mpf(-4)+j*width;b=a+width;c=hermite(a,width)
                E=lambda x:gelu(x)-mp_poly(c,x-a)
                D=lambda x:dgelu(x)-mp.fsum(k*c[k]*(x-a)**(k-1) for k in range(1,4))
                rr=roots(D,a,b);pts=[a,b]+rr
                errs=[abs(E(x)) for x in pts];mx=max(errs);xmax=pts[errs.index(mx)]
                zz=roots(E,a,b);knots=[a]+zz+[b]
                area=mp.fsum(abs(mp.quad(E,[lo,hi])) for lo,hi in zip(knots[:-1],knots[1:]))
                integral+=area;maximum=max(maximum,mx)
                cells.append(dict(table_id=j+1,left=mp.nstr(a,30),right=mp.nstr(b,30),max_abs=mp.nstr(mx,70),maximum_x=mp.nstr(xmax,70),absolute_integral=mp.nstr(area,70)))
            extra={}
        result.append(dict(id=case['id'],scope=[-4,2],max_abs=mp.nstr(maximum,70),mean_abs=mp.nstr(integral/6,70),
            digits=110,cells=cells,method='Numerical sign isolation of derivative/error roots plus high-precision quadrature; not interval arithmetic certificate',**extra))
    return result


def main(out,base):
    assert not out.exists(),f'Output must be new: {out}'
    frozen= json.loads((base/'artifact_hashes.json').read_text())
    source_names=['H1.json','H05.json','selected_inputs.npz','input_manifest.json','params/k15.bin']
    hashes={name:sha(base/name) for name in source_names}
    for name,digest in hashes.items():assert frozen[name]==digest,name
    originals={name:json.loads((base/f'{name}.json').read_text()) for name in ['H1','H05']}
    inputs=originals['H1']['inputs'];assert inputs==originals['H05']['inputs'] and len(inputs)==16384
    z=np.load(base/'selected_inputs.npz');assert inputs==z['quantized'].tolist()
    manifest=json.loads((base/'input_manifest.json').read_text())
    assert manifest['selected_sha256']==hashes['selected_inputs.npz']
    assert sha(PRIOR_PAIR/'params/k15.bin')==hashes['params/k15.bin']
    assert sha(PRIOR_PAIR/'selected_inputs.npz')==hashes['selected_inputs.npz']
    assert len(NODES)==19 and NODES[-1]==7*S//2
    out.mkdir(parents=True,exist_ok=False)
    plan=dict(created_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),kind='phi18_three_way_proof',
        scope=[-4,2],order=['H1','H05','P18'],input_source=str(base),input_count=len(inputs),source_hashes=hashes,
        source_artifact_hashes_sha256=sha(base/'artifact_hashes.json'),prior_pair=str(PRIOR_PAIR),
        input_scale=S,coefficient_and_output_scale=C,coefficient_digits=110,
        baseline=[dict(id='H1',cells=6,interval=1),dict(id='H05',cells=12,interval=.5)],
        candidate=dict(id='P18',formula_kind='phi_linear_abs_tail',cells=18,
            magnitude_sections=[dict(left=0,right=1,width=.25,cells=4),dict(left=1,right=2,width=.125,cells=8),dict(left=2,right=3.5,width=.25,cells=6)],
            nodes_units=NODES,tail_threshold_units=7*S//2,tail_max_abs_units=4*S,
            tail_control_id=19,additional_tail_control_rows=1,
            coefficients='[B=round(C Phi(left)), A=round(C (Phi(right)-Phi(left))/h)]',
            evaluation='U=abs(X), T=U-left*S, Q=B*S+A*T; N=X*Q if X>=0 else X*(C*S-Q); y=floor(N/S^2)',
            tail='U>=3.5*S: N=X*C*S if X>=0 else 0; same denominator S^2',
            boundary='Magnitude right-side cell; U=3.5*S selects tail. Negative reflection therefore differs from x-right cell selection.',
            positive_tail_outside_proved_scope=True,raw_coefficient_bytes=18*2*8),
        rounding='Input/coefficients nearest-even; exact integer numerator, only one final floor; no intermediate Phi rounding',
        rounds=[dict(round=i,order=order) for i,order in enumerate(ROUNDS,1)],
        round_count=6,processes_per_case=6,fresh_process_per_round_and_case=True,warmups_per_process=1,timed_repeats_per_process=1,
        expected_processes=18,total_expected_warmup_proofs=18,total_expected_formal_proofs=18,total_expected_proofs=36,
        threads=4,k=15,shared_parameters_sha256=hashes['params/k15.bin'],
        primary_metrics=['proving_seconds','peak_proving_resident_bytes'],
        proving_time='create_proof through transcript.finalize; excludes setup, keygen, witness construction, file writes and verification',
        memory='Process RSS sampled in proving window; includes retained keys, parameters, witness and allocator memory; not raw table bytes',
        no_new_model_ppl=True,no_old_data_overwrite=True,preparation_script_sha256=sha(__file__),
        helper_script_sha256=sha(Path(__file__).with_name('prepare_phi_pair_proof.py')))
    save(out/'plan.json',plan);(out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
    (out/'source').mkdir();(out/'checks').mkdir();(out/'params').mkdir()
    for script in [Path(__file__),Path(__file__).with_name('prepare_phi_pair_proof.py')]:shutil.copy2(script,out/'source'/script.name)
    for name in ['H1','H05']:shutil.copy2(base/f'{name}.json',out/'source'/f'{name}.original.json')
    shutil.copy2(base/'artifact_hashes.json',out/'source/original_artifact_hashes.json')
    for name in ['selected_inputs.npz','input_manifest.json']:shutil.copy2(base/name,out/name)
    shutil.copy2(base/'params/k15.bin',out/'params/k15.bin')
    for name in ['selected_inputs.npz','input_manifest.json','params/k15.bin']:assert sha(out/name)==hashes[name]
    save(out/'source/source_fingerprints.json',hashes)
    cases=[];checks=[];sample_errors={}
    with mp.workdps(110):
        for name in ['H1','H05']:
            case={**originals[name],'formula_kind':'hermite3','phi_factored':False}
            assert {k:v for k,v in case.items() if k not in ['formula_kind','phi_factored']}==originals[name]
            h=mp.mpf(str(case['interval']))
            for j,row in enumerate(case['coefficients']):assert row==[int(mp.nint(C*v)) for v in hermite(mp.mpf(-4)+j*h,h)]
            cases.append(case)
        rows=[];ideal=[]
        for na,nb in zip(NODES[:-1],NODES[1:]):
            a,b=mp.mpf(na)/S,mp.mpf(nb)/S
            B=phi_cdf(a);A=(phi_cdf(b)-B)/(b-a)
            assert abs(B+A*(b-a)-phi_cdf(b))<mp.mpf('1e-100')
            row=[int(mp.nint(C*B)),int(mp.nint(C*A))]
            assert all(-(1<<63)<=v<(1<<63) for v in row)
            rows.append(row);ideal.append([mp.nstr(B,110),mp.nstr(A,110)])
        p18=dict(id='P18',interval=0.,intervals=[.25,.125,.25],degree=2,cells=18,input_scale=S,coefficient_scale=C,
            width_units=0,formula_kind='phi_linear_abs_tail',phi_factored=True,coefficients=rows,ideal_coefficients=ideal,
            nodes_units=NODES,row_left_units=NODES[:-1],row_width_units=[b-a for a,b in zip(NODES[:-1],NODES[1:])],
            tail_threshold_units=7*S//2,tail_max_abs_units=4*S,tail_control_id=19,additional_tail_control_rows=1,raw_coefficient_bytes=288,
            inputs=inputs)
        p18['expected_outputs']=[eval_int(q,p18)[4] for q in inputs]
        p18['expected_table_ids']=[eval_int(q,p18)[2] for q in inputs]
        reflected={n for mag in NODES for n in [mag,-mag] if -4*S<=n<=2*S}|{-4*S,2*S}
        p18['boundary_inputs']=sorted({q for n in reflected for q in [n-1,n,n+1] if -4*S<=q<=2*S})
        p18['boundary_outputs']=[eval_int(q,p18)[4] for q in p18['boundary_inputs']]
        p18['boundary_table_ids']=[eval_int(q,p18)[2] for q in p18['boundary_inputs']]
        cases.append(p18)
        usages={name:0 for name in ['magnitude_0_1','magnitude_1_2','magnitude_2_3_5','tail_3_5_4']}
        per_cell=[0]*19;signs={'negative':0,'zero':0,'positive':0}
        for q in inputs:
            u=abs(q);j,t,tag,tail,*_=eval_int(q,p18);per_cell[tag-1]+=1
            key='magnitude_0_1' if u<S else 'magnitude_1_2' if u<2*S else 'magnitude_2_3_5' if u<7*S//2 else 'tail_3_5_4'
            usages[key]+=1;signs['negative' if q<0 else 'positive' if q>0 else 'zero']+=1
        assert sum(usages.values())==sum(per_cell)==sum(signs.values())==16384
        save(out/'sample_usage.json',dict(total=16384,by_magnitude_section=usages,by_table_id={str(i+1):v for i,v in enumerate(per_cell)},by_sign=signs,
            tail_control_id=19,positive_tail_observations=0,scope=[-4,2],boundary_selection='magnitude right, tail includes 3.5'))
        exact_q=[gelu(mp.mpf(q)/S) for q in inputs]
        exact_raw=[gelu(mp.mpf(float(x))) for x in z['raw']]
        for case in cases:
            name=case['id'];eeq=[];eer=[];fixed=[];bound_rows=[]
            d=S**case['degree']
            if name=='P18':
                for j,(B,A) in enumerate(case['coefficients']):
                    w=case['row_width_units'][j]
                    nbound=4*S*(C*S+abs(B)*S+abs(A)*w)
                    total=nbound+(1<<47)*d+(d-1);assert total<MODULUS
                    bound_rows.append(dict(table_id=j+1,width_units=w,integer_difference_bound=str(total),no_modular_wrap=True))
                total=4*S*C*S+(1<<47)*d+(d-1);assert total<MODULUS
                bound_rows.append(dict(table_id=19,tail=True,width_units=S//2,integer_difference_bound=str(total),no_modular_wrap=True))
            else:
                for j,row in enumerate(case['coefficients']):
                    w=case['width_units'];nbound=sum(abs(v)*w**k*S**(3-k) for k,v in enumerate(row))
                    total=nbound+(1<<47)*d+(d-1);assert total<MODULUS
                    bound_rows.append(dict(table_id=j+1,width_units=w,integer_difference_bound=str(total),no_modular_wrap=True))
            allq=inputs+case['boundary_inputs'];answers=case['expected_outputs']+case['boundary_outputs']
            for k,(q,answer) in enumerate(zip(allq,answers)):
                j,t,tag,tail,y,r,N=eval_int(q,case);assert answer==y
                x=mp.mpf(q)/S;tm=mp.mpf(t)/S
                if name=='P18':
                    if tail:direct=x*C if q>=0 else mp.mpf(0)
                    else:
                        B,A=case['coefficients'][j];Q=mp.mpf(B)+mp.mpf(A)*tm
                        direct=x*Q if q>=0 else x*(C-Q)
                    ideal_value=ideal_p18(x,case['ideal_coefficients'])
                else:
                    direct=mp.fsum(mp.mpf(v)*tm**kk for kk,v in enumerate(case['coefficients'][j]))
                    ideal_value=mp.fsum(mp.mpf(v)*tm**kk for kk,v in enumerate(case['ideal_coefficients'][j]))
                assert direct==mp.mpf(N)/d and int(mp.floor(direct))==y
                fixed.append(abs(mp.mpf(y)/C-ideal_value))
                if k<len(inputs):eeq.append(mp.mpf(y)/C-exact_q[k]);eer.append(mp.mpf(y)/C-exact_raw[k])
            def metrics(ee):return dict(max_abs=mp.nstr(max(map(abs,ee)),70),mean_abs=mp.nstr(mp.fsum(map(abs,ee))/len(ee),70),signed_mean=mp.nstr(mp.fsum(ee)/len(ee),70))
            ck=dict(id=name,passed=True,coefficient_digits=110,all_16384_outputs_checked=True,integer_quotient_remainder_checked=True,
                boundary_points=len(case['boundary_inputs']),high_precision_formula_checks=len(allq),
                real_input_error_at_quantized_input=metrics(eeq),real_input_error_at_raw_input=metrics(eer),
                fixed_vs_ideal_max=mp.nstr(max(fixed),70),integer_bound=dict(rows=bound_rows,field_modulus=str(MODULUS),no_modular_wrap=True,
                    assumptions=dict(X=[-4*S,2*S],Y=[-(1<<47),(1<<47)-1],R=[0,d-1])),
                raw_coefficient_bytes=sum(map(len,case['coefficients']))*8,additional_tail_control_rows=1 if name=='P18' else 0,
                original_integer_outputs_unchanged=(case['expected_outputs']==originals[name]['expected_outputs']) if name in originals else None)
            save(out/'checks'/f'{name}.json',ck);checks.append(ck);save(out/f'{name}.json',case)
            sample_errors[f'{name}_error_at_quantized_input']=np.array(list(map(float,eeq)))
            sample_errors[f'{name}_error_at_raw_input']=np.array(list(map(float,eer)))
            print(f'{name}: all 16384 integer outputs and {len(case["boundary_inputs"])} boundary inputs passed; error {ck["real_input_error_at_quantized_input"]}',flush=True)
        curve=high_precision_curve(cases)
        save(out/'curve_accuracy.json',dict(cases=curve,all_numerical_checks_completed=True,digits=110,
            tail_switch_included=True,no_claim_of_global_or_interval_arithmetic_certificate=True))
        for c in checks:
            r=next(x for x in curve if x['id']==c['id']);c['ideal_curve_max_abs']=r['max_abs'];c['ideal_curve_mean_abs']=r['mean_abs']
            save(out/'checks'/f'{c["id"]}.json',c)
    np.savez(out/'fixed_sample_errors.npz',**sample_errors)
    save(out/'coefficient_fingerprints.json',{c['id']:dict(case_sha256=sha(out/f'{c["id"]}.json'),
        coefficients_sha256=hashlib.sha256(json.dumps(c['coefficients'],separators=(',',':')).encode()).hexdigest(),
        ideal_coefficients_sha256=hashlib.sha256(json.dumps(c['ideal_coefficients'],separators=(',',':')).encode()).hexdigest()) for c in cases})
    save(out/'preparation_validation.json',dict(all_passed=True,cases=checks,input_count=16384,all_case_inputs_identical=True,
        same_original_parameters=True,original_baselines_only_added_metadata=['formula_kind','phi_factored'],
        sample_usage_checked=True,tail_switch_checked=True,new_proofs_run=False,new_model_inference=False))
    save(out/'input_freeze.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()})
    print(f'Ready: {out}; no proof has been run.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path,nargs='?',default=OUT);p.add_argument('--base',type=Path,default=BASE)
    a=p.parse_args();main(a.output.resolve(),a.base.resolve())
