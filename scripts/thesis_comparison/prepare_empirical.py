"""Freeze the empirical comparison and repair only exp's merged left head.

At output scale 2048, exp(-8)<1/2048. Use zero coefficients in the
single merged head cell, keeping the existing shared endpoint branch.
H / HR now explicitly describe the central fit; the exp head is zero.
"""
import argparse,copy,ctypes,hashlib,json,shutil,subprocess
from pathlib import Path
import numpy as np
from numerics import save,S,O
from prove import statement

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())

def main(original,out):
    original=original.resolve();out=out.resolve();out.mkdir(exist_ok=False)
    (out/'cases').mkdir();(out/'source').mkdir()
    metrics=read(original/'comparison_summary.json')['measurements']
    modifications=[];entries=[]
    subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(HERE/'integer_eval.cpp'),'-o',str(out/'integer_eval.dylib')],check=True)
    subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(HERE/'empirical_native.cpp'),'-o',str(out/'empirical_native.dylib')],check=True)
    lib=ctypes.CDLL(str(out/'integer_eval.dylib'));lib.evaluate.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int64,ctypes.c_int64,ctypes.c_void_p];lib.evaluate.restype=ctypes.c_int
    for metric in metrics:
        name=metric['id'];source=original/(name+'.json');case=read(source)
        fixed=metric['kind']=='exp' and metric['method'].endswith('tails')
        old=np.load(original/(name+'_outputs.npy'))
        if fixed:
            c=case['cells'][0];before=copy.deepcopy(c)
            assert c['left']+c['width']==-8*S and c['left_value']==0 and c['right_value']==1
            c['coefficients']=[0,0,0,0];c['exp_constant_adjustment_units']=0
            c['fit']=dict(type='quantization_aware_zero_head',coefficients=['0']*4,
                justification='exp(-8) < 1/output_scale; unchanged endpoint branch at -8',
                old_fit_preserved_in=str(source))
            modifications.append(dict(id=name,old_head=before,new_head=c,central_cells_unchanged=True,
                old_source_sha256=sha(source),pointwise_head_error_bound=1/O))
        case['previous_uniform_domain_metrics']=case.pop('metrics')
        case['evaluation']='empirical mean and observed maximum over the shared exact-erf model inputs'
        case['exp_head_rule']='zero interior for merged exp head; original rounded endpoints retained' if fixed else 'unchanged'
        path=out/'cases'/(name+'.json');save(path,case)
        cells=case['cells'];first=cells[0]['left'];last=cells[-1]['left']+cells[-1]['width']
        packed=np.array([[c['kind'],c['left'],c['width'],*c['coefficients'],c['left_value'],c['right_value']] for c in cells],dtype=np.int64)
        actual=np.empty(last-first+1,dtype=np.int64)
        assert lib.evaluate(packed.ctypes.data,len(cells),first,last,actual.ctypes.data)==0
        if fixed:
            edge=-8*S-first
            assert np.all(actual[:edge]==0) and actual[edge]==1
            assert np.array_equal(actual[edge:],old[edge:])
            assert case['cells'][1:]==read(source)['cells'][1:]
        else:assert np.array_equal(actual,old)
        assert metric['kind']!='exp' or (actual>=0).all()
        target=out/'cases'/(name+'_outputs.npy');np.save(target,actual)
        entries.append(dict(id=name,kind=metric['kind'],method=metric['method'],interval=metric['interval'],
            table_rows=len(cells),fixed_head=fixed,source_sha256=sha(source),case_sha256=sha(path),
            outputs_sha256=sha(target),all_integer_outputs_checked=len(actual)))
    assert len(entries)==32 and len(modifications)==8
    save(out/'head_repair.json',dict(all_passed=True,changes=modifications,
        central_coefficients_and_endpoints_unchanged=True,gelu_unchanged=True,
        all_head_integer_ticks_output_zero_except_shared_minus8_endpoint=True))
    # Keep old proof input numbers/content/order, updating outputs only as needed.
    timed=out/'proving_time';timed.mkdir();plan=read(original/'proving_time/plan.json')
    for g in plan['groups']:
        folder=timed/g['id'];folder.mkdir()
        for method in g['methods']:
            oldcase=read(original/'proving_time'/g['id']/(method+'.json'))
            cells=[]
            for kind in ['gelu','exp']:
                data=read(out/'cases'/f"{kind}_{method}_h{g['interval']:g}.json")
                cells.extend({k:c[k] for k in ['kind','left','width','coefficients','left_value','right_value']} for c in data['cells'])
            inputs=[statement(cells,i['kind'],i['x']) for i in oldcase['inputs']]
            case=dict(id=oldcase['id'],cells=cells,inputs=inputs,boundary_inputs=[])
            assert [(i['kind'],i['x']) for i in inputs]==[(i['kind'],i['x']) for i in oldcase['inputs']]
            target=folder/(method+'.json');save(target,case);g['case_hashes'][method]=sha(target)
    plan.update(exp_head_repaired=True,original_plan_sha256=sha(original/'proving_time/plan.json'))
    save(timed/'plan.json',plan);(timed/'plan.sha256').write_text(sha(timed/'plan.json')+'\n')
    # This manifest is a source manifest for the unchanged capped timing runner,
    # not a numerical result. Empirical scores are produced only by the full run.
    save(out/'comparison_summary.json',dict(status='prepared_not_evaluated',entries=entries))
    save(out/'preparation.json',dict(original=str(original),entries=entries,scales=dict(input=2048,coefficients=262144,output=2048),
        full_dataset='same 2185 archived token sequences, all 12 layers, exact-erf upstream model',
        metric='sum(abs(integer_output/2048 - exact_function(raw_input)))/total_actual_scalar_inputs; observed max over those same inputs',
        exp_quantization='as existing proof workloads: round raw attention scores at 2048, subtract rounded row maximum; reference exp uses original float64 score-minus-max',
        no_histogram_approximation=True,no_model_replacement=True,proof_input_rule_unchanged=True,
        original_ranges_sha256=sha(original/'ranges/ranges.json'),head_repair_sha256=sha(out/'head_repair.json')))
    for path in [Path(__file__),HERE/'empirical_native.cpp',HERE/'integer_eval.cpp',HERE/'capture_empirical.py']:
        shutil.copyfile(path,out/'source'/path.name)
    print('Prepared 32 fixed cases; 8 exp merged heads repaired; every integer output verified.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('original',type=Path);p.add_argument('output',type=Path);a=p.parse_args();main(a.original,a.output)
