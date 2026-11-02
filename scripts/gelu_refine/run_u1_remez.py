"""Reproducible U1 cubic residual compensation: build, infer, audit, report."""
import argparse,csv,ctypes,json,math,shutil,subprocess,time
from pathlib import Path
import mpmath as mp
import numpy as np
import torch
from transformers import GPT2LMHeadModel
import run as runner
import remez_cubic as rc

PARENT=runner.ROOT/'output/gelu-b0-all-interval1-2026-10-06'
PAPER='https://people.maths.ox.ac.uk/trefethen/publication/PDF/2009_132.pdf'


def build(out):
    assert not out.exists(), 'Use a new output directory'
    out.mkdir(parents=True); exp=out/'RC01';exp.mkdir();(exp/'cells').mkdir()
    plan=dict(experiments=[dict(id='RC01',parent_id='U1',sections=[],title='每格三次 Remez 補償；interval=1，128格')],
              parent=str(PARENT),domain=[-64,64],nodes=list(range(-64,65)),degree=3,
              objective='Per-cell continuous maximum absolute error',endpoint_constraints=False,
              method='Barycentric leveled-error Remez with global analytic derivative root isolation',
              paper=PAPER,precision=110,relative_optimality_gap_target='1e-35',
              evaluation='merged float64 coefficients; float64 Horner; float32 input/output',
              model_tuning=False,quantization=False,minimum_ymax=0,
              group_title='U 組｜U1 固定格點：純三次 Remez 誤差補償')
    runner.save(out/'search_plan.json',plan);(out/'search_plan.sha256').write_text(runner.sha(out/'search_plan.json')+'\n')
    ref=runner.DEFAULT_REFERENCE
    parent_hashes=json.loads((PARENT/'artifact_hashes.json').read_text())
    for name in ['coefficients.npz','refined.json','manifest.json']:
        assert runner.sha(PARENT/name)==parent_hashes[name]
        shutil.copy2(PARENT/name,exp/('parent_'+name))
    for name in ['baseline_erf.json','token_ids.json','manifest.json','run_model.py','run_intervals.py']:
        shutil.copy2(ref/name,exp/('reference_'+name))
    for name in ['run_u1_remez.py','remez_cubic.py','remez_native.cpp']:
        shutil.copy2(runner.HERE/name,exp/name)
    nodes=np.load(PARENT/'coefficients.npz')['nodes'];assert np.array_equal(nodes,np.arange(-64,65))
    cells=[];start=time.monotonic()
    with mp.workdps(110):
        for a in range(64):
            row=rc.fit_cell(a)
            h=list(map(mp.mpf,row['hermite']));p=list(map(mp.mpf,row['merged']))
            row['before']=rc.analyze_cell(a,h,endpoint_hermite=True,quadrature=a<8)
            row['after']=rc.analyze_cell(a,p,quadrature=a<8)
            rounded=[mp.mpf(float(x)) for x in p]
            row['float64_polynomial']=rc.analyze_cell(a,rounded)
            assert mp.mpf(row['after']['max_absolute_error'])<mp.mpf(row['before']['max_absolute_error'])
            # Independent precision pass, including every stationary point.
            with mp.workdps(140):
                check=rc.analyze_cell(a,list(map(mp.mpf,row['merged'])))
                alt=[mp.mpf(x) for x in row['alternating_x']]
                errors=[rc.q(x)-rc.poly(list(map(mp.mpf,row['merged'])),x-a) for x in alt]
                assert len(errors)==5 and all(errors[i]*errors[i+1]<0 for i in range(4))
                upper=mp.mpf(check['max_absolute_error']);lower=min(map(abs,errors))
                gap=(upper-lower)/upper
                assert gap<mp.mpf('1e-34'), (a,gap)
                change=abs(mp.mpf(check['uniform_interval_mae'])-mp.mpf(row['after']['uniform_interval_mae']))/mp.mpf(check['uniform_interval_mae'])
                assert change<mp.mpf('1e-70')
                row['verification']=dict(passed=True,decimal_precisions=[110,140],relative_optimality_gap=mp.nstr(gap,40),
                                         mae_precision_difference=mp.nstr(change,30),formal_interval_certificate=False)
            cells.append(row);runner.save(exp/'cells'/f'{a:02d}.json',row)
            if a<8 or a%8==7:print(f'Remez cell {a+1}/64 mirror pairs; {time.monotonic()-start:.1f}s',flush=True)
    runner.save(exp/'remez_cells.json',cells)
    coeff=np.array([[float(x) for x in row['merged']] for row in cells],dtype=np.float64)
    np.savez(exp/'coefficients.npz',nodes=nodes,positive_residual_coefficients=coeff)
    stats=[]
    for name in ['before','after']:
        for left in range(-8,8):
            j=left if left>=0 else -left-1;row=cells[j][name]
            p=cells[j]['hermite' if name=='before' else 'merged']
            pieces=[]
            for piece in (row['pieces'] if left>=0 else reversed(row['pieces'])):
                item=dict(piece)
                if left<0:
                    with mp.workdps(110):item.update(left=mp.nstr(-mp.mpf(piece['right']),80),right=mp.nstr(-mp.mpf(piece['left']),80))
                item.update(cell_left=left,cell_right=left+1);pieces.append(item)
            stats.append(dict(condition='original' if name=='before' else 'refined',left=left,right=left+1,h=1,
                              uniform_interval_mae=row['uniform_interval_mae'],max_absolute_error=row['max_absolute_error'],
                              approximation_kind='remez_cubic' if name=='after' else 'endpoint_hermite',
                              positive_residual_coefficients=p,coefficient_origin=j,signed_pieces=pieces,
                              checks=dict(all_passed=True,high=dict(residual_roots=[v['right'] for v in pieces[:-1]])),
                              maximum_independent_relative_difference=float(row['quadrature_relative_difference'])))
    runner.save(exp/'integration_validation.json',stats)
    with (exp/'interval_stats.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['condition','left','right','h','uniform_interval_mae']);w.writeheader()
        w.writerows({k:r[k] for k in w.fieldnames} for r in stats)
    summary={}
    with mp.workdps(110):
        for name in ['before','after','float64_polynomial']:
            measures={}
            for n in [8,64]:
                measures[str([-n,n])]=dict(max_absolute_error=mp.nstr(max(mp.mpf(c[name]['max_absolute_error']) for c in cells[:n]),60),
                                          uniform_mean_absolute_error=mp.nstr(mp.fsum(mp.mpf(c[name]['uniform_interval_mae']) for c in cells[:n])/n,60))
            summary[name]=measures
        jumps=[dict(x=j,jump=mp.nstr(mp.mpf(cells[j]['merged'][0])-mp.fsum(map(mp.mpf,cells[j-1]['merged'])),60)) for j in range(1,64)]
        largest=max(jumps,key=lambda v:abs(mp.mpf(v['jump'])))
        summary.update(all_128_cells_max_error_improved=True,joins=jumps,maximum_value_jump=largest,
                       numerical_optimality_gap=max(float(c['verification']['relative_optimality_gap']) for c in cells),
                       error_definition='exact erf GELU minus ideal real cubic; float64 coefficients separately reported',
                       symmetry='GELU(x)=max(x,0)-abs(x)*Phi(-abs(x)); 64 computed pairs represent all 128 cells',
                       finite_field_or_fixed_point_tested=False)
    runner.save(exp/'error_summary.json',summary)
    manifest=dict(status='coefficients_frozen',experiment_id='RC01',parent_id='U1',parent_directory=str(PARENT),base_width=2,
                  refinement_mode='cubic_residual_compensation',sections=[],table_nodes=nodes.tolist(),table_cells=128,
                  reference_directory=str(ref),metric_baseline_directory=None,quantization=False,all_12_layers_replaced=True,
                  input_dtype='float32',coefficient_dtype='float64',evaluation_dtype='float64',output_dtype='float32',threads=4,
                  objective=plan['objective'],paper=PAPER,source_sha256={n:runner.sha(exp/n) for n in ['run_u1_remez.py','remez_cubic.py','remez_native.cpp']})
    runner.save(exp/'manifest.json',manifest)
    freeze={n:runner.sha(exp/n) for n in ['coefficients.npz','remez_cells.json','integration_validation.json','error_summary.json']}
    runner.save(out/'candidate_freeze.json',dict(files=freeze,model_results_not_yet_computed=True,plan_sha256=runner.sha(out/'search_plan.json')))
    print(json.dumps(summary,ensure_ascii=False)[:2500],flush=True)


class Cubic(torch.nn.Module):
    def __init__(self,coeff,lib):
        super().__init__();self.coeff=coeff;self.lib=lib
        self.calls=self.elements=0;self.low=math.inf;self.high=-math.inf
    def forward(self,x):
        assert x.dtype==torch.float32 and x.device.type=='cpu'
        a=x.contiguous().numpy();out=np.empty_like(a);bounds=np.empty(2,dtype=np.float64)
        status=self.lib.remez_cubic(a.ctypes.data,out.ctypes.data,a.size,self.coeff.ctypes.data,bounds.ctypes.data)
        if status:raise ValueError('Nonfinite or out-of-domain GELU input')
        self.calls+=1;self.elements+=a.size;self.low=min(self.low,float(bounds[0]));self.high=max(self.high,float(bounds[1]))
        return torch.from_numpy(out)


def library(exp):
    subprocess.run(['clang++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-dynamiclib',str(exp/'remez_native.cpp'),'-o',str(exp/'remez.dylib')],check=True)
    lib=ctypes.CDLL(str(exp/'remez.dylib'));lib.remez_cubic.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p];lib.remez_cubic.restype=ctypes.c_int
    return lib


def kernel_check(coeff,lib):
    nodes=np.arange(-64,65,dtype=np.float32)
    rng=np.random.default_rng(20261030)
    points=np.concatenate([nodes,np.nextafter(nodes,-np.inf),np.nextafter(nodes,np.inf),rng.uniform(-64,64,3000).astype(np.float32)])
    points=points[(points>=-64)&(points<=64)]
    actual=Cubic(coeff,lib)(torch.from_numpy(points)).numpy();expected=[]
    with mp.workdps(100):
        for raw in points:
            x=mp.mpf(float(raw));u=abs(x);j=min(int(mp.ceil(u))-1 if x<0 else int(u),63)
            y=mp.fsum(mp.mpf(float(coeff[j,k]))*(u-j)**k for k in range(4))+max(x,0)
            expected.append(np.float32(float(y)))
    expected=np.array(expected);diff=np.abs(actual.astype(float)-expected.astype(float));ulp=np.abs(np.spacing(expected)).astype(float)
    assert np.all(diff<=ulp), (diff.max(),np.max(diff/np.maximum(ulp,1e-300)))
    for x in [float('nan'),float('inf'),float('-inf'),-65,65]:
        try:Cubic(coeff,lib)(torch.tensor([x],dtype=torch.float32))
        except ValueError:pass
        else:raise AssertionError('invalid input accepted')
    return dict(passed=True,points=len(points),oracle='100-digit power-basis evaluation of stored binary64 coefficients',max_absolute_difference=float(diff.max()),max_ulps=float(np.max(diff/np.maximum(ulp,1e-300))),invalid_inputs_rejected=True)


def infer(out):
    exp=out/'RC01';manifest=json.loads((exp/'manifest.json').read_text());assert manifest['status']=='coefficients_frozen'
    freeze=json.loads((out/'candidate_freeze.json').read_text())
    for name,digest in freeze['files'].items():assert runner.sha(exp/name)==digest
    ref=runner.DEFAULT_REFERENCE;ref_manifest=json.loads((ref/'manifest.json').read_text());hashes=json.loads((ref/'artifact_hashes.json').read_text())
    for name in ['token_ids.json','baseline_erf.json']:
        assert runner.sha(ref/name)==hashes[name]
        assert runner.sha(exp/('reference_'+name))==hashes[name]
    for name,digest in ref_manifest['source_sha256'].items():assert runner.sha(ref/name)==digest
    assert torch.__version__==ref_manifest['torch'] and __import__('transformers').__version__==ref_manifest['transformers']
    assert runner.sha(Path(ref_manifest['dataset_path']))==ref_manifest['dataset_sha256']
    modelpath=runner.verified_model_path(ref_manifest)
    coeff=np.load(exp/'coefficients.npz')['positive_residual_coefficients'];lib=library(exp)
    runner.save(exp/'kernel_validation.json',kernel_check(coeff,lib))
    ids=json.loads((ref/'token_ids.json').read_text());baseline=json.loads((ref/'baseline_erf.json').read_text());parent=json.loads((exp/'parent_refined.json').read_text())
    assert len(ids)==2185 and sum(len(x)-1 for x in ids)==113711
    source=runner.load_module(ref/'run_model.py','remez_model_helpers');source.HERE=exp
    source.Hermite=lambda h,c,library:Cubic(c,library)
    torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    model=GPT2LMHeadModel.from_pretrained(modelpath,local_files_only=True,attn_implementation='eager').eval();model.requires_grad_(False)
    encoded=[dict(input_ids=torch.tensor([x]),attention_mask=torch.ones((1,len(x)),dtype=torch.long)) for x in ids]
    with torch.inference_mode():variant,_=source.evaluate(model,encoded,1,(coeff,),lib,[r['last_top1'] for r in baseline['samples']])
    shutil.move(exp/'h1.json',exp/'refined.json')
    results=[runner.summary(baseline,baseline,'baseline_erf'),runner.summary(parent,baseline,'original'),runner.summary(variant,baseline,'refined')]
    runner.save(exp/'results.json',results)
    with (exp/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    manifest['status']='inferred';runner.save(exp/'manifest.json',manifest)
    print(json.dumps(results,ensure_ascii=False,indent=2),flush=True)


class IndependentCubic(torch.nn.Module):
    def __init__(self,coeff):super().__init__();self.coeff=torch.tensor(coeff,dtype=torch.float64)
    def forward(self,x):
        u=x.double().abs();j=torch.where(x<0,u.ceil()-1,u.floor()).long().clamp(max=63);t=u-j
        # Deliberately separate powers, independent of the native Horner order.
        c=self.coeff[j]
        return (c[...,0]+c[...,1]*t+c[...,2]*t.square()+c[...,3]*t.pow(3)+x.double().clamp(min=0)).float()


def audit(out):
    exp=out/'RC01';manifest=json.loads((exp/'manifest.json').read_text());assert manifest['status'] in ['inferred','complete']
    for name,digest in json.loads((out/'candidate_freeze.json').read_text())['files'].items():assert runner.sha(exp/name)==digest
    baseline=json.loads((exp/'reference_baseline_erf.json').read_text());variant=json.loads((exp/'refined.json').read_text())
    ids=json.loads((exp/'reference_token_ids.json').read_text());samples=variant['samples']
    assert [s['sample'] for s in samples]==list(range(2185))
    assert [s['scored_tokens'] for s in samples]==[len(x)-1 for x in ids]
    nll=math.fsum(r['nll']*r['scored_tokens'] for r in samples if r['scored_tokens'])/113711
    assert math.exp(nll)==variant['ppl']
    assert sum(a['last_top1']==b['last_top1'] for a,b in zip(samples,baseline['samples']))==variant['matching_paragraphs']
    coeff=np.load(exp/'coefficients.npz');assert np.array_equal(coeff['nodes'],np.load(exp/'parent_coefficients.npz')['nodes'])
    assert coeff['positive_residual_coefficients'].shape==(64,4)
    kernel=kernel_check(coeff['positive_residual_coefficients'],library(exp))
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    model=GPT2LMHeadModel.from_pretrained(runner.verified_model_path(json.loads((exp/'reference_manifest.json').read_text())),local_files_only=True,attn_implementation='eager').eval()
    for block in model.transformer.h:block.mlp.act=IndependentCubic(coeff['positive_residual_coefficients'])
    probes=[]
    with torch.inference_mode():
        for i in [0,1,100,500,967,1000,2184]:
            x=torch.tensor([ids[i]]);logits=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits
            assert int(logits[0,-1].argmax())==samples[i]['last_top1']
            loss=None if len(ids[i])==1 else float(torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),x[:,1:].reshape(-1)))
            diff=0 if loss is None else abs(loss-samples[i]['nll']);assert diff<5e-5
            probes.append(dict(sample=i,top1_equal=True,nll_difference=diff))
    cells=json.loads((exp/'remez_cells.json').read_text());assert all(c['verification']['passed'] for c in cells)
    # Check the baseline integrals against already independently audited U1.
    old={r['left']:r for r in json.loads((PARENT/'integration_validation.json').read_text()) if r['condition']=='refined'}
    with mp.workdps(100):
        for row in json.loads((exp/'integration_validation.json').read_text()):
            if row['condition']=='original':assert abs(mp.mpf(row['uniform_interval_mae'])/mp.mpf(old[row['left']]['uniform_interval_mae'])-1)<mp.mpf('1e-35')
    validation=dict(passed=True,pure_cubic_per_cell=True,unchanged_U1_nodes=True,independent_model_probes=probes,
                    model_metrics_recomputed=True,kernel=kernel,all_128_cells_max_error_reduced=True,
                    precision_and_equioscillation_checks_passed=True,formal_interval_certificate=False,
                    quantization_or_zkp_proof_benchmark=False)
    runner.save(exp/'audit_validation.json',validation)
    manifest['status']='complete';runner.save(exp/'manifest.json',manifest)
    runner.save(exp/'artifact_hashes.json',{str(p.relative_to(exp)):runner.sha(p) for p in exp.rglob('*') if p.is_file() and p.name!='artifact_hashes.json'})
    runner.save(out/'search_complete.json',dict(all_audits_passed=True,experiments=['RC01'],objective='continuous maximum absolute GELU error'))
    print('RC01 AUDIT PASSED',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['build','infer','audit']);parser.add_argument('output',type=Path)
    args=parser.parse_args();globals()[args.stage](args.output.resolve())
