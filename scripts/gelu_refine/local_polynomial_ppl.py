"""Full-data PPL for the frozen 36 local polynomials; exact GELU outside [-4,2]."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
import json
import math
import multiprocessing
from pathlib import Path
import shutil
import subprocess
import time

import mpmath as mp
import numpy as np
import torch
from transformers import GPT2LMHeadModel
import run as runner

ROOT=runner.ROOT
TABLE=ROOT/'output/gelu-interval-comparison-minus4-plus2-2026-11-02'
SOURCES={2:ROOT/'output/gelu-three-cell-minus4-plus2-remez-2026-11-02',
         3:ROOT/'output/gelu-two-cell-minus4-plus2-remez-2026-11-02',
         6:ROOT/'output/gelu-single-cell-minus4-plus2-remez-2026-11-02'}

def read(p):return json.loads(p.read_text())

def checked(p):
    hashes=read(p.parent/'artifact_hashes.json')
    assert runner.sha(p)==hashes[p.name],p
    return read(p)

def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    assert checked(TABLE/'validation.json')['all_passed']
    rows=checked(TABLE/'interval1_coefficients.json')
    refs={str(TABLE/'interval1_coefficients.json'):runner.sha(TABLE/'interval1_coefficients.json')}
    configs=[]
    for width in [1,2,3,6]:
        cells=[]
        for j in range(6//width):
            if width==1:
                rs=[r for r in rows if r['left']==-4+j]
                cells.append(dict(baseline=dict(merged=rs[0]['hermite']),compensated=rs))
            else:
                folder=SOURCES[width] if width==6 else SOURCES[width]/f'cell_{j:02}'
                assert checked(folder/'validation.json')['all_passed']
                cells.append(checked(folder/'coefficients.json'))
                refs[str(folder/'coefficients.json')]=runner.sha(folder/'coefficients.json')
        for degree in [None,3,4,5,6,7,8,9,10]:
            name=f'H{width}'+('' if degree is None else f'R{degree}')
            cc=[]
            for cell in cells:
                row=cell['baseline'] if degree is None else next(r for r in cell['compensated'] if r['degree']==degree)
                cc.append(row['merged'])
            exp=out/name;exp.mkdir()
            runner.save(exp/'coefficients.json',dict(width=width,degree=degree or 3,hermite_only=degree is None,
                        coordinate='t=(x-cell_left)/width',coefficients=cc,includes_linear_term=True))
            configs.append(dict(id=name,interval=width,cells=6//width,remez_degree=degree,
                                coefficients_sha256=runner.sha(exp/'coefficients.json')))
    ref=runner.DEFAULT_REFERENCE
    baseline=checked(ref/'baseline_erf.json');ids=checked(ref/'token_ids.json')
    assert len(ids)==2185 and sum(len(x)-1 for x in ids)==113711
    for name in ['local_polynomial_ppl.py','local_polynomial_ppl_native.cpp']:
        shutil.copy2(Path(__file__).parent/name,out/name)
    flags=['-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-dynamiclib']
    subprocess.run(['clang++',*flags,str(out/'local_polynomial_ppl_native.cpp'),'-o',str(out/'local.dylib')],check=True)
    plan=dict(cases=configs,scope=[-4,2],endpoints_included=True,internal_boundary='right cell',
              outside='torch.nn.functional.gelu(approximate=none), same as exact baseline',
              reference=str(ref),baseline_ppl=baseline['ppl'],reference_sha256={n:runner.sha(ref/n) for n in ['token_ids.json','baseline_erf.json','manifest.json','run_model.py']},
              source_coefficients=refs,paragraphs=2185,scored_tokens=113711,all_12_layers=True,
              threads_per_process=4,batch_size=1,attention='eager',model_dtype='float32',
              polynomial_dtype='float64',polynomial_output_dtype='float32',quantized=False,
              compiler_flags=flags,source_hashes={n:runner.sha(out/n) for n in ['local_polynomial_ppl.py','local_polynomial_ppl_native.cpp','local.dylib']},
              relative_ppl_formula='100*(candidate_ppl/exact_erf_ppl-1)',
              note='User requested relative PPL table only; no overview modification in this run.')
    runner.save(out/'plan.json',plan);(out/'plan.sha256').write_text(runner.sha(out/'plan.json')+'\n')

class Approx(torch.nn.Module):
    def __init__(self,c,lib):
        super().__init__();self.c=c;self.lib=lib
        self.calls=self.elements=0;self.low=math.inf;self.high=-math.inf
    def forward(self,x):
        assert x.device.type=='cpu' and x.dtype==torch.float32
        a=x.contiguous();y=torch.nn.functional.gelu(a,approximate='none')
        status=self.lib.local_polynomial(a.data_ptr(),y.data_ptr(),a.numel(),self.c['array'].ctypes.data,self.c['degree'],self.c['width'])
        assert status==0
        self.calls+=1;self.elements+=a.numel()
        z=a.numpy();self.low=min(self.low,float(z.min()));self.high=max(self.high,float(z.max()))
        return y

def coefficients(exp):
    c=read(exp/'coefficients.json');c['array']=np.ascontiguousarray(c['coefficients'],dtype=np.float64)
    assert c['array'].shape==(6//c['width'],c['degree']+1)
    return c

def library(out):
    lib=ctypes.CDLL(str(out/'local.dylib'))
    lib.local_polynomial.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_int,ctypes.c_int]
    lib.local_polynomial.restype=ctypes.c_int
    return lib

def kernel_check(c,lib):
    nodes=np.arange(-4,3,c['width'],dtype=np.float32)
    rng=np.random.default_rng(20261102)
    x=np.concatenate([nodes,np.nextafter(nodes,-np.inf),np.nextafter(nodes,np.inf),np.linspace(-4,2,501,dtype=np.float32),rng.uniform(-50,50,200).astype(np.float32)])
    actual=Approx(c,lib)(torch.from_numpy(x)).numpy()
    outside=(x<-4)|(x>2)
    assert np.array_equal(actual[outside],torch.nn.functional.gelu(torch.from_numpy(x),approximate='none').numpy()[outside])
    diffs=[]
    with mp.workdps(100):
        for z,y in zip(x[~outside],actual[~outside]):
            a=mp.mpf(float(z));j=min(int(mp.floor((a+4)/c['width'])),len(c['array'])-1)
            t=(a-(-4+j*c['width']))/c['width']
            cc=[mp.mpf(float(v)) for v in c['array'][j]]
            exact=mp.fsum(v*t**k for k,v in enumerate(cc));rounded=np.float32(float(exact))
            conditioning=float(mp.fsum(abs(v*t**k) for k,v in enumerate(cc)))
            diff=abs(float(y)-float(rounded));bound=abs(float(np.spacing(rounded)))+5e-14*conditioning
            assert diff<=bound,(a,diff,bound)
            diffs.append(diff)
    return dict(passed=True,points=len(x),outside_bitwise_exact=True,max_difference_from_high_precision_binary64_polynomial=max(diffs),
                tolerance='one float32 ULP plus 5e-14 times polynomial absolute term sum',coefficient_refit=False)

def init(out):
    global MODEL,ENCODED,BASELINE,SOURCE,LIB,OUT,PLAN
    OUT=Path(out);PLAN=read(OUT/'plan.json')
    assert runner.sha(OUT/'plan.json')==(OUT/'plan.sha256').read_text().strip()
    ref=Path(PLAN['reference'])
    for n,h in PLAN['reference_sha256'].items():assert runner.sha(ref/n)==h
    for n,h in PLAN['source_hashes'].items():assert runner.sha(OUT/n)==h
    manifest=read(ref/'manifest.json')
    assert torch.__version__==manifest['torch'] and __import__('transformers').__version__==manifest['transformers']
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    MODEL=GPT2LMHeadModel.from_pretrained(runner.verified_model_path(manifest),local_files_only=True,attn_implementation='eager').eval()
    MODEL.requires_grad_(False)
    ids=read(ref/'token_ids.json');BASELINE=read(ref/'baseline_erf.json')
    ENCODED=[dict(input_ids=torch.tensor([x]),attention_mask=torch.ones((1,len(x)),dtype=torch.long)) for x in ids]
    SOURCE=runner.load_module(ref/'run_model.py','local_reference');LIB=library(OUT)

def evaluate(case):
    exp=OUT/case['id'];SOURCE.HERE=exp
    if case['id']=='baseline_control':
        result,_=SOURCE.evaluate(MODEL,ENCODED,None,None,None,None)
        assert result['samples']==BASELINE['samples'],'Exact baseline did not reproduce'
        assert result['ppl']==BASELINE['ppl']
        runner.save(exp/'validation.json',dict(all_passed=True,full_baseline_bitwise_reproduction=True))
        return dict(id='baseline_control',ppl=result['ppl'])
    assert runner.sha(exp/'coefficients.json')==case['coefficients_sha256']
    c=coefficients(exp);runner.save(exp/'kernel_validation.json',kernel_check(c,LIB))
    SOURCE.Hermite=lambda h,cc,ll:Approx(cc,ll)
    print('START '+case['id'],flush=True)
    result,_=SOURCE.evaluate(MODEL,ENCODED,c['width'],(c,),LIB,[r['last_top1'] for r in BASELINE['samples']])
    (exp/f'h{c["width"]}.json').rename(exp/'refined.json')
    nll=math.fsum(r['nll']*r['scored_tokens'] for r in result['samples'] if r['scored_tokens'])/113711
    assert math.exp(nll)==result['ppl']
    assert result['paragraphs']==2185 and result['scored_tokens']==113711
    assert [r['sample'] for r in result['samples']]==list(range(2185))
    row=dict(**case,ppl=result['ppl'],relative_ppl_pct=100*(result['ppl']/BASELINE['ppl']-1),seconds=result['seconds'])
    runner.save(exp/'result.json',row)
    runner.save(exp/'validation.json',dict(all_passed=True,full_loss_recalculated=True,all_12_layers_and_positions_checked=True,source_fingerprint_verified=True))
    print('DONE '+json.dumps(row),flush=True)
    return row

def main(out,workers):
    if not out.exists():prepare(out)
    plan=read(out/'plan.json')
    tasks=[]
    if not (out/'baseline_control'/'validation.json').exists():
        (out/'baseline_control').mkdir(exist_ok=True);tasks.append(dict(id='baseline_control'))
    tasks += [c for c in plan['cases'] if not (out/c['id']/'validation.json').exists()]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),initializer=init,initargs=(str(out),)) as pool:
        futures=[pool.submit(evaluate,c) for c in tasks]
        for f in as_completed(futures):
            row=f.result();print('VERIFIED '+row['id'],flush=True)
            done=[read(out/c['id']/'result.json') for c in plan['cases'] if (out/c['id']/'validation.json').exists()]
            runner.save(out/'progress.json',done)
    assert read(out/'baseline_control'/'validation.json')['all_passed']
    rows=[read(out/c['id']/'result.json') for c in plan['cases']]
    runner.save(out/'results.json',rows)
    lines=['範圍 [-4,2] 使用各組近似；範圍外精確 erf GELU。完整 2,185 段／113,711 計分位置。', '',
           '| 方法 | interval=1（6格） | interval=2（3格） | interval=3（2格） | interval=6（1格） |','|---|---:|---:|---:|---:|']
    for degree in [None,3,4,5,6,7,8,9,10]:
        values=[next(r['relative_ppl_pct'] for r in rows if r['interval']==w and r['remez_degree']==degree) for w in [1,2,3,6]]
        lines.append('| '+('Hermite only' if degree is None else f'Hermite + {degree} 次 Remez')+' | '+' | '.join(f'{v:+.10f}%' for v in values)+' |')
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    runner.save(out/'completion.json',dict(all_passed=True,cases=36,full_baseline_reproduced=True,scope=[-4,2],outside='exact erf GELU'))
    runner.save(out/'artifact_hashes.json',{str(p.relative_to(out)):runner.sha(p) for p in out.rglob('*') if p.is_file() and p.name!='artifact_hashes.json'})
    print('\n'.join(lines),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();main(args.output.resolve(),args.workers)
