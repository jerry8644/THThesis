"""Freeze joint GELU/exp cases and execute one real proof per configuration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from numerics import S,evaluate,save

ROOT=Path(__file__).resolve().parents[2]
BINARY=ROOT/'scripts/gelu_proof_bench/target/release/joint_function_check'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def statement(cells,kind,x):
    rows=[r for r in cells if r['kind']==kind]
    starts=np.array([r['left'] for r in rows])
    j=min(int(np.searchsorted(starts,x,side='right')-1),len(rows)-1)
    assert j>=0
    return dict(kind=kind,x=x,y=evaluate(rows[j],x))


def main(out,extension=False,wide=False):
    sample=np.load(out/'ranges/proof_sample.npz')
    common=[]
    for layer in range(12):
        gelu=sample[f'gelu_{layer}'].reshape(-1)
        for i in np.linspace(0,len(gelu)-1,16,dtype=int):common.append((1,int(np.rint(float(gelu[i])*S))))
        scores=sample[f'scores_{layer}'].astype(np.float64);valid=sample[f'valid_{layer}']
        quantized=np.rint(np.where(valid,scores,0)*S).astype(np.int64)
        maximum=np.max(np.where(valid,quantized,np.iinfo(np.int64).min),axis=-1,keepdims=True)
        shifted=(quantized-maximum)[valid]
        for i in np.linspace(0,len(shifted)-1,16,dtype=int):common.append((2,int(shifted[i])))
    proofroot=out/('proofs_wide' if wide else 'proofs_hermite_tails' if extension else 'proofs');proofroot.mkdir(exist_ok=True)
    save(proofroot/'input_selection.json',dict(sample_sha256=sha(out/'ranges/proof_sample.npz'),
        rule='16 evenly spaced GELU inputs and 16 unmasked attention exp inputs per each of 12 layers; fixed first archived 64-token paragraph',
        exp_preprocessing='round raw scores at 2048 first, subtract row maximum; this preprocessing is outside the circuit',
        common_inputs=common,not_full_model=True))
    manifest=[]
    for h in ([2.,4.] if wide else [1.,.5,.25]):
        for method in (['H_uniform','HR_tails'] if wide else ['H_tails'] if extension else ['H_uniform','HR_uniform','HR_tails']):
            name=f'{method}_h{h:g}';files=[out/f'{kind}_{name}.json' for kind in ['gelu','exp']]
            cells=[]
            for p in files:
                for cell in json.loads(p.read_text())['cells']:
                    cells.append({k:cell[k] for k in ['kind','left','width','coefficients','left_value','right_value']})
            inputs=[statement(cells,k,x) for k,x in common]
            boundary=[]
            for kind in [1,2]:
                group=[c for c in cells if c['kind']==kind];a=group[0]['left'];b=group[-1]['left']+group[-1]['width']
                points=set()
                for cell in group:
                    for edge in [cell['left'],cell['left']+cell['width']]:
                        points.update(x for x in [edge-1,edge,edge+1] if a<=x<=b)
                boundary.extend(statement(cells,kind,x) for x in sorted(points))
            casepath=proofroot/f'{name}.json'
            case=dict(id=name,cells=cells,inputs=inputs,boundary_inputs=boundary)
            if casepath.exists():assert json.loads(casepath.read_text())==case
            else:save(casepath,case)
            entry=dict(id=name,source_hashes={p.name:sha(p) for p in files},case_sha256=sha(casepath),binary_sha256=sha(BINARY))
            manifest.append(entry)
    save(proofroot/'execution_freeze.json',manifest)
    env=dict(os.environ,RAYON_NUM_THREADS='4')
    for entry in manifest:
        name=entry['id'];target=proofroot/name
        assert sha(proofroot/f'{name}.json')==entry['case_sha256'] and sha(BINARY)==entry['binary_sha256']
        if not target.exists():
            with (proofroot/f'{name}.log').open('w') as log:
                subprocess.run([str(BINARY),'prove',str(proofroot/f'{name}.json'),str(target)],check=True,stdout=log,stderr=subprocess.STDOUT,env=env)
        with (proofroot/f'{name}.verify.log').open('w') as log:
            subprocess.run([str(BINARY),'verify',str(target/'public.json'),str(target)],check=True,stdout=log,stderr=subprocess.STDOUT,env=env)
        print(f'{name}: joint proof and separate verifier passed',flush=True)
    save(proofroot/'completion.json',dict(all_passed=True,proof_count=len(manifest),operations_per_proof=len(common),
        same_inputs_for_all_cases=True,cases=manifest))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--hermite-tails',action='store_true');p.add_argument('--wide',action='store_true');args=p.parse_args();main(args.output,args.hermite_tails,args.wide)
