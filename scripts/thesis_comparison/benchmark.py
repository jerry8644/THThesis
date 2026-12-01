"""Table-focused paired timing with count=min(control rows,candidate rows)."""
import argparse,hashlib,itertools,json,os,platform,statistics,subprocess
from pathlib import Path
import numpy as np
from numerics import S,save
from prove import statement

ROOT=Path(__file__).resolve().parents[2]
BINARY=ROOT/'scripts/gelu_proof_bench/target/release/joint_table_bench'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main(out):
    dest=out/'proving_time';dest.mkdir(exist_ok=False)
    src=ROOT/'scripts/gelu_proof_bench/src/bin/joint_function_check.rs'
    timed=src.with_name('joint_table_bench.rs')
    assert src.read_text().split('fn main()')[0]==timed.read_text().split('fn correctness_main()')[0]
    raw=np.load(out/'ranges/proof_sample.npz');gelu=[];exp=[]
    for layer in range(12):
        gelu.extend(np.rint(raw[f'gelu_{layer}'].reshape(-1).astype(np.float64)*S).astype(np.int64).tolist())
        valid=raw[f'valid_{layer}'];scores=raw[f'scores_{layer}'].astype(np.float64)
        q=np.rint(np.where(valid,scores,0)*S).astype(np.int64)
        maximum=np.max(np.where(valid,q,np.iinfo(np.int64).min),axis=-1,keepdims=True)
        exp.extend((q-maximum)[valid].tolist())
    pools={1:gelu,2:exp}
    definitions=[(f'A_h{h:g}','同分割，檢查 Remez',h,['H_uniform','HR_uniform']) for h in [1.,.5,.25]]
    definitions += [(f'B_h{h:g}','合併尾區，加入純 Hermite 對照',h,['H_uniform','H_tails','HR_tails']) for h in [1.,.5,.25]]
    definitions += [(f'C_h{h:g}','合併尾區，中央 interval 2／4',h,['H_uniform','HR_tails']) for h in [2.,4.]]
    groups=[]
    for gid,title,h,methods in definitions:
        groupdir=dest/gid;groupdir.mkdir();cases={};counts={}
        for method in methods:
            cells=[];counts[method]={}
            for kind,n in [('gelu',1),('exp',2)]:
                data=json.loads((out/f'{kind}_{method}_h{h:g}.json').read_text());counts[method][n]=len(data['cells'])
                cells.extend({k:c[k] for k in ['kind','left','width','coefficients','left_value','right_value']} for c in data['cells'])
            cases[method]=cells
        selected_counts={kind:min(v[kind] for v in counts.values()) for kind in [1,2]}
        selected=[]
        for kind,n in selected_counts.items():
            indices=np.linspace(0,len(pools[kind])-1,n,dtype=np.int64)
            assert len(set(indices.tolist()))==n
            selected.extend((kind,int(pools[kind][i])) for i in indices)
        order=list(itertools.permutations(methods)) if len(methods)==3 else [tuple(methods),tuple(methods[::-1])]*3
        case_hashes={}
        for method,cells in cases.items():
            inputs=[statement(cells,k,x) for k,x in selected]
            case=dict(id=f'{gid}_{method}',cells=cells,inputs=inputs,boundary_inputs=[])
            p=groupdir/f'{method}.json';save(p,case);case_hashes[method]=sha(p)
        groups.append(dict(id=gid,title=title,interval=h,methods=methods,counts=counts,
            input_counts=selected_counts,total_inputs=len(selected),order=order,case_hashes=case_hashes,
            common_inputs_sha256=hashlib.sha256(json.dumps(selected).encode()).hexdigest()))
    plan=dict(rule='For each function independently, input_count=min(YC-style uniform Hermite rows, candidate rows). Same inputs within each comparison block. Sum the two function counts for the joint circuit.',
        rounds=6,warmups_per_process=1,timed_proofs_per_process=1,new_process_per_method_per_round=True,
        timing='create_proof through transcript.finalize; excludes setup/keygen/witness creation/verification/writes',
        main_value='median of six formal measurements; show min/max and paired faster-round count',
        range_lookup_rows=256,warning='Reducing coefficient rows does not guarantee reducing the actual circuit domain; common range table and blinding rows may set the minimum size.',
        source_constraints_unchanged=True,original_source_sha256=sha(src),timing_source_sha256=sha(timed),binary_sha256=sha(BINARY),
        runner_sha256=sha(Path(__file__)),input_sample_sha256=sha(out/'ranges/proof_sample.npz'),threads=4,
        environment=dict(platform=platform.platform(),machine=platform.machine()),groups=groups)
    save(dest/'plan.json',plan);(dest/'plan.sha256').write_text(sha(dest/'plan.json')+'\n')
    env=dict(os.environ,RAYON_NUM_THREADS='4');results=[]
    for group in groups:
        gid=group['id'];groupdir=dest/gid
        for turn,order in enumerate(group['order']):
            for method in order:
                p=groupdir/f'{method}.json';assert sha(p)==group['case_hashes'][method] and sha(BINARY)==plan['binary_sha256']
                target=groupdir/f'round_{turn+1}_{method}'
                with target.with_suffix('.log').open('w') as log:
                    subprocess.run([str(BINARY),'bench',str(p),str(target),str((dest/'params').resolve())],check=True,stdout=log,stderr=subprocess.STDOUT,env=env)
                    subprocess.run([str(BINARY),'verify_timing',str(target)],check=True,stdout=log,stderr=subprocess.STDOUT,env=env)
                timing=json.loads((target/'timing.json').read_text());assert all(r['verified'] for r in timing['trials'])
                timing.update(group=gid,method=method,round=turn+1,source=str(target.relative_to(out)))
                results.append(timing)
            print(f'{gid}: round {turn+1}/6 complete; {group["total_inputs"]} shared inputs',flush=True)
    save(dest/'raw_timings.json',results)
    summarized=[]
    for group in groups:
        baseline={r['round']:next(t['seconds'] for t in r['trials'] if not t['warmup']) for r in results if r['group']==group['id'] and r['method']=='H_uniform'}
        base_median=statistics.median(baseline.values())
        for method in group['methods']:
            trials=[r for r in results if r['group']==group['id'] and r['method']==method]
            times=[next(t['seconds'] for t in r['trials'] if not t['warmup']) for r in trials]
            assert len(times)==6
            median=statistics.median(times)
            summarized.append(dict(group=group['id'],title=group['title'],interval=group['interval'],method=method,
                gelu_inputs=group['input_counts'][1],exp_inputs=group['input_counts'][2],total_inputs=group['total_inputs'],
                gelu_rows=group['counts'][method][1],exp_rows=group['counts'][method][2],
                total_coefficient_rows=trials[0]['function_rows'],range_lookup_rows=256,k=trials[0]['k'],domain_rows=trials[0]['domain_rows'],
                seconds=times,median_seconds=median,min_seconds=min(times),max_seconds=max(times),
                time_reduction_percent=100*(1-median/base_median),
                faster_rounds=sum(t<baseline[r['round']] for t,r in zip(times,trials)),formal_proofs=6))
    save(dest/'summary.json',dict(all_passed=True,groups=groups,measurements=summarized,
        warmup_proofs=len(results),formal_proofs=len(results),total_proofs=2*len(results),plan_sha256=sha(dest/'plan.json')))
    print(f'Complete: {len(results)} formal proofs and {len(results)} warmup proofs',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);main(p.parse_args().output)
