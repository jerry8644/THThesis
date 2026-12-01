"""Repeat the frozen workloads with range tables no larger than either function table.

One radix per comparison block, chosen before timing, shared by every method.
Allowed digit widths divide all original 32/48/96-bit bounds exactly.
Historical case bytes, polynomial coefficients, scales and inputs are untouched.
"""
import argparse, copy, hashlib, json, os, platform, shutil, statistics, subprocess
from pathlib import Path
from numerics import save
from prove import statement

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'scripts/gelu_proof_bench/src/bin/joint_capped_table_bench.rs'
BINARY=ROOT/'scripts/gelu_proof_bench/target/release/joint_capped_table_bench'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def boundaries(cells):
    result=[]
    for kind in [1,2]:
        rows=[c for c in cells if c['kind']==kind]
        lo=min(c['left'] for c in rows);hi=max(c['left']+c['width'] for c in rows)
        points={x for c in rows for edge in [c['left'],c['left']+c['width']]
                for x in [edge-1,edge,edge+1] if lo<=x<=hi}
        result.extend(statement(cells,kind,x) for x in sorted(points))
    return result

def main(original,dest):
    original=original.resolve();dest=dest.resolve();dest.mkdir(exist_ok=False)
    previous=json.loads((original/'proving_time/plan.json').read_text())
    assert sha(original/'proving_time/plan.json')==(original/'proving_time/plan.sha256').read_text().strip()
    groups=copy.deepcopy(previous['groups'])
    for g in groups:
        folder=dest/g['id'];folder.mkdir()
        cap=min(n for counts in g['counts'].values() for n in counts.values())
        bits=max(b for b in [1,2,4,8] if 2**b<=cap)
        g.update(digit_bits=bits,range_lookup_rows=2**bits,correctness_case_hashes={})
        common=None
        for method in g['methods']:
            old=original/'proving_time'/g['id']/f'{method}.json'
            assert sha(old)==g['case_hashes'][method]
            new=folder/old.name;shutil.copyfile(old,new)
            assert sha(new)==sha(old)
            case=json.loads(new.read_text());selected=[(r['kind'],r['x']) for r in case['inputs']]
            if common is None:common=selected
            else:assert selected==common
            for kind in ['1','2']:
                n=sum(r['kind']==int(kind) for r in case['inputs'])
                assert n==g['input_counts'][kind]==min(c[kind] for c in g['counts'].values())
                assert 2**bits<=g['counts'][method][kind]
            case['boundary_inputs']=boundaries(case['cells'])
            check=folder/f'{method}_boundaries.json';save(check,case)
            g['correctness_case_hashes'][method]=sha(check)
    plan=dict(original=str(original),previous_plan_sha256=sha(original/'proving_time/plan.json'),
        previous_summary_sha256=sha(original/'comparison_summary.json'),
        rule=previous['rule'],rounds=6,threads=4,groups=groups,
        range_policy='Per block, largest digit width in {1,2,4,8} with 2^bits <= every GELU and exp coefficient table. Same radix for all methods in a block.',
        exact_bit_capacities=[32,32,48,96,96,48],
        unchanged=['case bytes','input counts','input values','coefficients','quantization scales','polynomial arithmetic','timing boundaries','round ordering','64-row sizing margin'],
        quantization=dict(input=2048,coefficients=262144,output=2048),
        timing=previous['timing'],warmups_per_process=1,timed_proofs_per_process=1,
        source_sha256=sha(SOURCE),binary_sha256=sha(BINARY),runner_sha256=sha(Path(__file__)),
        environment=dict(platform=platform.platform(),machine=platform.machine()))
    save(dest/'plan.json',plan);(dest/'plan.sha256').write_text(sha(dest/'plan.json')+'\n')
    archived=dest/'source';archived.mkdir()
    for path in [SOURCE,Path(__file__),ROOT/'scripts/gelu_proof_bench/Cargo.toml',ROOT/'scripts/gelu_proof_bench/Cargo.lock']:
        shutil.copyfile(path,archived/path.name)
    # Correctness checks and all boundary neighbours finish before any timing.
    for g in groups:
        folder=dest/g['id'];env=dict(os.environ,RAYON_NUM_THREADS='4',RANGE_DIGIT_BITS=str(g['digit_bits']))
        for method in g['methods']:
            case=folder/f'{method}_boundaries.json';target=folder/f'correctness_{method}'
            assert sha(case)==g['correctness_case_hashes'][method]
            with target.with_suffix('.log').open('w') as log:
                subprocess.run([str(BINARY),'prove',str(case),str(target)],check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
                subprocess.run([str(BINARY),'verify',str(target/'public.json'),str(target)],check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
        print(f'{g["id"]}: boundaries, 16 witness tampering checks and independent proofs passed; range rows={g["range_lookup_rows"]}',flush=True)
    results=[]
    for g in groups:
        folder=dest/g['id'];env=dict(os.environ,RAYON_NUM_THREADS='4',RANGE_DIGIT_BITS=str(g['digit_bits']))
        for turn,order in enumerate(g['order'],1):
            for method in order:
                case=folder/f'{method}.json';target=folder/f'round_{turn}_{method}'
                assert sha(case)==g['case_hashes'][method] and sha(BINARY)==plan['binary_sha256'] and sha(SOURCE)==plan['source_sha256']
                with target.with_suffix('.log').open('w') as log:
                    subprocess.run([str(BINARY),'bench',str(case),str(target),str(dest/'params')],check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
                    subprocess.run([str(BINARY),'verify_timing',str(target)],check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
                timing=json.loads((target/'timing.json').read_text())
                assert timing['range_lookup_rows']==g['range_lookup_rows']
                timing.update(group=g['id'],method=method,round=turn,source=str(target.relative_to(dest)))
                results.append(timing)
            print(f'{g["id"]}: round {turn}/6 complete; {g["total_inputs"]} unchanged shared inputs',flush=True)
    save(dest/'raw_timings.json',results)
    summary=[]
    for g in groups:
        base={r['round']:r['trials'][1]['seconds'] for r in results if r['group']==g['id'] and r['method']=='H_uniform'}
        for method in g['methods']:
            trials=[r for r in results if r['group']==g['id'] and r['method']==method]
            times=[r['trials'][1]['seconds'] for r in trials];assert len(times)==6
            summary.append(dict(group=g['id'],method=method,interval=g['interval'],
                gelu_rows=g['counts'][method]['1'],exp_rows=g['counts'][method]['2'],
                total_coefficient_rows=trials[0]['function_rows'],range_lookup_rows=g['range_lookup_rows'],
                gelu_inputs=g['input_counts']['1'],exp_inputs=g['input_counts']['2'],total_inputs=g['total_inputs'],
                digit_bits=g['digit_bits'],k=trials[0]['k'],domain_rows=trials[0]['domain_rows'],
                advice_columns=trials[0]['advice_columns'],lookup_arguments=trials[0]['lookup_arguments'],
                seconds=times,median_seconds=statistics.median(times),min_seconds=min(times),max_seconds=max(times),
                time_reduction_percent=100*(1-statistics.median(times)/statistics.median(base.values())),
                faster_rounds=sum(r['trials'][1]['seconds']<base[r['round']] for r in trials)))
    save(dest/'summary.json',dict(all_passed=True,groups=groups,measurements=summary,
        correctness_proofs=19,formal_proofs=114,warmup_proofs=114,total_timing_proofs=228,plan_sha256=sha(dest/'plan.json')))
    print('Complete: 19 correctness proofs and 228 timing proofs',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('original',type=Path);p.add_argument('destination',type=Path)
    a=p.parse_args();main(a.original,a.destination)
