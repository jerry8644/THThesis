"""Measure complete sequential workloads with the frozen, audited packed circuit."""
import sys, os, json, time, hashlib, math, subprocess, statistics
from pathlib import Path
from itertools import product

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT/'output/halo2-small-table-many-inputs-2026-11-18'
OUT = ROOT/'output/halo2-joint-batch-packing-2026-11-18'
BIN = OLD/'frozen_binaries/packed_bounded_table_bench'
METHODS = ['H_uniform','HR_tails']
HS = ['0.25','0.5']

def read(p): return json.loads(p.read_text())
def save(p,value): p.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def measure(stage,h,method,setting,turn):
    b,l,bits = setting
    name = f'{stage}_{h}_{method}_{b}_{l}_{bits}_{turn}'
    run = OUT/'runs'/name
    case = OLD/'cases'/f'{method}_h{h}.json'
    env = dict(os.environ,RANGE_DIGIT_BITS=str(bits),PACKING_LANES=str(l),ALLOW_LARGE_RANGE_TABLE=str(int(bits==8)),RAYON_NUM_THREADS='4')
    with (run.parent/(name+'.log')).open('x') as log:
        for args in [['bench',case,run,OLD/'params',str(b)],['verify_stream',run]]:
            subprocess.run([BIN,*args],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
    t = read(run/'timing.json'); v = read(run/'independent_verification.json')
    assert read(run/'public.json')==read(case)['inputs'] and t['inputs']==10000
    assert t['padded_inputs']==math.ceil(10000/b)*b-10000
    assert v['passed'] and v['warmup_verified'] and all(c['verified'] and c['last_packed_input_output_rejected'] for c in v['checks'])
    assert v['formal_proofs_checked']==math.ceil(10000/b) and t['packing_lanes']==l
    result = dict(name=name,stage=stage,h=h,method=method,batch=b,lanes=l,bits=bits,round=turn,
                  t=t['formal_wall_seconds']+v['valid_verify_seconds'],m=t['process_lifetime_peak_rss_bytes']/2**20,
                  formal=t['formal_wall_seconds'],verify=v['valid_verify_seconds'],keygen=t['keygen_seconds'],
                  proof_bytes=t['total_proof_bytes'],domain=t['domain_rows'],proofs=t['formal_proofs'])
    print(name,round(result['t'],3),round(result['m'],1),flush=True)
    return result

def run(stage,settings,rounds,reason):
    OUT.mkdir(exist_ok=True); (OUT/'runs').mkdir(exist_ok=True)
    path = OUT/'rows.json'; rows=read(path) if path.exists() else []
    plan=OUT/(stage+'_plan.json')
    assert not plan.exists()
    assets=[BIN,Path(__file__),*(OLD/'cases'/f'{m}_h{h}.json' for m,h in product(METHODS,HS)),*(OLD/'params').glob('*.bin')]
    for b,l,bits in {tuple(x) for v in settings.values() for x in v}:
        pre=OLD/'packing'/'correctness'/f'B{bits}_L{l}'/'preflight_evidence.json'
        assert read(pre)['passed'] and read(pre)['binary_sha256']==sha(BIN)
        assets.append(pre)
    save(plan,dict(settings=settings,rounds=rounds,reason=reason,prior_rows_sha256=sha(path) if rows else None,
        primary='per run, all10000 formal production pipeline + valid verification seconds, OS process lifetime highest MiB; three fresh confirmation rounds, median time and maximum memory',
        comparison='For each interval, one TH configuration must beat both fastest YC time and lowest YC memory even when YC attains them separately. Also compare against YC at same memory/time budgets.',
        hashes={str(p):sha(p) for p in assets}))
    for turn in range(rounds):
        for h in HS[::1 if turn%2==0 else -1]:
            options=settings[h]; shift=turn%len(options)
            for index,setting in enumerate(options[shift:]+options[:shift]):
                for m in METHODS[::1 if (turn+index+HS.index(h))%2==0 else -1]:
                    rows.append(measure(stage,h,m,setting,turn+1));save(path,rows)

if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='first':
        initial=[[2500,3,8],[1250,3,8],[1250,3,4],[448,2,4],[960,1,8],[10000,3,8]]
        run(stage,dict.fromkeys(HS,initial),1,'Include previous speed/memory controls and test near power-of-two capacity edges; both methods share all settings.')
    else:
        run(stage,json.loads(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
