"""Freeze and run the same 30,000 central inputs, all-at-once versus serial 192."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

repo=Path(__file__).resolve().parents[2]
out=Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=False)
source=repo/'output/gelu-central-30000-table-size-2026-11-19'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,data): (out/name).write_text(json.dumps(data,indent=2)+'\n')
cases={n:json.loads((source/f'{n}.json').read_text()) for n in ['TH','YC']}
assert cases['TH']['inputs']==cases['YC']['inputs']
assert len(cases['TH']['inputs'])==30000
assert all(x['kind']==1 and abs(x['x'])<6*2**22 for x in cases['TH']['inputs'])
for n,count in [('TH',50),('YC',512)]:
    assert len(cases[n]['cells'])==count
    shutil.copy2(source/f'{n}.json',out/f'{n}.json')
    small=dict(cases[n]);small['inputs']=small['inputs'][:192]
    save(f'check_input_{n}.json',small)
core=repo/'scripts/gelu_proof_bench/src/bin/gelu_central_table_size_bench.rs'
extended=repo/'scripts/gelu_proof_bench/src/bin/gelu_central_stream_bench.rs'
assert extended.read_text().startswith(core.read_text().split('fn main()')[0])
shutil.copy2(extended,out/'engine_source.rs')
shutil.copy2(repo/'scripts/gelu_proof_bench/target/release/gelu_central_stream_bench',out/'engine')
params=repo/'output/gelu-hermite-width-proof-2026-11-03/params/k15.bin'
A=['TH',30000];B=['YC',30000];C=['TH',192];D=['YC',192]
orders=[[A,B,C,D],[D,C,B,A],[B,A,D,C],[C,D,A,B]]
save('plan.json',dict(source=str(source),inputs=30000,batch_sizes=[30000,192],rounds=4,orders=orders,threads=4,warmups_per_process=1,case_hashes={n:sha(out/f'{n}.json') for n in cases},core_hash=sha(core),driver_hash=sha(extended),engine_hash=sha(out/'engine'),params_source_hash=sha(params),time_statistic='Median of 4 runs, sum of create_proof through finalize for all original inputs; padding included',memory_statistic='Maximum of four OS process-lifetime high-water RSS values, including setup/keygen/warmup/full formal stream',scope='Same central-only 50 vs512 tables and original circuit equations; no model inference or circuit equation changes'))
(out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
env=dict(os.environ,RAYON_NUM_THREADS='4')
def call(args,log):
    with (out/log).open('x') as f:subprocess.run([str(out/'engine'),*map(str,args)],env=env,check=True,stdout=f,stderr=subprocess.STDOUT)
call(['prepare',params,out/'params'],'prepare.log')
for n in cases:
    call(['check',out/f'check_input_{n}.json',out/f'check_{n}',out/'params/k15.bin'],f'check_{n}.log')
for r,order in enumerate(orders,1):
    for n,batch in order:
        folder=out/f'round_{r:02}_{n}_{batch}'
        print(f'START {folder.name}',flush=True)
        call(['stream',out/f'{n}.json',folder,out/'params',batch],folder.name+'.log')
        call(['verify_stream',folder],folder.name+'.verify.log')
        d=json.loads((folder/'timing.json').read_text())
        print(f'DONE {folder.name}: {d["total_prove_seconds"]:.4f}s, {d["process_lifetime_peak_rss_bytes"]/2**20:.2f}MiB, all proofs verified',flush=True)
