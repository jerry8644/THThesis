"""Run frozen GELU cases sequentially, preserving raw proofs and RSS traces."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[2]
ORDER=['H1','HR3','H05','HR4','H025','HR5']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p,v):
    Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')


def main(out):
    for name,digest in json.loads((out/'input_freeze.json').read_text()).items():
        assert sha(out/name)==digest,name
    package=ROOT/'scripts/gelu_proof_bench'
    plan=json.loads((out/'plan.json').read_text())
    order=plan.get('order',ORDER)
    binary=package/'target/release/gelu_proof_bench'
    assert binary.exists()
    destination=out/'source/gelu_proof_bench'
    destination.mkdir()
    shutil.copytree(package/'src',destination/'src')
    for name in ['Cargo.toml','Cargo.lock']:
        shutil.copy2(package/name,destination/name)
    shutil.copy2(__file__,out/'source'/Path(__file__).name)
    # Existing data and the initial plan remain immutable after user correction.
    execution=dict(created_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),
        primary_metrics=['proving_seconds','peak_proving_resident_bytes'],
        source_files={str(p.relative_to(out)):sha(p) for p in (out/'source').rglob('*') if p.is_file()},
        binary_sha256=sha(binary), original_plan_sha256=sha(out/'plan.json'),
        metric_amendment_sha256=sha(out/'metric_amendment.json') if (out/'metric_amendment.json').exists() else None,
        order=order, isolation='one fresh process per case, one warmup then three measured repeats; no concurrent cases',
        memory='absolute process resident set, sampled at 5 ms in proving window; includes retained keys, parameters and allocator buffers; sampled peak is not guaranteed instantaneous peak',
        platform=platform.platform(),machine=platform.machine(),
        cpu=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
        system_memory_bytes=int(subprocess.check_output(['sysctl','-n','hw.memsize'],text=True)),
        rustc=subprocess.check_output(['rustc','--version'],text=True).strip(),
        cargo=subprocess.check_output(['cargo','--version'],text=True).strip(),threads=4,
        no_gpu=True, setup='local development KZG parameters shared at the same k; not production ceremony')
    if plan.get('kind') in ['single_cell_proof_extension','multicell_proof_extension']:
        original_params=Path(plan['input_source'])/'params/k15.bin'
        (out/'params').mkdir()
        shutil.copy2(original_params,out/'params/k15.bin')
        execution['shared_original_params_sha256']=sha(original_params)
    save(out/'execution_freeze.json',execution)
    (out/'execution_freeze.sha256').write_text(sha(out/'execution_freeze.json')+'\n')
    (out/'runs').mkdir()
    env={**os.environ,'RAYON_NUM_THREADS':'4'}
    for name in order:
        print(f'START {name}',flush=True)
        command=[str(binary),str(out/f'{name}.json'),str(out/'runs'/name),str(out/'params'),'3']
        with (out/'runs'/f'{name}.log').open('w') as log:
            proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env)
            for line in proc.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
            code=proc.wait()
        if code:
            save(out/'run_failure.json',dict(case=name,exit_code=code,log=str(out/'runs'/f'{name}.log')))
            raise SystemExit(code)
        result=json.loads((out/'runs'/name/'results.json').read_text())
        assert all(r['verified'] for r in result['trials'])
        assert result['operations']==16384
    save(out/'run_complete.json',dict(all_six_completed=len(order)==6,all_cases_completed=True,order=order,
        completed_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    main(p.parse_args().output.resolve())
