"""Run a bounded number of independent condition partitions, then verify/merge.

Each worker preserves batch size one and independently passes its zero gate.
No formal run is started merely by importing this module.
"""
import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from core import assigned_conditions, condition_id, conditions
from run import DEFAULT_EPSILONS, save, sha, write_reports


def merge(out, workers):
    folders = [out / f'worker-{i}' for i in range(workers)]
    manifests = [json.loads((p/'manifest.json').read_text()) for p in folders]
    base = manifests[0]
    varying = {'shard_index', 'condition_count', 'assigned_conditions'}
    signature = lambda m: {k:v for k,v in m.items() if k not in varying}
    if any(signature(m) != signature(base) for m in manifests):
        raise AssertionError('Worker model/data/source/settings differ')
    reference = json.loads((folders[0]/'reference.json').read_text())
    ref_top = np.load(folders[0]/'reference_top1.npy')
    all_rows = {}
    zero_id = condition_id(0, 'none', None)
    for index, (folder, manifest) in enumerate(zip(folders, manifests)):
        state = json.loads((folder/'status.json').read_text())
        if state['state'] != 'completed' or manifest['shard_index'] != index:
            raise AssertionError('Worker has not completed its assigned partition')
        local_ref = json.loads((folder/'reference.json').read_text())
        if any(local_ref[k] != reference[k] for k in ('nll_sum','count','window_nll_sums')):
            raise AssertionError('Worker references differ')
        if not np.array_equal(np.load(folder/'reference_top1.npy'), ref_top):
            raise AssertionError('Worker reference Top1 predictions differ')
        expected = {condition_id(*c) for c in assigned_conditions(base['epsilons'], index, workers)}
        paths = {p.stem:p for p in (folder/'conditions').glob('*.json')}
        if set(paths) != expected:
            raise AssertionError('Worker has missing or unexpected conditions')
        hashes = json.loads((folder/'artifact_hashes.json').read_text())
        if any(sha(folder/name) != digest for name,digest in hashes.items()):
            raise AssertionError('Worker artifact fingerprint mismatch')
        for name,path in paths.items():
            row = json.loads(path.read_text())
            if condition_id(row['epsilon'],row['mode'],row['seed']) != name or row['count'] != base['valid_positions']:
                raise AssertionError('Condition identity/coverage mismatch')
            if len(row['layer_audits']) != 12:
                raise AssertionError('Missing GELU layer audit')
            for layer, audit in enumerate(row['layer_audits']):
                exact_error = Fraction(audit['max_actual_error']) + Fraction(audit['max_actual_error_residual'])
                if audit['layer'] != layer or audit['calls'] != base['window_count'] or exact_error > Fraction(row['epsilon']):
                    raise AssertionError('Layer audit violates experiment requirements')
            if name == zero_id:
                if not row.get('zero_validation_passed') or row['ppl_relative_change_pct'] != 0 or row['top1_match_pct'] != 100:
                    raise AssertionError('Zero gate not passed')
                if name in all_rows:
                    previous = json.loads(all_rows[name].read_text())
                    for key in ('nll_sum','window_nll_sums','layer_audits','max_actual_local_error_components'):
                        if previous[key] != row[key]:
                            raise AssertionError('Zero condition differs across workers')
                    continue
            elif name in all_rows:
                raise AssertionError('Duplicate nonzero condition')
            all_rows[name] = path
    if set(all_rows) != {condition_id(*c) for c in conditions(base['epsilons'])}:
        raise AssertionError('Combined study is incomplete')
    (out/'conditions').mkdir(exist_ok=True)
    for name,path in all_rows.items():
        shutil.copy2(path,out/'conditions'/f'{name}.json')
    for name in ('reference.json','reference_top1.npy','token_ids.npy','windows.json'):
        shutil.copy2(folders[0]/name,out/name)
    manifest = dict(base, shard_index='combined', condition_count=len(all_rows),
                    assigned_conditions=[condition_id(*c) for c in conditions(base['epsilons'])],
                    worker_manifests={str((p/'manifest.json').relative_to(out)):sha(p/'manifest.json') for p in folders},
                    merge_validation='Worker references exactly equal; zero deduplicated; complete disjoint nonzero coverage')
    save(out/'manifest.json',manifest)
    write_reports(out,manifest)
    artifacts = list(out.iterdir()) + list((out/'conditions').glob('*.json'))
    save(out/'artifact_hashes.json',{str(p.relative_to(out)):sha(p) for p in sorted(artifacts)
          if p.is_file() and p.name not in ('status.json','launch.json','artifact_hashes.json')})
    return len(all_rows)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,choices=[1,2],default=2)
    parser.add_argument('--native-threads',type=int,default=4)
    parser.add_argument('--epsilons',type=float,nargs='+',default=DEFAULT_EPSILONS)
    parser.add_argument('--smoke-tokens',type=int,default=0)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if not 1 <= args.native_threads <= 256:
        parser.error('native-threads must be between 1 and 256')
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=args.resume)
    config=dict(workers=args.workers,native_threads=args.native_threads,epsilons=args.epsilons,
                smoke_tokens=args.smoke_tokens)
    config_file=out/'parallel_config.json'
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise RuntimeError('Parallel resume settings differ')
    save(config_file,config)
    processes=[]
    streams=[]
    started=time.monotonic()
    try:
        for i in range(args.workers):
            destination=out/f'worker-{i}'
            cmd=[sys.executable,'-u',str(Path(__file__).with_name('run.py')),'--output',str(destination),
                 '--shard-index',str(i),'--shard-count',str(args.workers),
                 '--epsilons',*[repr(e) for e in args.epsilons]]
            if args.smoke_tokens:
                cmd += ['--smoke-tokens',str(args.smoke_tokens)]
            if args.resume and destination.exists():
                cmd += ['--resume']
            env=dict(os.environ,GPT2_BOUNDED_THREADS=str(args.native_threads))
            stream=(out/f'worker-{i}.log').open('a' if args.resume else 'x')
            streams.append(stream)
            processes.append(subprocess.Popen(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT,
                                              stdin=subprocess.DEVNULL))
        save(out/'launch.json',dict(parent_pid=os.getpid(),worker_pids=[p.pid for p in processes],config=config))
        while True:
            states=[]
            for i,process in enumerate(processes):
                state_path=out/f'worker-{i}'/'status.json'
                state=json.loads(state_path.read_text()) if state_path.exists() else {'state':'starting'}
                states.append(dict(worker=i,pid=process.pid,exit_code=process.poll(),progress=state))
                if process.poll() not in (None,0):
                    raise RuntimeError(f'Worker {i} failed; inspect worker-{i}.log')
            save(out/'status.json',dict(state='running',workers=states,
                 completed_nonzero_conditions=sum(len([p for p in (out/f'worker-{i}'/'conditions').glob('*.json') if p.stem != condition_id(0,'none',None)]) for i in range(args.workers)),
                 total_unique_conditions=1+12*len(args.epsilons),elapsed_seconds=time.monotonic()-started))
            if all(p.poll()==0 for p in processes):
                break
            time.sleep(5)
        count=merge(out,args.workers)
        save(out/'status.json',dict(state='completed',completed_conditions=count,
             smoke_only=bool(args.smoke_tokens),elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()
        save(out/'status.json',dict(state='failed',error=str(exc)))
        raise
    finally:
        for stream in streams:
            stream.close()


if __name__=='__main__':
    main()
