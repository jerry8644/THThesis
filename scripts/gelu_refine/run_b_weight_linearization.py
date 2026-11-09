"""Run frozen cases with bounded parallelism; never overwrite completed samples."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys

p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
out=a.output.resolve();plan=json.loads((out/'plan.json').read_text())
assert json.loads((out/'audit/kernel.json').read_text())['passed']
(out/'logs').mkdir(exist_ok=True)
def run(task):
    split,case=task
    dest=out/split/case
    if (dest/'validation.json').exists():return split,case,'existing'
    assert not dest.exists(),f'Incomplete experiment must be inspected first: {dest}'
    with (out/'logs'/f'{split}_{case}.log').open('x') as log:
        subprocess.run([sys.executable,str(out/'b_weight_linearization.py'),'evaluate',str(out),'--case',case,'--split',split],stdout=log,stderr=subprocess.STDOUT,check=True,
                       env={**__import__('os').environ,'PYTHONPATH':str(Path(__file__).parent.resolve())})
    return split,case,'complete'
with ThreadPoolExecutor(max_workers=a.workers) as pool:
    for phase in [[(s,'exact_erf') for s in ['test','validation']],[(s,c['id']) for c in plan['cases'] if c['id']!='exact_erf' for s in ['test','validation']]]:
        futures=[pool.submit(run,task) for task in phase]
        for f in as_completed(futures):print('VERIFIED',*f.result(),flush=True)
print('ALL FULL-DATA CASES COMPLETE',flush=True)
