"""Run a frozen explicit-node plan with a named comparison and optional parent."""
import json,subprocess,sys
from pathlib import Path
import run as runner
out=Path(sys.argv[1]).resolve();plan=json.loads((out/'search_plan.json').read_text())
assert runner.sha(out/'search_plan.json')==(out/'search_plan.sha256').read_text().split()[0]
comparison=json.loads((runner.ROOT/plan['comparison_directory']/'results.json').read_text())[-1]
rows=[]
for item in plan['experiments']:
    assert runner.sha(out/item['nodes_file'])==item['nodes_sha256']
    if 'count_domain' in plan:
        import numpy as np
        requested=np.array(json.loads((out/item['nodes_file']).read_text()))
        original=np.load(runner.ROOT/plan['parent']/'coefficients.npz')['nodes'] if plan.get('parent') else runner.grid(plan.get('outside_width',2),[])
        left,right=plan['count_domain']
        assert np.array_equal(requested[(requested<=left)|(requested>=right)],original[(original<=left)|(original>=right)])
    dest=out/item['id']
    if not (dest/'manifest.json').exists():
        command=[sys.executable,str(runner.HERE/'run.py'),'--nodes',str(out/item['nodes_file']),'--output',str(dest)]
        if plan.get('parent'):command += ['--parent',str(runner.ROOT/plan['parent'])]
        with (out/(item['id']+'.log')).open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert json.loads((dest/'manifest.json').read_text())['status']=='complete'
    with (out/(item['id']+'_audit.log')).open('w') as log:subprocess.run([sys.executable,str(runner.HERE/'audit.py'),str(dest)],stdout=log,stderr=subprocess.STDOUT,check=True)
    metric=json.loads((dest/'results.json').read_text())[-1]
    cells=len(json.loads((dest/'manifest.json').read_text())['table_nodes'])-1
    row=dict(id=item['id'],cells=cells,**metric)
    row['beats_comparison']=abs(row['delta_ppl_pct'])<abs(comparison['delta_ppl_pct'])
    count=cells
    if 'count_domain' in plan:
        left,right=plan['count_domain'];count=int(sum(left<=a<b<=right for a,b in zip(requested,requested[1:])));row['local_cells']=count
    row['meets_goal']=row['beats_comparison'] and count<plan['criterion']['max_cells_exclusive']
    rows.append(row);runner.save(out/'search_results.json',dict(comparison_id=plan['comparison_id'],comparison=comparison,experiments=rows))
    print(json.dumps(row),flush=True)
runner.save(out/'search_complete.json',dict(complete=True,all_audits_passed=True,experiments=len(rows),winners=[r['id'] for r in rows if r['meets_goal']]))
