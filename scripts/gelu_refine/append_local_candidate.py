"""Freeze, evaluate and audit one adaptive candidate inside [-4,2]."""
import json,subprocess,sys,shutil
from pathlib import Path
import numpy as np
import run as runner

def evaluate(out,nodes,title,method):
    out=Path(out).resolve();plan=json.loads((out/'search_plan.json').read_text());data=json.loads((out/'search_results.json').read_text())
    assert runner.sha(out/'search_plan.json')==(out/'search_plan.sha256').read_text().split()[0]
    parent=runner.ROOT/plan['parent'] if plan.get('parent') else None;u1=np.load(parent/'coefficients.npz')['nodes'] if parent else runner.grid(plan.get('outside_width',2),[]);nodes=np.array(sorted(set(nodes)),dtype=float)
    assert set(u1)<set(nodes)
    if plan.get('node_lattice'):assert np.all(nodes/plan['node_lattice']==np.rint(nodes/plan['node_lattice'])), 'Nodes must lie on the frozen lattice'
    assert np.array_equal(nodes[(nodes<=-4)|(nodes>=2)],u1[(u1<=-4)|(u1>=2)])
    local=int(sum(-4<=a<b<=2 for a,b in zip(nodes,nodes[1:])));assert local<48
    for item in plan['experiments']:
        if nodes.tolist()==json.loads((out/item['nodes_file']).read_text()):
            return next(r for r in data['experiments'] if r['id']==item['id'])
    ident=f'{plan.get("id_prefix","Z")}{len(plan["experiments"])+1:02d}';history=out/'plan_history'/f'before_{ident}';history.mkdir(parents=True)
    for name in ['search_plan.json','search_plan.sha256','search_results.json','search_complete.json']:
        if (out/name).exists():shutil.copy2(out/name,history/name)
    f=out/'nodes'/f'{ident}.json';runner.save(f,nodes.tolist())
    plan['experiments'].append(dict(id=ident,sections=[],nodes_file=f'nodes/{ident}.json',nodes_sha256=runner.sha(f),cells=len(nodes)-1,local_cells=local,title=title,method=method,previous_plan_sha256=runner.sha(history/'search_plan.json'),known_results_sha256=runner.sha(history/'search_results.json')))
    runner.save(out/'search_plan.json',plan);(out/'search_plan.sha256').write_text(runner.sha(out/'search_plan.json')+'  search_plan.json\n')
    command=[sys.executable,str(runner.HERE/'run.py'),'--nodes',str(f),'--output',str(out/ident)]
    if parent:command+=['--parent',str(parent)]
    with (out/(ident+'.log')).open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    with (out/(ident+'_audit.log')).open('w') as log:subprocess.run([sys.executable,str(runner.HERE/'audit.py'),str(out/ident)],stdout=log,stderr=subprocess.STDOUT,check=True)
    metric=json.loads((out/ident/'results.json').read_text())[-1];r=dict(id=ident,cells=len(nodes)-1,local_cells=local,**metric)
    r['beats_comparison']=abs(r['delta_ppl_pct'])<abs(data['comparison']['delta_ppl_pct']);r['meets_goal']=r['beats_comparison'] and local<plan['criterion']['max_cells_exclusive']
    data['experiments'].append(r);runner.save(out/'search_results.json',data)
    runner.save(out/'search_complete.json',dict(complete=True,all_audits_passed=True,experiments=len(data['experiments']),winners=[x['id'] for x in data['experiments'] if x['meets_goal']]))
    print(json.dumps(r),flush=True);return r

if __name__=='__main__':
    spec=json.loads(Path(sys.argv[2]).read_text());evaluate(sys.argv[1],spec['nodes'],spec['title'],spec['method'])
