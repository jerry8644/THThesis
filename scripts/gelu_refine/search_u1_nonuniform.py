"""Execute the frozen U1 search plan, preserving every full evaluation."""
import json
import subprocess
import sys
from pathlib import Path
import run as runner

def main():
    out=Path(sys.argv[1]).resolve()
    plan=json.loads((out/'search_plan.json').read_text())
    u2=json.loads((runner.ROOT/'output/gelu-b0-uniform-fine-2026-10-06/U2/results.json').read_text())[-1]
    rows=[]
    for item in plan['experiments']:
        dest=out/item['id']
        if not (dest/'manifest.json').exists():
            command=[sys.executable,str(runner.HERE/'run.py'),'--parent',str(runner.ROOT/plan['parent']),'--output',str(dest)]
            command += ['--section='+s for s in item['sections']]
            if 'nodes_file' in item:command += ['--nodes',str(out/item['nodes_file'])]
            with (out/(item['id']+'.log')).open('w') as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        assert json.loads((dest/'manifest.json').read_text())['status']=='complete'
        with (out/(item['id']+'_audit.log')).open('w') as log:
            subprocess.run([sys.executable,str(runner.HERE/'audit.py'),str(dest)],stdout=log,stderr=subprocess.STDOUT,check=True)
        metric=json.loads((dest/'results.json').read_text())[-1]
        nodes=json.loads((dest/'manifest.json').read_text())['table_nodes']
        row=dict(id=item['id'],sections=item['sections'],cells=len(nodes)-1,**metric)
        row['beats_u2']=abs(row['delta_ppl_pct'])<abs(u2['delta_ppl_pct'])
        row['relative_error_reduction_factor']=abs(u2['delta_ppl_pct'])/abs(row['delta_ppl_pct'])
        rows.append(row)
        runner.save(out/'search_results.json',dict(u2=u2,experiments=rows))
        print(json.dumps(row),flush=True)
    runner.save(out/'search_complete.json',dict(complete=True,all_audits_passed=True,experiments=len(rows),winners=[r['id'] for r in rows if r['beats_u2']]))

if __name__=='__main__':main()
