"""Adapt U3 split positions after the frozen three-candidate scan."""
import json,sys
from pathlib import Path
import numpy as np
import run as runner
from append_local_candidate import evaluate
out=Path(sys.argv[1]).resolve()
plan=json.loads((out/'search_plan.json').read_text())
assert plan['parent_id']=='U3' and plan['count_domain']==[-4,2]
base=np.load(runner.ROOT/plan['parent']/'coefficients.npz')['nodes'].tolist()
threshold=abs(json.loads((runner.ROOT/plan['comparison_directory']/'results.json').read_text())[-1]['delta_ppl_pct'])
history=[dict(t=t,id=f'W{i:02d}',delta_ppl_pct=json.loads((out/f'W{i:02d}'/'results.json').read_text())[-1]['delta_ppl_pct']) for i,t in enumerate([.25,.5,.75],1)]
def test(t):
    nodes=base+[round(float(a+t*.25),12) for a in np.arange(-2,2,.25)]
    r=evaluate(out,nodes,f'[-2,2] 每0.25格於比例{t:.8g}加點',f'保留U3全部節點；[-2,2]各0.25格新增左端+t*0.25，t={t:.16g}；其他維持U3。')
    history.append(dict(t=t,id=r['id'],delta_ppl_pct=r['delta_ppl_pct']))
    runner.save(out/'root_search_history.json',history)
    return r
# append evaluator defaults remain compatible with historical Z searches.
if not any(abs(h['delta_ppl_pct'])<threshold for h in history):
    for t in [.05,.95]:
        test(t)
        if abs(history[-1]['delta_ppl_pct'])<threshold:break
for _ in range(16):
    if any(abs(h['delta_ppl_pct'])<threshold for h in history):break
    ordered=sorted(history,key=lambda h:h['t'])
    brackets=[(a,b) for a,b in zip(ordered,ordered[1:]) if a['delta_ppl_pct']*b['delta_ppl_pct']<0]
    if not brackets:raise RuntimeError('No signed crossing; inspect results and choose another region/density family')
    a,b=min(brackets,key=lambda ab:ab[1]['t']-ab[0]['t'])
    fa,fb=a['delta_ppl_pct'],b['delta_ppl_pct']
    t=(a['t']*fb-b['t']*fa)/(fb-fa)
    t=max(a['t']+.1*(b['t']-a['t']),min(b['t']-.1*(b['t']-a['t']),t))
    test(t)
runner.save(out/'root_search_history.json',history)
assert any(abs(h['delta_ppl_pct'])<threshold for h in history)
print('Strict U4 threshold reached',flush=True)
