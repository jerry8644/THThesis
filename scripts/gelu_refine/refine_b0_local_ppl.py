"""Refine a B0-only local split-position family using full signed PPL."""
import json,sys
from pathlib import Path
import numpy as np
import run as runner
from append_local_candidate import evaluate
out=Path(sys.argv[1]).resolve()
plan=json.loads((out/'search_plan.json').read_text())
assert plan['parent'] is None and plan['parent_id']=='B0' and plan['count_domain']==[-4,2]
threshold=abs(json.loads((runner.ROOT/'output/gelu-b0-uniform-fine-2026-10-06/U4/results.json').read_text())[-1]['delta_ppl_pct'])
base=runner.grid(2,[]).tolist()
history=[dict(s=s,id=f'X{i:02d}',delta_ppl_pct=json.loads((out/f'X{i:02d}'/'results.json').read_text())[-1]['delta_ppl_pct']) for i,s in enumerate([0,-.25,.25],1)]
def test(s):
    nodes=base+[round(-1+s,12),round(1+s,12)]
    r=evaluate(out,nodes,f'五格配置，兩內點同移 {s:.8g}',f'保留B0全部偶數節點；僅新增[-1+s,1+s]，s={s:.16g}，其他維持B0。依完整相對PPL縮小正負交界。')
    history.append(dict(s=s,id=r['id'],delta_ppl_pct=r['delta_ppl_pct']))
    runner.save(out/'root_search_history.json',history)
    return r
runner.save(out/'root_search_history.json',history)
if not any(abs(h['delta_ppl_pct'])<threshold*.8 for h in history):
    if not any(a['delta_ppl_pct']*b['delta_ppl_pct']<0 for a in history for b in history):
        for s in [-.5,.5,-.75,.75]:
            test(s)
            if any(a['delta_ppl_pct']*b['delta_ppl_pct']<0 for a in history for b in history):break
for _ in range(18):
    if any(abs(h['delta_ppl_pct'])<threshold*.8 for h in history):break
    ordered=sorted(history,key=lambda h:h['s'])
    brackets=[(a,b) for a,b in zip(ordered,ordered[1:]) if a['delta_ppl_pct']*b['delta_ppl_pct']<0]
    if not brackets:raise RuntimeError('No crossing in five-cell family; choose different cell allocation')
    a,b=min(brackets,key=lambda ab:ab[1]['s']-ab[0]['s'])
    fa,fb=a['delta_ppl_pct'],b['delta_ppl_pct']
    s=(a['s']*fb-b['s']*fa)/(fb-fa)
    s=max(a['s']+.05*(b['s']-a['s']),min(b['s']-.05*(b['s']-a['s']),s))
    test(s)
runner.save(out/'root_search_history.json',history)
assert any(abs(h['delta_ppl_pct'])<threshold for h in history)
print('Five-cell candidate meets all four strict targets',flush=True)
