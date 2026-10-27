"""Use full signed PPL to refine one extra node while preserving the parent."""
import json,sys
from pathlib import Path
import numpy as np
import run as runner
from append_local_candidate import evaluate
out=Path(sys.argv[1]).resolve();spec=json.loads((out/'family.json').read_text());plan=json.loads((out/'search_plan.json').read_text())
assert runner.sha(out/'family.json')==(out/'family.sha256').read_text().split()[0]
parent=runner.ROOT/plan['parent'];base=np.load(parent/'coefficients.npz')['nodes'].tolist();h=spec['parent_width'];left,right=spec['dense_domain'];special=spec['special_left']
threshold=abs(json.loads((runner.ROOT/'output/gelu-b0-uniform-fine-2026-10-06/U4/results.json').read_text())[-1]['delta_ppl_pct'])
def nodes(t):return sorted(base+[round(float(a+(h*t if a==special else h/2)),12) for a in np.arange(left,right,h)])
history=[]
for seed in spec['seeds']:
    folder=out/seed['id'];assert json.loads((folder/'audit_validation.json').read_text())['passed']
    assert nodes(seed['t'])==np.load(folder/'coefficients.npz')['nodes'].tolist()
    history.append(dict(t=seed['t'],id=seed['id'],delta_ppl_pct=json.loads((folder/'results.json').read_text())[-1]['delta_ppl_pct']))
def test(t):
    r=evaluate(out,nodes(t),f'{spec["local_cells"]}格，[{special:g},{special+h:g}]內點比例{t:.8g}',f'{plan["parent_id"]}獨立出發；[{left},{right}]各{h}格加中點，唯[{special},{special+h}]加左端+t*{h}，t={t:.16g}；範圍外與全部起點節點不變。')
    history.append(dict(t=t,id=r['id'],delta_ppl_pct=r['delta_ppl_pct']));runner.save(out/'root_search_history.json',history)
runner.save(out/'root_search_history.json',history)
if not any(abs(x['delta_ppl_pct'])<threshold*.8 for x in history):
    for t in spec.get('additional_scan',[.05,.95]):
        if any(abs(x['t']-t)<1e-13 for x in history):continue
        if any(a['delta_ppl_pct']*b['delta_ppl_pct']<0 for a in history for b in history):break
        test(t)
for _ in range(16):
    if any(abs(x['delta_ppl_pct'])<threshold*.8 for x in history):break
    ordered=sorted(history,key=lambda x:x['t']);brackets=[(a,b) for a,b in zip(ordered,ordered[1:]) if a['delta_ppl_pct']*b['delta_ppl_pct']<0]
    if not brackets:raise RuntimeError('No signed crossing in this family; inspect evidence and select another allocation')
    a,b=min(brackets,key=lambda ab:ab[1]['t']-ab[0]['t']);fa,fb=a['delta_ppl_pct'],b['delta_ppl_pct']
    t=(a['t']*fb-b['t']*fa)/(fb-fa);t=max(a['t']+.05*(b['t']-a['t']),min(b['t']-.05*(b['t']-a['t']),t));test(t)
assert any(abs(x['delta_ppl_pct'])<threshold for x in history)
print('Full-evaluation U4 threshold reached',flush=True)
