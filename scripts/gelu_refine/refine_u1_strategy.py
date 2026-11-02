"""Single-node U1 strategy replication on a frozen 1/65536 lattice."""
import json,math,sys
from pathlib import Path
import numpy as np
import run as runner
from append_local_candidate import evaluate
out=Path(sys.argv[1]).resolve();protocol=json.loads((out/'protocol.json').read_text());assert runner.sha(out/'protocol.json')==(out/'protocol.sha256').read_text().split()[0]
assert protocol['node_lattice']==1/65536 and protocol['local_cells']==11
base=np.load(runner.ROOT/'output/gelu-b0-all-interval1-2026-10-06/coefficients.npz')['nodes'].tolist();history=[]
def grid(k):return sorted(base+[a+.5 for a in [-3,-2,0,1]]+[-1+k/65536])
def info(ident,k):
    folder=out/ident;r=json.loads((folder/'results.json').read_text())[-1];actual=np.load(folder/'coefficients.npz')['nodes'];assert actual.tolist()==grid(k);assert json.loads((folder/'audit_validation.json').read_text())['passed']
    variant=json.loads((folder/'refined.json').read_text());baseline=json.loads((folder/'reference_baseline_erf.json').read_text());loss=math.fsum((a['nll']-b['nll'])*a['scored_tokens'] for a,b in zip(variant['samples'],baseline['samples']) if a['scored_tokens'])/113711
    return dict(id=ident,k=k,t=k/65536,delta_mean_loss=loss,delta_ppl_pct=r['delta_ppl_pct'])
for ident,k in [('C01',32768),('C02',8192)]:history.append(info(ident,k))
def trial(k,role='root refinement'):
    known=next((x for x in history if x['k']==k),None)
    if known:return known
    assert 0<k<65536
    assert len(json.loads((out/'search_plan.json').read_text())['experiments'])<protocol['maximum_new_candidates']
    r=evaluate(out,grid(k),f'11格，[-1,0]內點{k}/65536',f'U1獨立出發；四個固定中點-2.5、-1.5、0.5、1.5；[-1,0]內點=-1+{k}/65536；角色：{role}；全部節點固定1/65536刻度。')
    h=info(r['id'],k);h['role']=role;history.append(h);runner.save(out/'root_search_history.json',history);return h
runner.save(out/'root_search_history.json',history)
if not any(a['delta_mean_loss']*b['delta_mean_loss']<0 for a in history for b in history):
    for k in [57344,4096,61440]:
        trial(k,'additional signed bracket scan')
        if any(a['delta_mean_loss']*b['delta_mean_loss']<0 for a in history for b in history):break
threshold=protocol['stretch_target_abs_relative_ppl_pct']*.9
previous=history[-2]
for _ in range(14):
    best=min(history,key=lambda x:abs(x['delta_ppl_pct']))
    if abs(best['delta_ppl_pct'])<threshold:break
    ordered=sorted(history,key=lambda x:x['k']);brackets=[(a,b) for a,b in zip(ordered,ordered[1:]) if a['delta_mean_loss']*b['delta_mean_loss']<0]
    if not brackets:raise RuntimeError('No sign bracket; retain results and revise the frozen protocol before further search')
    a,b=min(brackets,key=lambda ab:ab[1]['k']-ab[0]['k']);last=history[-1]
    if last['delta_mean_loss']!=previous['delta_mean_loss']:
        proposal=last['k']-last['delta_mean_loss']*(last['k']-previous['k'])/(last['delta_mean_loss']-previous['delta_mean_loss'])
    else:proposal=float('nan')
    if not (a['k']<proposal<b['k']):proposal=(a['k']*b['delta_mean_loss']-b['k']*a['delta_mean_loss'])/(b['delta_mean_loss']-a['delta_mean_loss'])
    guard=max(1,int((b['k']-a['k'])*.05));k=max(a['k']+guard,min(b['k']-guard,int(round(proposal))))
    if k in {h['k'] for h in history}:k=(a['k']+b['k'])//2
    if k in {h['k'] for h in history}:break
    previous=last;trial(k)
best=min(history,key=lambda x:abs(x['delta_ppl_pct']))
# Inspect nearby implementable positions BEFORE any heldout candidate evaluation.
for k in [best['k']-1,best['k']+1]:
    if 0<k<65536:trial(k,'one-lattice-step stability probe before heldout freeze')
best=min(history,key=lambda x:abs(x['delta_ppl_pct']));folder=out/best['id'];assert abs(best['delta_ppl_pct'])<2.591738424984058e-5
freeze=dict(directory=str(folder),id=best['id'],parameter_k=best['k'],local_cells=11,node_lattice=1/65536,coefficients_sha256=runner.sha(folder/'coefficients.npz'),requested_nodes_sha256=runner.sha(folder/'requested_nodes.json'),search_results_sha256=runner.sha(out/'search_results.json'),search_plan_sha256=runner.sha(out/'search_plan.json'),protocol_sha256=runner.sha(out/'protocol.json'),calibration_relative_ppl_pct=best['delta_ppl_pct'],heldout_results_not_inspected=True,no_retuning_after_heldout=True,created_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat())
runner.save(out/'candidate_freeze.json',freeze);(out/'candidate_freeze.sha256').write_text(runner.sha(out/'candidate_freeze.json')+'  candidate_freeze.json\n');print('FROZEN_FOR_HELDOUT',json.dumps(freeze),flush=True)
