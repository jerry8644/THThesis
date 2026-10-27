"""Bracket and refine a signed PPL crossing while retaining 18 local cells."""
import json,sys,hashlib
import numpy as np
from pathlib import Path
from append_local_candidate import evaluate
out=Path(sys.argv[1]).resolve()
def candidate(t):
    extra=[a+k/4 for a in [-2,-1,1] for k in [1,2,3]]+[round(t*k/4,12) for k in [1,2,3]]
    return list(range(-64,65))+extra
history=[]
def run(t):
    r=evaluate(out,candidate(t),f'[-4,2] 18格、正側內點縮放 {t:.9g}',f'[-2,0]與[1,2]各interval=0.25；[0,1]內點為t*(0.25,0.5,0.75)，t={t:.16g}；其餘維持U1。依完整PPL有系統地縮小正負值交界。')
    history.append(dict(t=t,id=r['id'],delta_ppl_pct=r['delta_ppl_pct']));(out/'root_search_history.json').write_text(json.dumps(history,indent=2)+'\n');return r['delta_ppl_pct']
a=.2;b=1.;fa=run(a)
# The t=1 endpoint is exactly the already audited N03; do not publish it twice.
known=out.parent/'gelu-u1-nonuniform-2026-10-21/N03'
assert sorted(set(candidate(b)))==np.load(known/'coefficients.npz')['nodes'].tolist()
assert json.loads((known/'audit_validation.json').read_text())['passed']
fb=json.loads((known/'results.json').read_text())[-1]['delta_ppl_pct']
(out/'reused_reference.json').write_text(json.dumps(dict(id='N03',t=1.,directory=str(known),delta_ppl_pct=fb,files={f:hashlib.sha256((known/f).read_bytes()).hexdigest() for f in ['coefficients.npz','results.json','audit_validation.json']}),indent=2)+'\n')
history.append(dict(t=b,id='N03',delta_ppl_pct=fb,reused_existing=True))
if fa*fb>=0:
    print('NO_SIGN_BRACKET',fa,fb,flush=True);sys.exit(2)
threshold=2.591738424984058e-5
proposal=(a*fb-b*fa)/(fb-fa);previous_t=b;previous_f=fb
for iteration in range(12):
    t=proposal
    # Safeguard against tiny endpoint steps while keeping fast interpolation.
    t=max(a+.05*(b-a),min(b-.05*(b-a),t))
    ft=run(t)
    if abs(ft)<threshold*.8:
        print('ALL_STRICT_PPL_TARGETS_REACHED',history[-1],flush=True);break
    if ft*fa<0:b=t;fb=ft
    else:a=t;fa=ft
    proposal=t-ft*(t-previous_t)/(ft-previous_f) if ft!=previous_f else (a+b)/2
    if not a<proposal<b:proposal=(a+b)/2
    previous_t=t;previous_f=ft
else:raise RuntimeError('Refinement budget reached without U4 success')
