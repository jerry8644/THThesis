"""Independent model probes, numeric checks, and asymmetric-grid checks."""
import argparse, ctypes, importlib.util, json, math
from pathlib import Path
import numpy as np
import mpmath as mp
import torch
from huggingface_hub import snapshot_download
from transformers import GPT2LMHeadModel
import run as runner

class Direct(torch.nn.Module):
    def __init__(self,nodes):
        super().__init__(); self.nodes=torch.tensor(nodes,dtype=torch.float64)
        with mp.workdps(90):
            self.values=torch.tensor([float(mp.mpf(float(x))*mp.erfc(-mp.mpf(float(x))/mp.sqrt(2))/2) for x in nodes],dtype=torch.float64)
            self.slopes=torch.tensor([float(mp.erfc(-mp.mpf(float(x))/mp.sqrt(2))/2+mp.mpf(float(x))*mp.exp(-mp.mpf(float(x))**2/2)/mp.sqrt(2*mp.pi)) for x in nodes],dtype=torch.float64)
    def forward(self,x):
        z=x.double();j=torch.searchsorted(self.nodes,z,right=True)-1;j=j.clamp(max=len(self.nodes)-2)
        h=self.nodes[j+1]-self.nodes[j];t=(z-self.nodes[j])/h;u=1-t
        return (u*u*(1+2*t)*self.values[j]+t*u*u*h*self.slopes[j]+t*t*(3-2*t)*self.values[j+1]-t*t*u*h*self.slopes[j+1]).float()

def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);args=p.parse_args();out=args.output
    manifest=json.loads((out/'manifest.json').read_text());ref=Path(manifest['reference_directory'])
    hashes=json.loads((ref/'artifact_hashes.json').read_text())
    for name in ['token_ids.json','baseline_erf.json',f'h{manifest["base_width"]:g}.json']:
        assert runner.sha(ref/name)==hashes[name],name
    coeff=np.load(out/'coefficients.npz'); nodes=coeff['nodes']
    parent_nodes=np.load(out/'parent_coefficients.npz')['nodes'] if manifest.get('parent_directory') else None
    previous=parent_nodes if parent_nodes is not None else runner.grid(manifest['base_width'],[])
    if manifest.get('refinement_mode')=='explicit_nodes':
        assert runner.sha(out/'requested_nodes.json')==manifest['requested_nodes_sha256']
        requested=json.loads((out/'requested_nodes.json').read_text())
        assert nodes.tolist()==requested==manifest['table_nodes']
        assert np.isfinite(nodes).all() and np.all(np.diff(nodes)>0)
        assert nodes[0]==previous[0]==-64 and nodes[-1]==previous[-1]==64
        assert set(previous)<set(nodes) and 0 in nodes
    else:
        assert np.array_equal(nodes,runner.grid(manifest['base_width'],manifest['sections'],parent_nodes))
        sections=[tuple(map(float,s.split(':'))) for s in manifest['sections']]
        unchanged=lambda x:all(not a<x<b for a,b,_ in sections)
        assert np.array_equal([x for x in nodes if unchanged(x)],[x for x in previous if unchanged(x)])
    if parent_nodes is not None:
        for name,digest in manifest['parent_files'].items():assert runner.sha(out/name)==digest
    lib=ctypes.CDLL(str(out.resolve()/'hermite.dylib'));lib.hermite.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p];lib.hermite.restype=ctypes.c_int
    source=runner.load_module(ref/'run_model.py','helpers')
    tests=[]
    tests.append(dict(actual_experiment=True,check=runner.validate(nodes,(coeff['values'],coeff['cell_slopes']),lib,source)))
    for sections in [[],['-2:0:0.5'],['0:2:0.25'],['-4:-2:1','0:2:0.5']]:
        grid=runner.grid(2,sections);c=runner.coefficients(grid,source)
        tests.append(dict(sections=sections,check=runner.validate(grid,c,lib,source)))
    bad=['-2:0:0','-2:0:3','-1:0:0.5','-2:0:0.3','-66:0:1']
    for spec in bad:
        try: runner.grid(2,[spec])
        except (AssertionError,ValueError,ZeroDivisionError): pass
        else: raise AssertionError(spec)
    try: runner.grid(2,['-2:2:1','0:2:0.5'])
    except AssertionError: pass
    else: raise AssertionError('Overlapping sections accepted')
    # Independent direct Hermite quadrature with locally discovered roots.
    stats=json.loads((out/'integration_validation.json').read_text()); errors=[]
    with mp.workdps(75):
        for row in stats:
            a,b=mp.mpf(row['left']),mp.mpf(row['right']);h=b-a
            f=lambda x:x*mp.erfc(-x/mp.sqrt(2))/2
            d=lambda x:mp.diff(f,x)
            ya,yb,ma,mb=f(a),f(b),d(a),d(b)
            def residual(x):
                t=(x-a)/h;u=1-t
                return f(x)-(u*u*(1+2*t)*ya+t*u*u*h*ma+t*t*(3-2*t)*yb-t*t*u*h*mb)
            cuts=[a];samples=[a+h*i/128 for i in range(1,128)]
            for l,r in zip(samples,samples[1:]):
                if residual(l)*residual(r)<0:
                    for _ in range(200):
                        m=(l+r)/2
                        if residual(l)*residual(m)>0:l=m
                        else:r=m
                    cuts.append((l+r)/2)
            cuts.append(b)
            oracle=mp.fsum(mp.quad(lambda x:abs(residual(x)),[l,r]) for l,r in zip(cuts,cuts[1:]))/h
            error=abs(oracle-mp.mpf(row['uniform_interval_mae']))/oracle
            assert error<mp.mpf('1e-35'),(a,b,error);errors.append(float(error))
    baseline=json.loads(((out/'comparison_baseline.json') if manifest.get('metric_baseline_directory') else (out/'reference_baseline_erf.json')).read_text());variant=json.loads((out/'refined.json').read_text())
    samples=variant['samples'];nll=math.fsum(r['nll']*r['scored_tokens'] for r in samples if r['scored_tokens'])/sum(r['scored_tokens'] for r in samples)
    assert math.exp(nll)==variant['ppl']
    matches=sum(a['last_top1']==b['last_top1'] for a,b in zip(samples,baseline['samples']));assert matches==variant['matching_paragraphs']
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    model=GPT2LMHeadModel.from_pretrained(runner.verified_model_path(json.loads((ref/'manifest.json').read_text())),local_files_only=True,attn_implementation='eager').eval()
    for block in model.transformer.h:block.mlp.act=Direct(nodes)
    ids=json.loads((out/'reference_token_ids.json').read_text()); probes=[]
    with torch.inference_mode():
        for i in [0,1,100,500,967,1000,2184]:
            x=torch.tensor([ids[i]]);logits=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits
            top=int(logits[0,-1].argmax());assert top==samples[i]['last_top1']
            loss=None if len(ids[i])==1 else float(torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),x[:,1:].reshape(-1)))
            diff=0 if loss is None else abs(loss-samples[i]['nll']);assert diff<5e-5
            probes.append(dict(sample=i,top1_equal=True,nll_difference=diff))
    runner.save(out/'audit_validation.json',dict(passed=True,reference_hashes_verified=True,exact_requested_grid=True,asymmetric_kernel_checks=tests,invalid_grid_checks_passed=True,independent_integrated_cells=len(stats),maximum_relative_integral_difference=max(errors),model_metrics_recomputed=True,independent_model_probes=probes))
    print('AUDIT PASSED',flush=True)
if __name__=='__main__':main()
