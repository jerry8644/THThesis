"""Reproducible local mechanism tests, separate from approximation benchmarks."""
import os
os.environ['TOKENIZERS_PARALLELISM']='false'
import hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Config

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/gelu-input-cause-2026-11-11'
REF=ROOT/'output/gelu-session-erf-recomputed-2026-10-05-r1/reference'
MODEL=ROOT/'YCThesisRepo-macos/src/models/gpt2'
REGIONS=[(-1,1),(-2,2),(-3,3),(-4,2)]
EDGES=np.linspace(-16,16,321)
torch.set_num_threads(4)

def save(p,v):
    p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(z):
    z=np.asarray(z,dtype=np.float64)
    return dict(n=z.size,mean=float(z.mean()),std=float(z.std()),negative=float((z<0).mean()),
                regions=[float(((z>=a)&(z<=b)).mean()) for a,b in REGIONS],
                min=float(z.min()),max=float(z.max()),hist=np.histogram(z,EDGES)[0].tolist())

class Acc:
    def __init__(self):
        self.rows=[];self.n=0;self.sum=np.zeros(3072);self.sq=np.zeros(3072);self.cube=np.zeros(3072);self.four=np.zeros(3072)
    def add(self,z,paragraph):
        z=z.detach().numpy().reshape(-1,3072).astype(np.float64)
        self.rows.append(dict(paragraph=paragraph,**stats(z),first=stats(z[:1]),rest=stats(z[1:]) if len(z)>1 else None))
        self.n+=len(z);self.sum+=z.sum(0);self.sq+=(z*z).sum(0);self.cube+=(z**3).sum(0);self.four+=(z**4).sum(0)
    def result(self):
        mu=self.sum/self.n;v=np.maximum(self.sq/self.n-mu**2,0)
        skew=(self.cube/self.n-3*mu*self.sq/self.n+2*mu**3)/np.maximum(v,1e-15)**1.5
        kurt=(self.four/self.n-4*mu*self.cube/self.n+6*mu**2*self.sq/self.n-3*mu**4)/np.maximum(v,1e-15)**2
        n=sum(r['n'] for r in self.rows);mean=float(self.sum.sum()/(self.n*3072))
        return dict(tokens=self.n,n=n,mean=mean,std=float(np.sqrt(self.sq.sum()/(self.n*3072)-mean**2)),
                    negative=sum(r['n']*r['negative'] for r in self.rows)/n,
                    regions=[sum(r['n']*r['regions'][k] for r in self.rows)/n for k in range(4)],
                    min=min(r['min'] for r in self.rows),max=max(r['max'] for r in self.rows),
                    hist=np.sum([r['hist'] for r in self.rows],0).tolist(),
                    neuron_mean_quantiles=np.quantile(mu,[0,.1,.5,.9,1]).tolist(),
                    neuron_std_quantiles=np.quantile(np.sqrt(v),[0,.1,.5,.9,1]).tolist(),
                    neuron_skew_quantiles=np.quantile(skew,[.1,.5,.9]).tolist(),
                    neuron_kurtosis_quantiles=np.quantile(kurt,[.1,.5,.9]).tolist(),
                    negative_mean_neuron_fraction=float((mu<0).mean()),paragraphs=self.rows)

def capture(model,ids,indices,name,raw=False):
    path=OUT/name;path.mkdir(exist_ok=True)
    accum=[Acc() for _ in range(12)];xs=[[] for _ in range(12)];handles=[];current=[0]
    for l,block in enumerate(model.transformer.h):
        def pre(m,args,l=l): accum[l].add(args[0],current[0])
        handles.append(block.mlp.act.register_forward_pre_hook(pre))
        if raw:
            def inp(m,args,l=l): xs[l].append(args[0].detach().numpy().reshape(-1,768).copy())
            handles.append(block.ln_2.register_forward_pre_hook(inp))
    started=time.time()
    with torch.inference_mode():
        for j,i in enumerate(indices):
            current[0]=int(i)
            model.transformer(input_ids=torch.tensor([ids[i]]),use_cache=False)
            if (j+1)%32==0: print(name,j+1,'seconds',round(time.time()-started,1),flush=True)
    for h in handles:h.remove()
    res=[a.result() for a in accum]
    save(path/'statistics.json',res)
    np.savez(path/'neuron_moments.npz',**{f'{l}_{k}':getattr(a,k) for l,a in enumerate(accum) for k in ['sum','sq','cube','four']})
    if raw:
        for l in range(12): np.save(path/f'ln_input_{l:02}.npy',np.concatenate(xs[l]))
    return res

def local(model,split):
    results=[]
    for l,block in enumerate(model.transformer.h):
        xall=np.load(OUT/split/f'ln_input_{l:02}.npy',mmap_mode='r')
        ix=np.linspace(0,len(xall)-1,min(2048,len(xall)),dtype=int)
        x=torch.tensor(np.asarray(xall[ix]))
        ln=block.ln_2;fc=block.mlp.c_fc
        u=torch.nn.functional.layer_norm(x,(768,),eps=ln.eps)
        w=fc.weight.detach();b=fc.bias.detach();g=ln.weight.detach();beta=ln.bias.detach()
        a=g[:,None]*w;c=beta@w+b
        v=ln(x);z=fc(v);mu_u=u.mean(0);shared=mu_u@a
        base=stats(z.numpy()); variants={'baseline':base}
        variants['remove_fc_bias']=stats((z-b).numpy())
        variants['remove_ln_beta']=stats(((u*g)@w+b).numpy())
        variants['remove_both_offsets']=stats(((u*g)@w).numpy())
        variants['remove_ln_affine']=stats((u@w+b).numpy())
        variants['remove_shared_normalized_mean']=stats(((u-mu_u)*g@w+c).numpy())
        variants['bypass_ln']=stats((x@w+b).numpy())
        variants['neuron_centered']=stats((z-z.mean(0)).numpy())
        for seed in [11,29,47]:
            gen=torch.Generator().manual_seed(seed)
            perm=torch.randperm(768,generator=gen)
            variants[f'permute_u_{seed}']=stats(((u[:,perm]*g)@w+c).numpy())
            rand=torch.randn(w.shape,generator=gen);rand=rand/torch.linalg.vector_norm(rand,dim=0)*torch.linalg.vector_norm(w,dim=0)
            variants[f'random_w_matched_norm_{seed}']=stats((v@rand+b).numpy())
            ri=torch.randn(u.shape,generator=gen);ri=torch.nn.functional.layer_norm(ri,(768,),eps=ln.eps)
            variants[f'isotropic_u_{seed}']=stats(((ri*g)@w+c).numpy())
        variants['scale_ln_input_10x']=stats(fc(ln(x*10)).numpy())
        variants['scale_ln_input_0.1x']=stats(fc(ln(x*.1)).numpy())
        # Independent double arithmetic identities and exact covariance decomposition.
        ud=u.double();ad=a.double();zd=ud@ad+c.double()
        reconmax=float((zd-z.double()).abs().max())
        cov=(ud-ud.mean(0)).T@(ud-ud.mean(0))/len(ud)
        predvar=(ad*(cov@ad)).sum(0)
        directvar=zd.var(0,unbiased=False)
        iso=(ad*ad).sum(0)
        diag=(ad*ad*cov.diag()[:,None]).sum(0)
        evals=torch.linalg.eigvalsh(cov)
        mu_z=z.mean(0).double();sd_z=z.double().std(0,unbiased=False)
        gaussian=[]
        for lo,hi in REGIONS:
            cdf=lambda t: .5*(1+torch.erf(t/math.sqrt(2)))
            gaussian.append(float((cdf((hi-mu_z)/sd_z)-cdf((lo-mu_z)/sd_z)).mean()))
        row=dict(layer=l,tokens=len(x),variants=variants,
                 decomposition=dict(observed_mean=base['mean'],projected_shared_mean=float(shared.mean()),
                                    projected_beta=float((beta@w).mean()),fc_bias=float(b.mean()),
                                    shared_mean_norm=float(mu_u.norm()),mean_normalized_norm=float(u.norm(dim=1).mean()),
                                    ln_gamma_quantiles=np.quantile(g.numpy(),[0,.1,.5,.9,1]).tolist(),
                                    weight_column_norm_quantiles=np.quantile(w.norm(dim=0).numpy(),[0,.1,.5,.9,1]).tolist(),
                                    reconstruction_max_abs=reconmax,
                                    variance_identity_max_abs=float((predvar-directvar).abs().max()),
                                    mean_neuron_variance=float(directvar.mean()),isotropic_variance=float(iso.mean()),
                                    diagonal_variance=float(diag.mean()),cov_effect_ratio=float(directvar.mean()/diag.mean()),
                                    covariance_effective_rank=float(evals.sum()**2/(evals**2).sum()),
                                    top10_covariance_fraction=float(evals[-10:].sum()/evals.sum()),
                                    gaussian_neuron_mixture_regions=gaussian),
                 shared_mean_quantiles=np.quantile(shared.numpy(),[0,.1,.5,.9,1]).tolist(),
                 projected_beta_quantiles=np.quantile((beta@w).numpy(),[0,.1,.5,.9,1]).tolist(),
                 fc_bias_quantiles=np.quantile(b.numpy(),[0,.1,.5,.9,1]).tolist())
        assert reconmax<1e-3
        assert row['decomposition']['variance_identity_max_abs']<1e-9
        results.append(row)
        save(OUT/f'local_{split}.json',results)
        print('local',split,l,'mean',base['mean'],'regions',base['regions'],'components',row['decomposition']['projected_shared_mean'],row['decomposition']['projected_beta'],float(b.mean()),flush=True)
    return results

def main():
    manifest=json.loads((REF/'manifest.json').read_text())
    for name,digest in manifest['model_files'].items(): assert sha(MODEL/name)==digest,name
    datafiles=dict(test=REF/'token_ids.json',validation=ROOT/'output/gelu-u1-strategy-replication-2026-10-27/heldout/token_ids.json')
    datasets={k:json.loads(p.read_text()) for k,p in datafiles.items()}
    indices={k:np.linspace(0,len(ids)-1,128,dtype=int).tolist() for k,ids in datasets.items()}
    save(OUT/'execution_manifest.json',dict(model_files=manifest['model_files'],source_sha=sha(Path(__file__)),plan_sha=sha(OUT/'plan.json'),torch=torch.__version__,indices=indices,data_sha={k:sha(p) for k,p in datafiles.items()},histogram_edges=EDGES.tolist(),regions=REGIONS))
    model=GPT2LMHeadModel.from_pretrained(MODEL,local_files_only=True,attn_implementation='eager').eval()
    with torch.inference_mode():
        for split,ids in datasets.items():
            if not (OUT/split/'statistics.json').exists():capture(model,ids,indices[split],split,True)
            if not (OUT/f'local_{split}.json').exists():local(model,split)
    class Exact(torch.nn.Module):
        def forward(self,x):return torch.nn.functional.gelu(x,approximate='none')
    for block in model.transformer.h:block.mlp.act=Exact()
    for split,ids in datasets.items():
        if not (OUT/f'erf_{split}'/'statistics.json').exists():capture(model,ids,indices[split],f'erf_{split}')
    del model
    for seed in [11,29,47]:
        name=f'untrained_{seed}'
        if (OUT/name/'statistics.json').exists():continue
        torch.manual_seed(seed)
        config=GPT2Config.from_pretrained(MODEL);config._attn_implementation='eager'
        model=GPT2LMHeadModel(config).eval()
        capture(model,datasets['test'],indices['test'],name)
        del model
    save(OUT/'execution_complete.json',dict(complete=True,source_sha=sha(Path(__file__))))

if __name__=='__main__':main()
