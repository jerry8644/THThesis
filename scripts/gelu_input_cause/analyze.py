"""Aggregate and independently audit mechanism diagnostics."""
import csv
from pathlib import Path
import investigate as I
from investigate import np,torch,json,OUT,ROOT,MODEL,REF,save,sha
from transformers import GPT2LMHeadModel
from scipy.special import ndtr

def pool(rows):
    n=sum(r['n'] for r in rows)
    m=sum(r['n']*r['mean'] for r in rows)/n
    return dict(n=n,mean=m,std=float(np.sqrt(sum(r['n']*(r['std']**2+r['mean']**2) for r in rows)/n-m*m)),
                regions=[sum(r['n']*r['regions'][k] for r in rows)/n for k in range(4)],
                negative=sum(r['n']*r['negative'] for r in rows)/n,
                min=min(r['min'] for r in rows),max=max(r['max'] for r in rows))

def main():
    assert (OUT/'execution_complete.json').exists() and (OUT/'followup_complete.json').exists()
    full={p.name:json.loads((p/'statistics.json').read_text()) for p in OUT.iterdir() if p.is_dir() and (p/'statistics.json').exists()}
    assert len(full)==13,len(full)
    summary={k:pool(v) for k,v in full.items()}
    local={s:json.loads((OUT/f'local_{s}.json').read_text()) for s in ['test','validation']}
    follow=json.loads((OUT/'followup_local.json').read_text())
    variants={s:{k:pool([r['variants'][k] for r in rs]) for k in rs[0]['variants']} for s,rs in local.items()}
    for s in variants:
        fs=[r for r in follow if r['split']==s]
        for k in fs[0]['variants']:variants[s][k]=pool([r['variants'][k] for r in fs])
    audit={}
    manifest=json.loads((OUT/'execution_manifest.json').read_text())
    assert manifest['source_sha']==sha(ROOT/'scripts/gelu_input_cause/investigate.py')
    assert manifest['plan_sha']==sha(OUT/'plan.json')
    for k,rs in full.items():
        for r in rs:
            assert r['n']==r['tokens']*3072
            assert sum(q['n'] for q in r['paragraphs'])==r['n']
            assert np.allclose(sum(np.array(q['hist']) for q in r['paragraphs']),r['hist'])
            pp=pool(r['paragraphs'])
            for field in ['mean','std','negative','regions']:assert np.allclose(pp[field],r[field],atol=1e-12),field
        moments=np.load(OUT/k/'neuron_moments.npz')
        for l,r in enumerate(rs):
            m=moments[f'{l}_sum']/r['tokens'];v=moments[f'{l}_sq']/r['tokens']-m*m
            assert abs(m.mean()-r['mean'])<1e-12
            assert np.allclose(np.quantile(np.sqrt(v),[0,.1,.5,.9,1]),r['neuron_std_quantiles'],atol=1e-12)
    audit['all_13_conditions_layer_paragraph_moment_counts']=True
    # Descriptive resampling units are paragraphs, not activation entries.
    bootstrap={}
    for s in local:
        r=full[s];count=np.array([sum(layer['paragraphs'][j]['n'] for layer in r) for j in range(128)])
        hit=np.array([[sum(layer['paragraphs'][j]['n']*layer['paragraphs'][j]['regions'][k] for layer in r) for k in range(4)] for j in range(128)])
        rng=np.random.default_rng(20261111);idx=rng.integers(0,128,(2000,128))
        boot=hit[idx].sum(1)/count[idx].sum(1)[:,None]
        bootstrap[s]=dict(percentile_2_5_97_5=np.quantile(boot,[.025,.975],axis=0).tolist(),
                          paragraph_region_min=(hit/count[:,None]).min(0).tolist(),paragraph_region_max=(hit/count[:,None]).max(0).tolist(),
                          limitation='Descriptive paragraph bootstrap; systematic sample and document dependence do not guarantee population confidence coverage')
    # Independent replay: native hooks and direct NumPy float64 LN+FC, three paragraphs per split.
    model=GPT2LMHeadModel.from_pretrained(MODEL,local_files_only=True,attn_implementation='eager').eval()
    replay=[]
    with torch.inference_mode():
        for s in local:
            path=REF/'token_ids.json' if s=='test' else ROOT/'output/gelu-u1-strategy-replication-2026-10-27/heldout/token_ids.json'
            ids=json.loads(path.read_text());inds=manifest['indices'][s];offsets=np.cumsum([0]+[len(ids[i]) for i in inds])
            for j in [0,63,127]:
                captured={};handles=[]
                for l,b in enumerate(model.transformer.h):
                    def hh(m,args,l=l):captured[l]=args[0].numpy().copy().reshape(-1,3072)
                    handles.append(b.mlp.act.register_forward_pre_hook(hh))
                model.transformer(input_ids=torch.tensor([ids[inds[j]]]),use_cache=False)
                for h in handles:h.remove()
                for l,b in enumerate(model.transformer.h):
                    x=np.load(OUT/s/f'ln_input_{l:02}.npy',mmap_mode='r')[offsets[j]:offsets[j+1]].astype(np.float64)
                    n=(x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+b.ln_2.eps)
                    pred=(n*b.ln_2.weight.numpy().astype(float)+b.ln_2.bias.numpy().astype(float))@b.mlp.c_fc.weight.numpy().astype(float)+b.mlp.c_fc.bias.numpy().astype(float)
                    error=float(np.max(np.abs(pred-captured[l])))
                    assert error<1e-3,error
                    # same Torch module from captured raw states must reproduce tensor exactly
                    actual=b.mlp.c_fc(b.ln_2(torch.tensor(x,dtype=torch.float32))).numpy()
                    assert np.array_equal(actual,captured[l])
                    replay.append(dict(split=s,paragraph=inds[j],layer=l,direct_numpy_max_abs=error,torch_replay_exact=True))
    audit['replay']=replay
    audit['max_direct_numpy_error']=max(r['direct_numpy_max_abs'] for r in replay)
    audit['mean_decomposition_max_residual']=max(abs(r['decomposition']['observed_mean']-sum(r['decomposition'][k] for k in ['projected_shared_mean','projected_beta','fc_bias'])) for s in local.values() for r in s)
    audit['variance_identity_max_abs']=max(r['decomposition']['variance_identity_max_abs'] for s in local.values() for r in s)
    assert audit['mean_decomposition_max_residual']<1e-6
    decomposition={s:{k:float(np.mean([r['decomposition'][k] for r in rs])) for k in ['observed_mean','projected_shared_mean','projected_beta','fc_bias']} for s,rs in local.items()}
    save(OUT/'summary.json',dict(full_forward=summary,local_interventions=variants,decomposition=decomposition,bootstrap=bootstrap))
    save(OUT/'audit.json',audit)
    with (OUT/'comparison.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['scope','split','condition','mean','std','negative','p_minus1_plus1','p_minus2_plus2','p_minus3_plus3','p_minus4_plus2'])
        for k,v in summary.items():w.writerow(['full_forward','',k,v['mean'],v['std'],v['negative'],*v['regions']])
        for s,vs in variants.items():
            for k,v in vs.items():w.writerow(['local_fixed_upstream',s,k,v['mean'],v['std'],v['negative'],*v['regions']])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(13,8.4),layout='constrained')
    mids=(I.EDGES[:-1]+I.EDGES[1:])/2
    for name,label in [('test','Trained: text'),('untrained_11','Untrained: seed 11'),('random_tokens_11','Trained: random tokens')]:
        h=np.sum([r['hist'] for r in full[name]],0)/summary[name]['n']/.1
        axs[0,0].plot(mids,h,label=label)
    axs[0,0].set(xlim=(-5,4),xlabel='GELU input z',ylabel='Density',title='Central mass exists before training')
    axs[0,0].legend(fontsize=8)
    ax=axs[0,1];x=np.linspace(-5,4,1000);phi=np.exp(-x*x/2)/np.sqrt(2*np.pi)
    ax.plot(x,x*ndtr(x),label='GELU');ax.plot(x,abs((-x**4+7*x*x-4)*phi),label='|fourth derivative|')
    ax.axvspan(-4,2,color='gray',alpha=.12);ax.set(xlabel='x',title='Transition region overlaps central inputs');ax.legend(fontsize=8)
    ax=axs[1,0];names=['baseline','remove_fc_bias','remove_shared_normalized_mean','gamma_one_beta_kept','bypass_ln']
    labels=['Original','Remove FC bias','Remove shared mean','Set LN gamma = 1','Bypass LN']
    yy=[100*variants['test'][k]['regions'][3] for k in names]
    ax.barh(labels,yy,color=['#277da8']+['#8bbacb']*4);ax.set(xlim=(0,110),xlabel='Inputs in [-4, 2] (%)',title='Local controls: same upstream states');ax.invert_yaxis()
    for i,y in enumerate(yy):ax.text(y+1,i,f'{y:.1f}%',va='center',fontsize=9)
    ax=axs[1,1];bottom=np.zeros(12)
    for k,label in [('projected_shared_mean','Shared normalized input × weights'),('projected_beta','LN beta × weights'),('fc_bias','FC bias')]:
        vals=np.array([r['decomposition'][k] for r in local['test']]);ax.bar(np.arange(12),vals,bottom=bottom,label=label);bottom+=vals
    ax.set(xlabel='Layer (zero-based)',ylabel='Mean contribution',title='Why the trained center shifts negative',xticks=np.arange(12));ax.legend(fontsize=8,loc='lower right')
    fig.savefig(OUT/'mechanism.png',dpi=170);fig.savefig(OUT/'mechanism.pdf');plt.close(fig)
    save(OUT/'artifact_hashes.json',{str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='artifact_hashes.json'})
    print(json.dumps(dict(audit=audit|{'replay':'72 successful layer checks'},summary=summary,decomposition=decomposition),indent=2))

if __name__=='__main__':main()
