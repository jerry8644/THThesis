"""Separate within-neuron spread from between-neuron means after gamma control."""
from investigate import *

def main():
    m=GPT2LMHeadModel.from_pretrained(MODEL,local_files_only=True,attn_implementation='eager').eval()
    out=[]
    with torch.inference_mode():
        for split in ['test','validation']:
            for l,b in enumerate(m.transformer.h):
                raw=np.load(OUT/split/f'ln_input_{l:02}.npy',mmap_mode='r')
                x=torch.tensor(np.asarray(raw[np.linspace(0,len(raw)-1,2048,dtype=int)]))
                u=torch.nn.functional.layer_norm(x,(768,),eps=b.ln_2.eps)
                zs={'baseline':b.mlp.c_fc(b.ln_2(x)),
                    'gamma_one_beta_kept':(u+b.ln_2.bias)@b.mlp.c_fc.weight+b.mlp.c_fc.bias}
                r={'split':split,'layer':l}
                for k,z in zs.items():
                    z=z.double()
                    within=float(z.var(0,unbiased=False).mean())
                    between=float(z.mean(0).var(unbiased=False))
                    total=float(z.var(unbiased=False))
                    assert abs(within+between-total)<1e-9
                    r[k]=dict(within_neuron_variance=within,between_neuron_mean_variance=between,pooled_variance=total)
                out.append(r)
    target=OUT/'variance_followup.json'
    if target.exists():assert json.loads(target.read_text())==out
    else:save(target,out)
    print('All 24 layer/split variance decompositions verified.')

if __name__=='__main__':main()
