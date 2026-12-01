"""Follow-up tests frozen after observing initial decomposition, not a blind plan."""
import investigate as I
from investigate import torch,np,json,OUT,MODEL,REF,ROOT,stats,save,sha
from transformers import GPT2LMHeadModel

def main():
    model=GPT2LMHeadModel.from_pretrained(MODEL,local_files_only=True,attn_implementation='eager').eval()
    rows=[]
    with torch.inference_mode():
        for split in ['test','validation']:
            for l,block in enumerate(model.transformer.h):
                raw=np.load(OUT/split/f'ln_input_{l:02}.npy',mmap_mode='r')
                x=torch.tensor(np.asarray(raw[np.linspace(0,len(raw)-1,2048,dtype=int)]))
                ln=block.ln_2;fc=block.mlp.c_fc;w=fc.weight;b=fc.bias;g=ln.weight;beta=ln.bias
                u=torch.nn.functional.layer_norm(x,(768,),eps=ln.eps);v=ln(x);a=g[:,None]*w
                variants={}
                variants['gamma_one_beta_kept']=stats(((u+beta)@w+b).numpy())
                variants['gamma_layer_median_beta_kept']=stats(((u*g.median()+beta)@w+b).numpy())
                for seed in [11,29,47]:
                    p=torch.randperm(768,generator=torch.Generator().manual_seed(seed))
                    variants[f'permute_gamma_{seed}']=stats(((u*g[p]+beta)@w+b).numpy())
                row=dict(split=split,layer=l,variants=variants,
                         normalized_mean_norm=float(u.mean(0).norm()),scaled_normalized_mean_norm=float((u*g).mean(0).norm()),
                         beta_norm=float(beta.norm()),ln_output_mean_norm=float(v.mean(0).norm()),
                         ln_output_mean_coordinate_rms=float(v.square().mean().sqrt()),
                         ln_output_centered_coordinate_rms=float((v-v.mean(0)).square().mean().sqrt()),
                         normalized_sphere_predicted_neuron_variance_mean=float(((768*a.square().sum(0)-a.sum(0).square())/767).mean()))
                rows.append(row)
                save(OUT/'followup_local.json',rows)
                print(split,l,'gamma1',variants['gamma_one_beta_kept']['regions'],flush=True)
        ids=json.loads((REF/'token_ids.json').read_text())
        indices=json.loads((OUT/'execution_manifest.json').read_text())['indices']['test']
        for seed in [11,29,47]:
            rng=np.random.default_rng(seed)
            for kind in ['shuffled','random_tokens']:
                fake=[rng.permutation(z).tolist() if kind=='shuffled' else rng.integers(0,model.config.vocab_size,len(z)).tolist() for z in ids]
                name=f'{kind}_{seed}'
                save(OUT/f'{name}_selected_ids.json',[fake[i] for i in indices])
                if not (OUT/name/'statistics.json').exists():I.capture(model,fake,indices,name)
    save(OUT/'followup_complete.json',dict(complete=True,source_sha=sha(ROOT/'scripts/gelu_input_cause/followup.py'),plan_sha=sha(OUT/'stage2_plan.json')))

if __name__=='__main__':main()
