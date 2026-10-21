"""Two independent U2 central refinements; numeric results only, no plots."""
import argparse,csv,ctypes,json,math,shutil,subprocess,time
from pathlib import Path
import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM
import run as base

CONFIGS=[('U2_center05',-.5,.5,.25),('U2_center1',-1.,1.,.25)]

def metric(result,baseline,label):
    matches=sum(r['last_top1']==b['last_top1'] for r,b in zip(result['samples'],baseline['samples']))
    return dict(condition=label,ppl=result['ppl'],delta_ppl_pct=100*(result['ppl']/baseline['ppl']-1),last_token_top1_match_pct=100*matches/result['paragraphs'],matching_paragraphs=matches,paragraphs=result['paragraphs'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,default=base.ROOT/'output/silu-llama32-1b-uniform-2026-10-13');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    src=a.reference.resolve();out=a.output.resolve();assert not out.exists(),'Use a new output directory'
    read=lambda name:json.loads((src/name).read_text())
    prior=read('manifest.json');assert prior['status']=='complete';identity=prior['identity']
    for name,digest in read('artifact_hashes.json').items():assert base.sha(src/name)==digest,name
    for name,digest in identity['source_sha256'].items():assert base.sha(base.HERE/name)==digest,name
    assert torch.__version__==identity['torch'] and __import__('transformers').__version__==identity['transformers']
    modelpath=Path(snapshot_download(identity['model'],local_files_only=True));assert modelpath.name==identity['model_revision']
    for name,digest in identity['model_files'].items():assert base.sha(modelpath/name)==digest,name
    assert base.sha(Path(identity['dataset_path']))==identity['dataset_sha256']
    ids=read('token_ids.json');baseline=read('baseline_silu.json');parent=read('h0.5.json')
    parent_nodes=np.load(src/'coefficients_h0.5.npz')['nodes'];assert np.array_equal(parent_nodes,np.arange(-64,64.5,.5))
    assert len(ids)==2185 and sum(len(x)-1 for x in ids)==114844
    assert parent['h']==.5 and parent['paragraphs']==baseline['paragraphs']==len(ids)
    torch.set_num_threads(identity['threads']);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    encoded=[dict(input_ids=torch.tensor([x],dtype=torch.long),attention_mask=torch.ones((1,len(x)),dtype=torch.long)) for x in ids]
    pdf_hashes={str(f):base.sha(f) for f in (base.ROOT/'output/pdf').glob('*overview*parent_comparison*.pdf')}
    out.mkdir(parents=True);(out/'source').mkdir()
    for source in [Path(__file__),base.HERE/'run.py',base.HERE/'native.cpp',base.ROOT/'scripts/gelu_refine/run.py']:
        name='gelu_numeric_helpers.py' if source==base.ROOT/'scripts/gelu_refine/run.py' else source.name
        shutil.copy2(source,out/'source'/name)
    for name in ['token_ids.json','baseline_silu.json','h0.5.json']:shutil.copy2(src/name,out/name)
    manifest=dict(status='running',reference_directory=str(src),reference_manifest_sha256=base.sha(src/'manifest.json'),reference_artifact_hashes_sha256=base.sha(src/'artifact_hashes.json'),identity=identity,parent='U2',parent_condition='h0.5',independent_experiments=True,metric_reference='verified exact SiLU baseline from reference',reference_results_reused=True,fresh_variant_inference=True,quantization=False,table_domain=[-64,64],outside_refined_section_interval=.5,model_layers=16,paragraphs=len(ids),scored_tokens=114844,maximum_tokens_per_paragraph=64,attention_implementation='eager',input_output_dtype='float32',coefficient_arithmetic_dtype='float64',plots_modified=False,pdf_sha256_before=pdf_hashes,source_sha256={f.name:base.sha(f) for f in (out/'source').iterdir()},experiments=[])
    base.save(out/'manifest.json',manifest)
    subprocess.run(['clang++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-dynamiclib',str(base.HERE/'native.cpp'),'-o',str(out/'hermite.dylib')],check=True)
    lib=ctypes.CDLL(str(out/'hermite.dylib'));lib.hermite.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p];lib.hermite.restype=ctypes.c_int
    shared=base.load_module(base.ROOT/'scripts/gelu_refine/run.py','numeric_helpers')
    coeffs={};validation=[]
    for label,left,right,h in CONFIGS:
        nodes=shared.grid(.5,[f'{left}:{right}:{h}'],parent_nodes)
        assert set(parent_nodes)<set(nodes)
        assert all(width==(h if left<=l<right else .5) for l,width in zip(nodes[:-1],np.diff(nodes)))
        values,slopes=shared.coefficients(nodes,base);check=shared.validate(nodes,(values,slopes),lib,base)
        coeffs[label]=(nodes,values,slopes);np.savez(out/f'{label}_coefficients.npz',nodes=nodes,values=values,slopes=slopes)
        manifest['experiments'].append(dict(condition=label,parent='U2',section=[left,right],interval=h,total_cells=len(nodes)-1,table_nodes=nodes.tolist()))
        validation.append(dict(condition=label,**check))
    base.save(out/'kernel_validation.json',validation);base.save(out/'manifest.json',manifest)
    model=AutoModelForCausalLM.from_pretrained(modelpath,local_files_only=True,dtype=torch.float32,attn_implementation='eager').eval()
    assert len(model.model.layers)==16 and model.config.hidden_act=='silu' and all(p.dtype==torch.float32 for p in model.parameters())
    metrics=[metric(baseline,baseline,'baseline_silu'),metric(parent,baseline,'U2')];audits=[]
    for label,left,right,h in CONFIGS:
        start=time.monotonic();rows=[]
        for layer in model.model.layers:layer.mlp.act_fn=base.Hermite(*coeffs[label],lib)
        with torch.inference_mode():
            for i,e in enumerate(encoded):
                logits=model(**e,use_cache=False).logits;assert bool(torch.isfinite(logits).all()),(label,i)
                count=e['input_ids'].numel()-1
                loss=None if count==0 else torch.nn.functional.cross_entropy(logits[:,:-1,:].contiguous().view(-1,logits.shape[-1]),e['input_ids'][:,1:].contiguous().view(-1),reduction='mean').item()
                rows.append(dict(sample=i,scored_tokens=count,nll=loss,last_top1=logits[0,-1,:].argmax().item()))
                if (i+1)%200==0 or i==len(encoded)-1:
                    base.save(out/f'{label}_checkpoint.json',dict(completed=len(rows),total=len(ids),seconds=time.monotonic()-start,samples=rows));print(label,i+1,'/',len(ids),round(time.monotonic()-start,1),flush=True)
        layer_audit=[]
        for index,layer in enumerate(model.model.layers):
            act=layer.mlp.act_fn;assert act.calls==len(ids) and act.elements==sum(map(len,ids))*8192 and -64<=act.low<=act.high<=64
            layer_audit.append(dict(layer=index,calls=act.calls,elements=act.elements,input_min=act.low,input_max=act.high))
        n=sum(r['scored_tokens'] for r in rows);nll=math.fsum(r['nll']*r['scored_tokens'] for r in rows if r['scored_tokens'])/n
        result=dict(label=label,parent='U2',section=[left,right],interval=h,ppl=math.exp(nll),mean_nll=nll,scored_tokens=n,paragraphs=len(rows),samples=rows,layer_audit=layer_audit,seconds=time.monotonic()-start)
        base.save(out/f'{label}.json',result);m=metric(result,baseline,label);metrics.append(m);base.save(out/'results.json',metrics)
        # Recompute from saved per-paragraph data; do not trust summary-only output.
        saved=json.loads((out/f'{label}.json').read_text());assert all(r['sample']==i and r['scored_tokens']==len(ids[i])-1 for i,r in enumerate(saved['samples']))
        weighted=math.fsum(r['nll']*r['scored_tokens'] for r in saved['samples'] if r['scored_tokens'])/114844
        assert math.exp(weighted)==m['ppl'] and metric(saved,baseline,label)==m
        audits.append(dict(condition=label,passed=True,paragraphs=2185,scored_tokens=114844,all_16_layers_checked=True))
        print('COMPLETE',m,flush=True)
    for path,digest in pdf_hashes.items():assert base.sha(Path(path))==digest,'Existing PDF changed'
    with (out/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
    base.save(out/'validation.json',dict(passed=True,conditions=audits,kernel_validation_passed=True,independent_from_u2=True,all_existing_pdfs_unchanged=True))
    manifest['status']='complete';base.save(out/'manifest.json',manifest)
    base.save(out/'artifact_hashes.json',{str(f.relative_to(out)):base.sha(f) for f in out.rglob('*') if f.is_file() and f.name!='artifact_hashes.json'})
if __name__=='__main__':main()
