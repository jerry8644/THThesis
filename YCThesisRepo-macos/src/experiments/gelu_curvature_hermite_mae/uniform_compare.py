"""Audit and reuse the fixed real-input experiment, without overwriting it."""
import importlib.metadata
import json
import os
import random
from pathlib import Path

import mpmath as mp
import numpy as np
from numerics import decimal, error, make_series
from uniform_stage import OUT, ROOT, relative, save, sha, write_csv
from uniform_summary import analyze, figures, read_csv, report

OLD=ROOT/'results/gelu_curvature_hermite_mae/2026-09-09'


def new_stat():
    return {'n':0,'sum':mp.mpf(0),'max':mp.mpf(0),'position':mp.mpf(0),'samples':set(),'articles':set()}


def main():
    mp.mp.dps=170
    manifest=json.loads((OUT/'manifest.json').read_text());assert manifest['stage1']=='complete'
    manifest['stage2']='running';save(OUT/'manifest.json',manifest)
    old=json.loads((OLD/'manifest.json').read_text());assert old['status']=='complete'
    audit={'source_directory':str(OLD),'source_manifest_sha256':sha(OLD/'manifest.json'),
           'source_spec_sha256':old['spec_sha256'],'target_spec_sha256':manifest['identity']['spec_sha256'],
           'mapping':{'mae':'empirical_mae'},'raw_files':[],'batch_files':{},'checks':{},
           'reuse_reason':'Same fixed model, data, sampling, exact raw arrays, h, erf target, unquantized Hermite evaluator; new input-independent U computed separately.'}
    assert old['settings']=={'h':'0.25','range':['-64','64'],'intervals':512,'dps':80,'check_dps':160,
                             'min_inputs':100,'min_paragraphs':10,'sample_count':100,'max_tokens':256}
    assert old['model']=='gpt2' and old['device']=='cpu' and old['dtype']=='float32'
    assert old['eval'] and not old['gradients'] and not old['activation_replaced']
    assert old['activation_function']=='gelu_new' and old['activation_classes']==['NewGELUActivation']*12
    for name,digest in old['numerical_evaluation']['source_sha256'].items():
        assert sha(Path(__file__).with_name(name))==digest,('source mismatch',name)
    binary=Path(__file__).with_name('evaluate.dylib')
    assert sha(binary)==old['numerical_evaluation']['native_binary_sha256']
    audit['source_code_sha256']=old['numerical_evaluation']['source_sha256']
    audit['native_binary_sha256']=sha(binary)
    for name,digest in old['model_files_sha256'].items():assert sha(Path(old['snapshot'])/name)==digest
    for name,version in old['versions'].items():assert importlib.metadata.version(name)==version
    data=Path(old['dataset']);assert sha(data)==old['dataset_sha256']
    lines=data.read_text().splitlines()
    eligible=[i for i,t in enumerate(lines,1) if (s:=t.strip()) and not(s.startswith('=') and s.endswith('='))]
    assert len(eligible)>=100 and random.Random(42).sample(eligible,100)==old['draw_order_line_numbers']
    samples=old['samples'];assert len(samples)==len(old['collection'])==100
    assert [p['line_number'] for p in samples]==sorted(old['draw_order_line_numbers'])
    from transformers import GPT2Tokenizer, GPT2LMHeadModel
    import torch
    tokenizer=GPT2Tokenizer.from_pretrained(old['snapshot'],local_files_only=True);tokenizer.truncation_side='right'
    for i,p in enumerate(samples):
        assert p['sample_id']==i and lines[p['line_number']-1].strip()==p['text']
        # Reconstruct the most recent top-level article header independently.
        headings=[(n,t.strip()) for n,t in enumerate(lines[:p['line_number']-1],1)
                  if t.strip().startswith('=') and t.strip().endswith('=') and t.strip().count('=')==2]
        line,title=headings[-1];assert p['article']=={'id':f'article_line_{line}','title':title,'line_number':line}
        ids=tokenizer(p['text'],truncation=True,max_length=256,add_special_tokens=False)['input_ids']
        assert ids==p['token_ids'] and len(ids)==p['effective_length']
    # Reproduce the first selected paragraph on the unchanged model and compare
    # every captured bit with the archived arrays, independently of the hashes.
    torch.set_num_threads(4);torch.manual_seed(42);torch.use_deterministic_algorithms(True)
    model=GPT2LMHeadModel.from_pretrained(old['snapshot'],local_files_only=True,dtype=torch.float32,attn_implementation='eager').cpu().eval()
    model.config.use_cache=False;assert model.config.activation_function=='gelu_new'
    captured={};handles=[]
    for layer,block in enumerate(model.transformer.h):
        assert type(block.mlp.act).__name__=='NewGELUActivation'
        def hook(module,inputs,layer=layer):captured[layer]=inputs[0].detach().cpu().numpy()[0].copy()
        handles.append(block.mlp.act.register_forward_pre_hook(hook))
    with torch.inference_mode():model(torch.tensor([samples[0]['token_ids']],dtype=torch.long))
    for handle in handles:handle.remove()
    with np.load(OLD/samples[0]['raw_path']) as raw:
        assert all(np.array_equal(captured[l].view(np.uint32),raw[f'layer_{l:02d}'].view(np.uint32)) for l in range(12))
    del model,captured
    audit['checks']['first_paragraph_model_reproduction_bitwise_equal_all_12_layers']=True
    series=json.loads((OLD/'series.json').read_text())
    # Regenerate every certificate and coefficient from the current original
    # formula; ensure the exact coefficient text loaded by the backend agrees.
    text=[]
    for j in range(256):
        fresh=make_series(j);assert fresh==series[j],('series mismatch',j)
        text.append(str(len(fresh['coefficients']))+'\n'+'\n'.join(fresh['coefficients'])+'\n')
    assert ''.join(text)==(OLD/'series.txt').read_text()
    audit['checks']['all_series_regenerated_and_certified']=True
    audit['series_sha256']={name:sha(OLD/name) for name in ['series.json','series.txt']}
    print('Model, sample, code and coefficient provenance verified',flush=True)
    uniform=read_csv(OUT/'uniform_interval_stats.csv');assert len(uniform)==512
    stats={str(l):[new_stat() for _ in range(512)] for l in range(12)};stats['pooled']=[new_stat() for _ in range(512)]
    coverage={str(l):{'total':0,'inside':0,'below':0,'above':0} for l in range(12)}
    candidates={};edges=np.arange(513,dtype=np.float64)/4-64
    (OUT/'raw').mkdir(exist_ok=True)
    for p,col in zip(samples,old['collection']):
        assert col['sample_id']==p['sample_id']
        raw_path=OLD/p['raw_path'];digest=sha(raw_path);assert digest==col['sha256']
        audit['raw_files'].append({'sample_id':p['sample_id'],'source':str(raw_path),'sha256':digest})
        dest=OUT/p['raw_path']
        if not dest.exists():dest.symlink_to(os.path.relpath(raw_path,dest.parent))
        assert sha(dest)==digest
        base=OLD/'batches'/f"sample_{p['sample_id']:03d}";done=json.loads((base/'done.json').read_text())
        assert done['evaluator_sha256']==audit['native_binary_sha256']
        audit['batch_files'][str((base/'done.json').relative_to(OLD))]=sha(base/'done.json')
        with np.load(raw_path) as arrays:
            assert sorted(arrays.files)==[f'layer_{l:02d}' for l in range(12)]
            for layer in range(12):
                a=arrays[f'layer_{layer:02d}'];assert a.dtype==np.float32 and a.shape==(p['effective_length'],3072)
                if not np.isfinite(a).all():raise ValueError(f"Non-finite input: sample {p['sample_id']}, layer {layer}, coordinates {np.argwhere(~np.isfinite(a))[0]}")
                a=a.reshape(-1);path=base/f'layer_{layer:02d}.csv';meta_path=path.with_suffix('.csv.json')
                rows=read_csv(path);meta=json.loads(meta_path.read_text());assert len(rows)==512
                for source in [path,meta_path]:audit['batch_files'][str(source.relative_to(OLD))]=sha(source)
                valid=(a>=-64)&(a<=64)
                # Search interval edges directly, independent of evaluator floor.
                bins=np.minimum(np.searchsorted(edges,a[valid],side='right')-1,511)
                counts=np.bincount(bins,minlength=512)
                assert counts.tolist()==[int(r['count']) for r in rows]
                assert meta['below']==int((a<-64).sum()) and meta['above']==int((a>64).sum())
                for grouped,direct in [('sum_abs_error','direct_sum_abs_error'),('sum_position','direct_sum_position')]:
                    assert relative(mp.fsum(mp.mpf(r[grouped]) for r in rows),mp.mpf(meta[direct]))<=mp.mpf('1e-90')
                cov=coverage[str(layer)];cov['total']+=len(a);cov['inside']+=int(valid.sum());cov['below']+=meta['below'];cov['above']+=meta['above']
                for j,r in enumerate(rows):
                    assert int(r['interval'])==j
                    n=int(r['count'])
                    if not n:continue
                    for target in [stats[str(layer)][j],stats['pooled'][j]]:
                        target['n']+=n;target['sum']+=mp.mpf(r['sum_abs_error']);target['position']+=mp.mpf(r['sum_position'])
                        target['max']=max(target['max'],mp.mpf(r['max_abs_error']))
                        target['samples'].add(p['sample_id']);target['articles'].add(p['article']['id'])
            for j,locations in done['validation_candidates'].items():
                candidates.setdefault(j,[])
                for loc in locations:
                    if len(candidates[j])>=10:break
                    x=arrays[f"layer_{loc['layer']:02d}"][loc['token_position'],loc['channel']]
                    assert int(x.view(np.uint32))==loc['float32_bits'] and float(x).hex()==loc['x_hex']
                    assert min(511,int(mp.floor(mp.mpf(float(x))*4))+256)==int(j)
                    candidates[j].append(loc)
        if p['sample_id']%10==0:print(f"Raw arrays and batch sums verified: {p['sample_id']+1}/100",flush=True)
    audit['checks'].update({'settings_model_data_packages_samples':True,'all_raw_fingerprints':True,
                           'independent_edge_search_counts':True,'direct_vs_grouped_error_and_position_sums':True})
    import run
    run.initialize();real_checks=[]
    assert set(map(int,candidates))=={j for j,s in enumerate(stats['pooled']) if s['n']}
    for j,locations in sorted(candidates.items(),key=lambda kv:int(kv[0])):
        for loc in locations:
            x=float(np.array(loc['float32_bits'],dtype=np.uint32).view(np.float32))
            low,high,native=error(x,80),error(x,160),run.native_one(x)
            assert relative(low,high)<=mp.mpf('1e-20') and relative(native,high)<=mp.mpf('1e-20')
            real_checks.append({'interval':int(j),**loc,'error_80':decimal(low,85),'error_160':decimal(high,165),
                'native_error':decimal(native,105),'relative_80_160':decimal(relative(low,high)),
                'native_relative_error':decimal(relative(native,high)),'passed':True})
    records={}
    old_layers=read_csv(OLD/'interval_stats.csv');old_pooled=read_csv(OLD/'pooled_interval_stats.csv')
    for layer,items in stats.items():
        records[layer]=[]
        for j,s in enumerate(items):
            n=s['n'];u=mp.mpf(uniform[j]['uniform_interval_mae']);mean=s['sum']/n if n else None
            old_row=old_pooled[j] if layer=='pooled' else old_layers[int(layer)*512+j]
            assert n==int(old_row['count']) and len(s['samples'])==int(old_row['paragraph_count']) and len(s['articles'])==int(old_row['article_count'])
            if n:
                assert relative(mean,mp.mpf(old_row['mae']))<=mp.mpf('1e-95')
                assert relative(s['max'],mp.mpf(old_row['max_abs_error']))<=mp.mpf('1e-95')
                assert relative(s['position']/n,mp.mpf(old_row['mean_t2_one_minus_t2']))<=mp.mpf('1e-95')
                assert mean<=s['max'] and 0<=s['position']/n<=mp.mpf(1)/16
            records[layer].append({'layer':layer,**uniform[j],'count':n,'paragraph_count':len(s['samples']),
                'article_count':len(s['articles']),'sum_abs_error':decimal(s['sum'],100) if n else '',
                'empirical_mae':decimal(mean,100) if n else '',
                'mae_difference':decimal(mean-u,100) if n else '', 'mae_ratio':decimal(mean/u,100) if n else '',
                'sample_max_abs_error':decimal(s['max'],100) if n else '',
                'mean_t2_one_minus_t2':decimal(s['position']/n,100) if n else '',
                'primary_eligible':n>=100 and len(s['samples'])>=10})
        if layer=='pooled':coverage[layer]={field:sum(coverage[str(l)][field] for l in range(12)) for field in ['total','inside','below','above']}
        cov=coverage[layer];assert cov['total']==cov['inside']+cov['below']+cov['above'] and cov['inside']==sum(s['n'] for s in items)
        cov.update({'empty_intervals':sum(s['n']==0 for s in items),
                    'sparse_nonempty_intervals':sum(s['n']>0 and (s['n']<100 or len(s['samples'])<10) for s in items),
                    'primary_intervals':sum(s['n']>=100 and len(s['samples'])>=10 for s in items),
                    'weighted_empirical_mae':decimal(mp.fsum(s['sum'] for s in items)/cov['inside'],100)})
    assert coverage['pooled']['total']==sum(p['effective_length']*3072*12 for p in samples)
    write_csv(OUT/'interval_stats.csv',[r for l in range(12) for r in records[str(l)]])
    write_csv(OUT/'pooled_interval_stats.csv',records['pooled'])
    correlations,counterexamples=analyze(uniform,records)
    assert all(r['status']!='unresolved' for r in correlations),'Unresolved numerical order'
    write_csv(OUT/'correlations.csv',correlations);write_csv(OUT/'counterexamples.csv',counterexamples)
    coverage['checks']={'all_inputs_accounted_for':True,'independent_raw_counts':True,'direct_grouped_sums_tolerance':'1e-90',
        'pooled_weighted_by_count':True,'paragraph_article_unions':True,'shared_U_K':True,'unresolved_analyses':0}
    save(OUT/'coverage.json',coverage);save(OUT/'samples.json',samples)
    audit['checks']['real_input_precision']=True;audit['checks']['old_empirical_statistics_reconstructed']=True
    audit['all_passed']=True;save(OUT/'reuse_audit.json',audit)
    precision=json.loads((OUT/'precision_checks.json').read_text())
    precision['stage2']={'status':'complete','all_passed':True,'real_inputs':real_checks,
        'series_certificates':[{k:v for k,v in s.items() if k!='coefficients'} for s in series],
        'arithmetic':'GMP 384-bit (at least 115 decimal digits); exact float32 input conversion; original backend and coefficients verified',
        'source_precision_checks_sha256':sha(OLD/'precision_checks.json'),'reuse_audit':'reuse_audit.json'}
    save(OUT/'precision_checks.json',precision)
    print('Real-input verification and new comparison tables passed',flush=True)
    figures(OUT,uniform,records);report(OUT,uniform,correlations,records)
    manifest.update({'stage2':'complete','status':'complete','reused_source_directory':str(OLD),
        'source_manifest_sha256':audit['source_manifest_sha256'],'raw_storage':'relative symlinks to verified original arrays; keep source directory',
        'samples':samples,'collection':old['collection'],'model_provenance':{k:old[k] for k in ['model','revision','snapshot','model_files_sha256','dataset','dataset_sha256','versions','device','dtype','activation_function','activation_replaced']},
        'stage2_source_sha256':{p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('uniform_summary.py')]},
        'stage2_input_count':coverage['pooled']['total'],'precision_checks':'precision_checks.json','reuse_audit':'reuse_audit.json'})
    save(OUT/'manifest.json',manifest)
    print('Both stages complete',flush=True)


if __name__=='__main__':main()
