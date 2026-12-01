"""Replace all GPT-2 MLP activations and count the resulting live inputs.

Local model/data only. The normal GPT-2 block path propagates Hermite outputs;
no previously captured input is ever supplied to the replacement model.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'llm_activation_range_no_sampling'))
from plot_gelu_curve import histogram_quantile, make_raw_count_formatter, save_bin_counts_csv

DATA = ROOT / 'reference/zk-gelu-research-hermiteLUT-main/dataset'
DATASETS = [
    ('lambada', 'LAMBADA', DATA / 'eval_texts/lambada_1000.txt', '#ff7f0e'),
    ('wikitext2', 'WikiText-2', DATA / 'wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw', '#2ca02c'),
]


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')


class HermiteGELU(torch.nn.Module):
    """Unquantized cubic endpoint Hermite, evaluated in model float32.

    Coefficients are generated at 80 decimal digits. Horner evaluation uses
    t=(x-a)/h in [0,1]. Inputs outside the table raise; never clamp or fall back.
    """
    def __init__(self, h=0.25, target='erf'):
        super().__init__()
        if h <= 0 or not (128 / h).is_integer():
            raise ValueError('h must be positive and divide 128 exactly')
        self.h, self.target = h, target
        self.n = int(128 / h)
        with mp.workdps(80):
            def f(x):
                if target == 'erf':
                    return x * mp.erfc(-x / mp.sqrt(2)) / 2
                return x * (1 + mp.tanh(mp.sqrt(2/mp.pi)*(x+mp.mpf('0.044715')*x**3))) / 2
            def df(x):
                if target == 'erf':
                    return mp.erfc(-x/mp.sqrt(2))/2 + x*mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
                return mp.diff(f, x)
            step = mp.mpf(h)
            rows = []
            for j in range(self.n):
                a = mp.mpf(-64) + j*step
                fa, fb = f(a), f(a+step)
                da, db = step*df(a), step*df(a+step)
                rows.append([float(fa), float(da), float(3*(fb-fa)-2*da-db), float(2*(fa-fb)+da+db)])
        self.register_buffer('coefficients', torch.tensor(rows, dtype=torch.float32))

    def forward(self, x):
        if not bool(torch.isfinite(x).all()):
            raise ValueError('Non-finite Hermite GELU input')
        if bool(((x < -64) | (x > 64)).any()):
            raise ValueError(f'Hermite input outside [-64,64]: [{x.min().item()}, {x.max().item()}]')
        # Derive t from the local endpoint to avoid adding 64 to small x.
        cell = torch.floor(x / self.h).long() + self.n // 2
        cell = cell.clamp(max=self.n - 1)  # x=64 belongs to final interval.
        a = (cell - self.n // 2).to(x.dtype) * self.h
        t = (x - a) / self.h
        c = self.coefficients[cell]
        return ((c[..., 3]*t+c[..., 2])*t+c[..., 1])*t+c[..., 0]


def validate_formula(act):
    # Independent direct basis formula at endpoints and four interior positions
    # per cell, compared to the float32 model evaluator.
    xs, expected = [], []
    with mp.workdps(80):
        def f(x):
            if act.target == 'erf':
                return x*mp.erfc(-x/mp.sqrt(2))/2
            return x*(1+mp.tanh(mp.sqrt(2/mp.pi)*(x+mp.mpf('0.044715')*x**3)))/2
        h = mp.mpf(act.h)
        for j in range(act.n):
            a = mp.mpf(-64)+j*h
            for fraction in ('0', '0.125', '0.5', '0.875', '1'):
                x = float(np.float32(float(a+mp.mpf(fraction)*h)))
                t = (mp.mpf(x)-a)/h
                y = (2*t**3-3*t*t+1)*f(a)+(t**3-2*t*t+t)*h*mp.diff(f,a)
                y += (-2*t**3+3*t*t)*f(a+h)+(t**3-t*t)*h*mp.diff(f,a+h)
                xs.append(x)
                expected.append(float(y))
    observed = act(torch.tensor(xs)).numpy()
    expected = np.asarray(expected)
    np.testing.assert_allclose(observed, expected, rtol=2e-6, atol=2e-7)
    for bad in (-64.01, 64.01, float('nan'), float('inf')):
        try:
            act(torch.tensor([bad]))
        except ValueError:
            pass
        else:
            raise AssertionError(f'Invalid input accepted: {bad}')
    return {'points': len(xs), 'max_abs_error_vs_80_digit_basis': float(np.max(np.abs(observed-expected))),
            'rtol': 2e-6, 'atol': 2e-7, 'invalid_inputs_rejected': True}


def capture(model, encoded):
    recorded = {}
    def hook(i):
        def record(module, inputs):
            recorded[i] = inputs[0].detach().cpu().numpy().copy()
        return record
    handles = [b.mlp.act.register_forward_pre_hook(hook(i)) for i,b in enumerate(model.transformer.h)]
    try:
        with torch.inference_mode():
            output = model.transformer(**encoded, use_cache=False).last_hidden_state.cpu().numpy().copy()
    finally:
        for handle in handles:
            handle.remove()
    return recorded, output


def load_samples(tokenizer, limit):
    groups = []
    for key,label,path,color in DATASETS:
        samples = []
        for line_no,line in enumerate(path.read_text().splitlines(), 1):
            text = line.strip()
            if not text:
                continue
            ids = tokenizer(text, truncation=True, max_length=64)['input_ids']
            samples.append({'line_number':line_no, 'text':text, 'token_ids':ids})
            if len(samples) == limit:
                break
        if len(samples) != limit:
            raise ValueError(f'Insufficient samples: {path}')
        previous = ROOT / f'results/llm_activation_range/gpt2_{key}/metadata.json'
        old = json.loads(previous.read_text())
        tokens = sum(len(s['token_ids']) for s in samples)
        if limit == 1000:
            assert tokens == old['calibration']['total_token_count']
        groups.append({'key':key, 'label':label, 'source':str(path), 'source_sha256':sha(path),
                       'baseline_metadata':str(previous), 'color':color, 'samples':samples,
                       'total_tokens':tokens})
    return groups


def plot(out, edges, results, act, sample_count):
    left = min(r['observed_min'] for r in results)
    right = max(r['observed_max'] for r in results)
    lo = max(0, np.searchsorted(edges,left,side='right')-1)
    hi = min(len(edges)-1, np.searchsorted(edges,right,side='left'))
    edges = edges[lo:hi+1]
    results = [{**r,'counts':r['counts'][lo:hi]} for r in results]
    centers = (edges[:-1]+edges[1:])/2
    fig = plt.figure(figsize=(15,11))
    grid = fig.add_gridspec(2,2,height_ratios=(1,1.15),width_ratios=(2.25,1),hspace=.36,wspace=.25)
    curve,central,tails = fig.add_subplot(grid[0,:]),fig.add_subplot(grid[1,0]),fig.add_subplot(grid[1,1])
    x = torch.linspace(float(edges[0]),float(edges[-1]),12000)
    curve.plot(x.numpy(),act(x).numpy(),color='#1f77b4',lw=2.5,label=f'Hermite GELU ({act.target}, h={act.h:g})')
    curve.set(xlim=(edges[0],edges[-1]), xlabel='Hermite GELU input value',ylabel='Hermite GELU output value',
              title='Hermite GELU Curve Over the Full Observed Range')
    summary=[]
    for r in results:
        color=r['color']
        curve.axvspan(r['p0_1'],r['p99_9'],color=color,alpha=.14,
                      label=f"{r['label']} central 99.8% [{r['p0_1']:.2f}, {r['p99_9']:.2f}]")
        central.stairs(r['counts'],edges,color=color,lw=1.8,label=r['label'])
        central.stairs(r['counts'],edges,color=color,fill=True,alpha=.16)
        central.axvspan(r['p0_1'],r['p99_9'],color=color,alpha=.07)
        for ax in (curve,central):
            for q in ('p0_1','p99_9'):
                ax.axvline(r[q],color=color,ls='--',lw=1.2)
        central.axvline(r['median'],color=color,ls=':',lw=1.4)
        nz=r['counts']>0
        tails.scatter(centers[nz],r['counts'][nz],color=color,s=8,alpha=.75,linewidths=0,label=r['label'])
        summary.append(f"{r['label']}: p0.1={r['p0_1']:.2f}, median={r['median']:.2f}, p99.9={r['p99_9']:.2f}")
    cmin=min(r['p0_1'] for r in results)
    cmax=max(r['p99_9'] for r in results)
    margin=.1*(cmax-cmin)
    central.set(xlim=(cmin-margin,cmax+margin),ylim=(0,None),xlabel='Hermite GELU input value',
                ylabel='Number of values per 0.05-wide bin',title='Central Distribution (Raw Counts; 99.8% Interval Highlighted)')
    tails.set(xlim=(edges[0],edges[-1]),xlabel='Hermite GELU input value',
              ylabel='Number of values per 0.05-wide bin',title='Full Range (Non-empty Bins Only)')
    formatter=make_raw_count_formatter(max(int(r['counts'].max()) for r in results))
    for ax in (central,tails):
        ax.yaxis.set_major_formatter(formatter)
    for ax in (curve,central,tails):
        ax.grid(alpha=.2)
        ax.legend(loc='upper left' if ax is curve else 'upper right')
    central.text(.02,.96,'\n'.join(summary),transform=central.transAxes,va='top',fontsize=9,
                 bbox={'facecolor':'white','alpha':.85,'edgecolor':'#cccccc'})
    fig.suptitle('GPT-2 Hermite GELU Input Distribution Across All 12 Layers',fontsize=17,y=.98)
    fig.text(.5,.947,f'All 12 GELUs replaced; outputs propagated through GPT-2 | Target: {act.target} GELU | h={act.h:g} | Table: [-64, 64]',ha='center',fontsize=10)
    fig.text(.5,.035,f'{sample_count:,} non-empty lines per dataset; at most 64 tokens per line. All activation inputs counted without sampling.',ha='center',fontsize=9,color='#444444')
    fig.text(.5,.015,'Model and Hermite evaluation: float32. Raw counts in both lower panels; percentiles estimated from 0.05-wide bins.',ha='center',fontsize=9,color='#444444')
    fig.subplots_adjust(top=.91,bottom=.105)
    fig.savefig(out/'hermite_gelu_curve_with_input_distribution.png',dpi=200)
    fig.savefig(out/'hermite_gelu_curve_with_input_distribution.svg')
    plt.close(fig)
    save_bin_counts_csv(out/'hermite_gelu_input_bin_counts.csv',edges,results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h',type=float,default=.25)
    parser.add_argument('--target',choices=['erf','tanh'],default='erf')
    parser.add_argument('--limit',type=int,default=1000)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.limit < 1:
        raise ValueError('limit must be positive')
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    cache=Path.home()/'.cache/huggingface/hub/models--gpt2'
    revision=(cache/'refs/main').read_text().strip()
    snapshot=cache/'snapshots'/revision
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(snapshot,local_files_only=True,dtype=torch.float32,attn_implementation='eager').cpu().eval()
    model.config.use_cache=False
    assert len(model.transformer.h)==12
    originals=[b.mlp.act for b in model.transformer.h]
    assert all(type(a).__name__=='NewGELUActivation' for a in originals)
    groups=load_samples(tokenizer,args.limit)
    act=HermiteGELU(args.h,args.target)
    checks={'formula':validate_formula(act)}
    first=groups[0]['samples'][0]
    encoded={'input_ids':torch.tensor([first['token_ids']]),'attention_mask':torch.ones(1,len(first['token_ids']),dtype=torch.long)}
    baseline,base_out=capture(model,encoded)
    for b in model.transformer.h:
        b.mlp.act=HermiteGELU(args.h,args.target)
    modified,new_out=capture(model,encoded)
    np.testing.assert_array_equal(baseline[0],modified[0])
    changes=[int(np.count_nonzero(baseline[i]!=modified[i])) for i in range(12)]
    assert all(n>0 for n in changes[1:])
    assert np.any(base_out!=new_out)
    # Causal intervention: changing only the first activation must alter every
    # subsequent layer's pre-activation, while leaving the first input fixed.
    for i,b in enumerate(model.transformer.h):
        b.mlp.act=originals[i] if i else HermiteGELU(args.h,args.target)
    first_only,_=capture(model,encoded)
    np.testing.assert_array_equal(baseline[0],first_only[0])
    assert all(np.any(baseline[i]!=first_only[i]) for i in range(1,12))
    for b in model.transformer.h:
        b.mlp.act=HermiteGELU(args.h,args.target)
    checks['propagation']={'first_layer_input_bitwise_unchanged':True,'changed_inputs_by_layer':changes,
                           'first_layer_only_intervention_changes_all_later_inputs':True,
                           'final_hidden_state_changed':True,'all_12_activations_replaced':True}
    checks['baseline_first_sample']={}
    for i in range(12):
        raw=np.memmap(ROOT/f'results/llm_activation_range/gpt2_lambada/layer_{i:02d}.bin',dtype=np.float32,mode='r',shape=(baseline[i].size,))
        delta=np.abs(raw-baseline[i].reshape(-1))
        checks['baseline_first_sample'][str(i)]={'max_abs_difference_vs_saved':float(delta.max()),'bitwise_equal':bool(np.all(delta==0))}
    save(args.output/'validation.json',checks)
    manifest={'status':'running','model':'gpt2','revision':revision,'model_files_sha256':{p.name:sha(p) for p in snapshot.iterdir() if p.is_file()},
              'script_sha256':sha(Path(__file__)),'target':args.target,'h':args.h,'table_range':[-64,64],
              'intervals':act.n,'coefficient_generation_decimal_digits':80,'coefficient_dtype':'float32',
              'model_dtype':'float32','device':'cpu','threads':4,'attention':'eager','eval':True,'use_cache':False,
              'replacement_count':12,'integer_quantization':False,'out_of_table_policy':'raise',
              'propagation':'normal GPT-2: Hermite -> c_proj -> residual -> next block attention and layer norms -> c_fc -> next Hermite',
              'collection':'all pre-Hermite inputs from replaced model; online exact histogram counts, no activation sampling; raw arrays not retained',
              'selection':'first non-empty lines, including WikiText headings, matching original plot collection',
              'max_tokens_per_line':64,'sample_count_per_dataset':args.limit,'histogram_bin_width':.05,
              'versions':{p:importlib.metadata.version(p) for p in ['torch','transformers','numpy','matplotlib','mpmath']},
              'datasets':groups}
    save(args.output/'manifest.json',manifest)
    np.save(args.output/'hermite_coefficients.npy',act.coefficients.numpy())
    edges=-64+np.arange(2561,dtype=np.float64)*.05
    results=[]
    for group in groups:
        counts=np.zeros((12,2560),dtype=np.int64)
        minima=np.full(12,np.inf)
        maxima=np.full(12,-np.inf)
        calls=np.zeros(12,dtype=np.int64)
        captured={}
        def hook(i):
            def record(module,inputs):
                captured[i]=inputs[0].detach().numpy()
                calls[i]+=1
            return record
        handles=[b.mlp.act.register_forward_pre_hook(hook(i)) for i,b in enumerate(model.transformer.h)]
        start=time.perf_counter()
        try:
            with torch.inference_mode():
                for number,sample in enumerate(group['samples'],1):
                    ids=torch.tensor([sample['token_ids']])
                    # The language-model head is unnecessary: all 12 blocks run.
                    model.transformer(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
                    assert set(captured)==set(range(12))
                    for i in range(12):
                        values=captured.pop(i).reshape(-1)
                        hist,_=np.histogram(values,bins=edges)
                        assert hist.sum()==values.size
                        counts[i]+=hist
                        minima[i]=min(minima[i],float(values.min()))
                        maxima[i]=max(maxima[i],float(values.max()))
                    if number%100==0 or number==len(group['samples']):
                        print(f"{group['label']}: {number}/{len(group['samples'])}; {time.perf_counter()-start:.1f}s",flush=True)
        finally:
            for handle in handles:
                handle.remove()
        expected=group['total_tokens']*3072
        assert np.all(counts.sum(axis=1)==expected)
        assert np.all(calls==args.limit)
        pooled=counts.sum(axis=0)
        stats={'key':group['key'],'label':group['label'],'color':group['color'],
               'total_count':int(pooled.sum()),'observed_min':float(minima.min()),'observed_max':float(maxima.max()),
               'p0_1':histogram_quantile(edges,pooled,.001),'median':histogram_quantile(edges,pooled,.5),
               'p99_9':histogram_quantile(edges,pooled,.999),'seconds':time.perf_counter()-start,
               'out_of_table_count':0,'nonfinite_count':0,
               'layers':[{'layer_index':i,'value_count':int(counts[i].sum()),'min':float(minima[i]),'max':float(maxima[i]),
                          'p0_1':histogram_quantile(edges,counts[i],.001),'median':histogram_quantile(edges,counts[i],.5),
                          'p99_9':histogram_quantile(edges,counts[i],.999)} for i in range(12)]}
        np.savez(args.output/f"{group['key']}_histograms.npz",edges=edges,counts=counts)
        save(args.output/f"{group['key']}_summary.json",stats)
        results.append({**stats,'counts':pooled})
    plot(args.output,edges,results,act,args.limit)
    summary=[{k:v for k,v in r.items() if k!='counts'} for r in results]
    save(args.output/'summary.json',summary)
    manifest['status']='complete'
    manifest['outputs_sha256']={p.name:sha(p) for p in args.output.iterdir() if p.is_file() and p.name!='manifest.json'}
    save(args.output/'manifest.json',manifest)
    print('COMPLETE: '+str(args.output),flush=True)


if __name__=='__main__':
    main()
