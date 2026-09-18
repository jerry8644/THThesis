"""Paired full-data rerun: original tanh vs delivered Hermite, same model/device.

Verify delivered histograms exactly, quantify individual input changes, and
render differences rather than hiding them behind overlaid distributions.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM

from run import HermiteGELU, capture, histogram_quantile, save, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    args = parser.parse_args()
    source = args.run_directory
    out = source / 'paired_audit'
    out.mkdir(exist_ok=False)
    manifest = json.loads((source/'manifest.json').read_text())
    for name, expected in manifest['outputs_sha256'].items():
        assert sha(source/name) == expected, name
    torch.set_num_threads(manifest['threads'])
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    snapshot = Path.home()/'.cache/huggingface/hub/models--gpt2/snapshots'/manifest['revision']
    for name, expected in manifest['model_files_sha256'].items():
        assert sha(snapshot/name) == expected, name
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
        dtype=torch.float32, attn_implementation=manifest['attention']).cpu().eval()
    model.config.use_cache = False
    originals = [b.mlp.act for b in model.transformer.h]
    replacements = [HermiteGELU(manifest['h'], manifest['target']) for _ in originals]
    for replacement in replacements:
        np.testing.assert_array_equal(replacement.coefficients.numpy(), np.load(source/'hermite_coefficients.npy'))
    all_results = []
    for group in manifest['datasets']:
        saved = np.load(source/f"{group['key']}_histograms.npz")
        edges = saved['edges']
        bins = len(edges)-1
        histograms = np.zeros((2,12,bins), dtype=np.int64)
        count = np.zeros(12,dtype=np.int64)
        changed = np.zeros(12,dtype=np.int64)
        shifted_bin = np.zeros(12,dtype=np.int64)
        sum_abs = np.zeros(12,dtype=np.float64)
        sum_sq = np.zeros(12,dtype=np.float64)
        max_abs = np.zeros(12,dtype=np.float64)
        # Independent evaluation of the saved cubic at model inputs, using
        # float64 arithmetic and explicit powers instead of float32 Horner.
        coefficient_check_max = 0.0
        output_calls = np.zeros(12,dtype=np.int64)
        checked_outputs = [0]
        def output_hook(i):
            def verify(module, inputs, output):
                nonlocal coefficient_check_max
                output_calls[i] += 1
                if output_calls[i] <= 2:
                    x = inputs[0].detach().numpy().astype(np.float64)
                    j = np.floor(x/manifest['h']).astype(np.int64)+256
                    j = np.minimum(j,511)
                    a = (j-256)*manifest['h']
                    t = (x-a)/manifest['h']
                    c = module.coefficients.numpy().astype(np.float64)[j]
                    expected = c[...,0]+c[...,1]*t+c[...,2]*t*t+c[...,3]*t*t*t
                    actual = output.detach().numpy()
                    np.testing.assert_allclose(actual,expected,atol=2e-7,rtol=2e-6)
                    coefficient_check_max = max(coefficient_check_max,float(np.max(np.abs(actual-expected))))
                    checked_outputs[0] += actual.size
            return verify
        handles = [a.register_forward_hook(output_hook(i)) for i,a in enumerate(replacements)]
        start = time.perf_counter()
        try:
            for sample_i,sample in enumerate(group['samples'],1):
                ids = torch.tensor([sample['token_ids']])
                encoded = {'input_ids':ids, 'attention_mask':torch.ones_like(ids)}
                for b,act in zip(model.transformer.h,originals):
                    b.mlp.act = act
                before,_ = capture(model,encoded)
                for b,act in zip(model.transformer.h,replacements):
                    b.mlp.act = act
                after,_ = capture(model,encoded)
                # Every first-layer input must be exactly equal, for ALL texts.
                np.testing.assert_array_equal(before[0],after[0])
                for layer in range(12):
                    b,a = before[layer].reshape(-1),after[layer].reshape(-1)
                    assert np.isfinite(b).all() and np.isfinite(a).all()
                    count[layer] += a.size
                    changed[layer] += np.count_nonzero(a!=b)
                    delta = a.astype(np.float64)-b.astype(np.float64)
                    sum_abs[layer] += np.abs(delta).sum()
                    sum_sq[layer] += np.square(delta).sum()
                    max_abs[layer] = max(max_abs[layer],float(np.abs(delta).max()))
                    shifted_bin[layer] += np.count_nonzero(np.searchsorted(edges,a,side='right') != np.searchsorted(edges,b,side='right'))
                    for variant,values in enumerate((b,a)):
                        h,_ = np.histogram(values,bins=edges)
                        assert h.sum()==values.size
                        histograms[variant,layer] += h
                if sample_i%100 == 0 or sample_i==len(group['samples']):
                    print(f"{group['label']}: paired {sample_i}/{len(group['samples'])}; {time.perf_counter()-start:.1f}s",flush=True)
        finally:
            for handle in handles:
                handle.remove()
        np.testing.assert_array_equal(histograms[1],saved['counts'])
        assert np.all(count==group['total_tokens']*3072)
        assert np.all(histograms.sum(axis=2)==count)
        assert np.all(output_calls==len(group['samples']))
        assert changed[0]==0 and np.all(changed[1:]>0)
        stats = []
        for i in range(12):
            stats.append({'layer':i+1,'code_layer_index':i,'input_count':int(count[i]),
                'changed_count':int(changed[i]),'changed_percent':float(100*changed[i]/count[i]),
                'mean_abs_input_change':float(sum_abs[i]/count[i]),
                'rms_input_change':float(np.sqrt(sum_sq[i]/count[i])),
                'max_abs_input_change':float(max_abs[i]),
                'crossed_histogram_bin_count':int(shifted_bin[i]),
                'crossed_histogram_bin_percent':float(100*shifted_bin[i]/count[i])})
        np.savez(out/f"{group['key']}_paired_histograms.npz",edges=edges,original=histograms[0],hermite=histograms[1])
        result = {'key':group['key'],'label':group['label'],'color':group['color'],
            'sample_count':len(group['samples']),'input_count':int(count.sum()),
            'delivered_histograms_bitwise_reproduced':True,
            'first_layer_inputs_bitwise_equal_for_all_samples':True,
            'hermite_output_calls_per_layer':output_calls.tolist(),
            'independently_checked_output_values':checked_outputs[0],
            'independent_output_check_max_abs_difference':coefficient_check_max,
            'seconds':time.perf_counter()-start,'layers':stats}
        save(out/f"{group['key']}_paired_summary.json",result)
        all_results.append(result)
    save(out/'summary.json',all_results)
    with (out/'per_layer_input_changes.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=['dataset']+list(all_results[0]['layers'][0]))
        writer.writeheader()
        for result in all_results:
            for layer in result['layers']:
                writer.writerow({'dataset':result['label'],**layer})

    fig,axs = plt.subplots(2,2,figsize=(15,10),gridspec_kw={'hspace':.4,'wspace':.26})
    for result in all_results:
        rows = result['layers']
        layers = [r['layer'] for r in rows]
        color,label = result['color'],result['label']
        axs[0,0].plot(layers,[r['mean_abs_input_change'] for r in rows],'-o',color=color,label=label)
        axs[0,1].plot(layers,[r['max_abs_input_change'] for r in rows],'-o',color=color,label=label)
        axs[1,0].plot(layers,[r['crossed_histogram_bin_percent'] for r in rows],'-o',color=color,label=label)
        pair = np.load(out/f"{result['key']}_paired_histograms.npz")
        centers = (pair['edges'][:-1]+pair['edges'][1:])/2
        d = pair['hermite'].sum(axis=0)-pair['original'].sum(axis=0)
        axs[1,1].plot(centers,d,color=color,label=label)
    axs[0,0].set(title='Individual inputs DO change after layer 1',ylabel='Mean absolute input change')
    axs[0,1].set(title='Largest individual change in each layer',ylabel='Maximum absolute input change')
    axs[1,0].set(title='Most changes stay within the same 0.05-wide bin',ylabel='Inputs that cross a bin boundary (%)')
    axs[1,1].set(title='Pooled distribution difference, magnified',xlabel='GELU input value',ylabel='Bin count: Hermite minus original',xlim=(-5,2.5))
    axs[1,1].axhline(0,color='#666666',lw=.8)
    for ax in (axs[0,0],axs[0,1],axs[1,0]):
        ax.set(xlabel='Layer (1-based)',xticks=range(1,13),xlim=(.7,12.3),ylim=(0,None))
    for ax in axs.flat:
        ax.legend()
        ax.grid(alpha=.2)
    fig.suptitle('Verified: Hermite outputs propagate, but pooled histograms look nearly identical',fontsize=16,y=.97)
    fig.text(.5,.925,'Original tanh GELU vs Hermite of erf GELU (h=0.25) | Same model, texts, device and arithmetic settings',ha='center',fontsize=10)
    fig.text(.5,.027,'Full paired rerun: 1,000 lines per dataset, all 12 layers, no activation sampling. Delivered per-layer histograms reproduced exactly.',ha='center',fontsize=9)
    fig.text(.5,.009,'Difference includes tanh-to-erf target change and Hermite approximation. Layers use human numbering 1–12 (code indices 0–11).',ha='center',fontsize=9)
    fig.subplots_adjust(top=.86,bottom=.10)
    fig.savefig(out/'paired_input_difference.png',dpi=180)
    fig.savefig(out/'paired_input_difference.svg')
    plt.close(fig)
    save(out/'audit_provenance.json',{'source_manifest_sha256':sha(source/'manifest.json'),
        'audit_script_sha256':sha(Path(__file__)),'all_model_and_source_output_hashes_verified':True,
        'status':'complete','outputs_sha256':{p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='audit_provenance.json'}})
    print('COMPLETE: '+str(out),flush=True)


if __name__=='__main__':
    main()
