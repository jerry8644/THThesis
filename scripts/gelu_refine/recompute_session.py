"""Fresh erf baseline and every h=2 refinement in this session, without old results."""
import argparse,ctypes,csv,json,shutil,subprocess
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import GPT2LMHeadModel,GPT2Tokenizer
import run as runner

def configurations():
    h2=runner.grid(2,[])
    center=runner.grid(2,['-2:0:1','0:2:1'],h2)
    neg1=runner.grid(2,['-2:-1:0.5'],center)
    neg2=runner.grid(2,['-1:0:0.5'],neg1)
    outer=runner.grid(2,['-2:-1:0.5','1:2:0.5'],center)
    full=runner.grid(2,['-1:0:0.5','0:1:0.5'],outer)
    return dict(h2=h2,center_interval1=center,negative_step1=neg1,negative_step2=neg2,symmetric_outer=outer,symmetric_full=full)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve();assert not out.exists(),'Use a new output directory';out.mkdir(parents=True)
    source_dir=out/'source';source_dir.mkdir()
    for file in ['recompute_session.py','run.py','native.cpp']:
        shutil.copy2(runner.HERE/file,source_dir/file)
    for file in ['run_model.py','run_intervals.py']:
        shutil.copy2(runner.DEFAULT_REFERENCE/file,source_dir/file)
    source=runner.load_module(source_dir/'run_model.py','fresh_evaluator');integration=runner.load_module(source_dir/'run_intervals.py','fresh_intervals')
    source.HERE=out
    torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    modelpath=Path(snapshot_download('gpt2',local_files_only=True));data=runner.ROOT/'YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/dataset/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw'
    texts=[s.strip() for s in data.read_text().splitlines() if s.strip() and not(s.strip().startswith('=') and s.strip().endswith('='))]
    tokenizer=GPT2Tokenizer.from_pretrained(modelpath,local_files_only=True)
    encoded=[tokenizer(t,return_tensors='pt',truncation=True,max_length=64) for t in texts]
    assert len(encoded)==2185 and sum(e['input_ids'].numel()-1 for e in encoded)==113711
    runner.save(out/'token_ids.json',[e['input_ids'][0].tolist() for e in encoded])
    grids=configurations()
    manifest=dict(status='running',created_utc=datetime.now(timezone.utc).isoformat(),fresh_baseline=True,fresh_coefficients=True,fresh_all_inference=True,fresh_integration=True,historical_results_reused=False,model_revision=modelpath.name,model_files={f.name:runner.sha(f) for f in modelpath.iterdir() if f.is_file()},dataset_path=str(data),dataset_sha256=runner.sha(data),paragraphs=2185,scored_tokens=113711,maximum_tokens_per_paragraph=64,table_domain=[-64,64],plot_domain=[-8,8],quantization=False,all_12_layers_replaced=True,input_dtype='float32',coefficient_dtype='float64',evaluation_dtype='float64',output_dtype='float32',torch=torch.__version__,transformers=__import__('transformers').__version__,threads=4,metric_reference='same-run erf GELU baseline',relative_ppl_definition='100*(variant PPL / fresh erf baseline PPL - 1)',top1_definition='last-position argmax versus same-run erf; one comparison per paragraph',configurations={name:nodes.tolist() for name,nodes in grids.items()},source_sha256={f.name:runner.sha(f) for f in source_dir.iterdir() if f.is_file()})
    runner.save(out/'manifest.json',manifest)
    flags=['-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-dynamiclib']
    subprocess.run(['clang++',*flags,str(source_dir/'native.cpp'),'-o',str(out/'hermite.dylib')],check=True)
    lib=ctypes.CDLL(str(out/'hermite.dylib'));lib.hermite.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p];lib.hermite.restype=ctypes.c_int
    manifest['library_sha256']=runner.sha(out/'hermite.dylib');manifest['compiler_flags']=flags;runner.save(out/'manifest.json',manifest)
    model=GPT2LMHeadModel.from_pretrained(modelpath,local_files_only=True,attn_implementation='eager').eval();model.requires_grad_(False)
    print('START baseline_erf',flush=True)
    baseline,tops=source.evaluate(model,encoded,None,None,lib,None)
    results=[runner.summary(baseline,baseline,'baseline_erf')];runner.save(out/'progress.json',results)
    for name,nodes in grids.items():
        directory=out/name;directory.mkdir();source.HERE=directory
        coeff=runner.coefficients(nodes,source);np.savez(directory/'coefficients.npz',nodes=nodes,values=coeff[0],cell_slopes=coeff[1])
        runner.save(directory/'kernel_validation.json',runner.validate(nodes,coeff,lib,source))
        source.Hermite=lambda h,values,slopes,library: runner.Hermite(nodes,values,slopes,library)
        print('START '+name,flush=True)
        result,_=source.evaluate(model,encoded,2,coeff,lib,tops)
        result['label']=name;result['metric_reference']='same-run erf GELU baseline';runner.save(directory/'inference.json',result)
        # h2.json is the evaluator's temporary label; retain it as the raw evaluator record.
        results.append(runner.summary(result,baseline,name));runner.save(out/'progress.json',results)
        print('COMPLETE '+json.dumps(results[-1]),flush=True)
    runner.save(out/'results.json',results)
    with (out/'results.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    # Recompute every distinct displayed cell once in this fresh run.
    unique=sorted({(float(a),float(b)) for nodes in grids.values() for a,b in zip(nodes,nodes[1:]) if -8<=a<b<=8})
    fresh_cells={}
    for a,b in unique:
        fresh_cells[(a,b)]=integration.task(b-a,a)
    for name,nodes in grids.items():
        stats=[dict(fresh_cells[(float(a),float(b))],condition=name) for a,b in zip(nodes,nodes[1:]) if -8<=a<b<=8]
        runner.save(out/name/'integration_validation.json',stats)
        with (out/name/'interval_stats.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=['condition','left','right','h','uniform_interval_mae']);writer.writeheader();writer.writerows({k:r[k] for k in writer.fieldnames} for r in stats)
    runner.save(out/'integration_validation.json',dict(fresh=True,unique_cells=len(unique),cells=list(fresh_cells.values())))
    manifest['status']='complete';runner.save(out/'manifest.json',manifest)
    print('ALL FRESH EXPERIMENTS COMPLETE',flush=True)
if __name__=='__main__':main()
