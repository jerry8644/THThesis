"""Refine selected GELU cells; reuse verified h=2 reference data by default."""
import argparse, csv, ctypes, hashlib, importlib.util, json, math, shutil, subprocess, time
from pathlib import Path
import mpmath as mp
import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import GPT2LMHeadModel

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DEFAULT_REFERENCE=ROOT/'output/gelu-session-erf-recomputed-2026-10-05-r1/reference'

def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def integrate_endpoints(integration,a,b):
    """Integrate the actual binary endpoints, without rounding their difference."""
    with mp.workdps(100):
        width=mp.mpf(float(b))-mp.mpf(float(a))
        row=integration.task(width,float(a))
    row.update(left=float(a),right=float(b),h=float(b-a))
    return row
def verified_model_path(reference_manifest):
    """Use the archived local model when the Hub cache has been relocated."""
    local=ROOT/'YCThesisRepo-macos/src/models/gpt2'
    if local.is_dir():
        for name,digest in reference_manifest['model_files'].items():
            assert sha(local/name)==digest, f'Model changed: {name}'
        return local
    cached=Path(snapshot_download('gpt2',local_files_only=True))
    assert cached.name==reference_manifest['model_revision']
    for name,digest in reference_manifest['model_files'].items():
        assert sha(cached/name)==digest, f'Model changed: {name}'
    return cached
def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path); module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module

def grid(base,sections,parent_nodes=None):
    from fractions import Fraction as F
    h=F(str(base)); assert h>0 and F(64)%h==0, 'Base width must divide 64 and be positive'
    nodes={F(-64)+i*h for i in range(int(F(128)/h)+1)}
    if parent_nodes is not None:
        nodes={F(str(float(x))) for x in parent_nodes}
    initial=sorted(nodes)
    parsed=[]
    for spec in sections:
        a,b,step=map(F,spec.split(':'))
        assert -64<=a<b<=64 and 0<step<h, 'Section must be in domain and finer than base width'
        assert a in nodes and b in nodes and (b-a)%step==0, 'Section endpoints must be current nodes; interval must divide section'
        existing=[x for x in initial if a<=x<=b]
        assert all((x-a)%step==0 for x in existing), 'Refinement must retain existing nodes'
        assert all(step<r-l for l,r in zip(existing,existing[1:])), 'Interval must be finer than every affected cell'
        assert all(b<=c or a>=d for c,d,_ in parsed), 'Sections may touch but must not overlap'
        parsed.append((a,b,step))
        nodes={x for x in nodes if not a<x<b}
        nodes.update(a+i*step for i in range(int((b-a)/step)+1))
    assert F(0) in nodes, 'Zero must be a node'
    return np.array([float(x) for x in sorted(nodes)],dtype=np.float64)

def explicit_grid(raw,parent_nodes):
    """A complete grid that adds arbitrary nodes without removing parent nodes."""
    nodes=np.asarray(raw,dtype=np.float64)
    assert nodes.ndim==1 and len(nodes)>len(parent_nodes), 'Explicit grid must refine parent'
    assert np.isfinite(nodes).all() and np.all(np.diff(nodes)>0), 'Nodes must be finite, sorted and unique'
    assert nodes[0]==-64 and nodes[-1]==64 and 0 in nodes, 'Grid must cover [-64,64] and include zero'
    assert set(map(float,parent_nodes))<set(map(float,nodes)), 'Every parent node must be retained'
    return nodes

class Hermite(torch.nn.Module):
    def __init__(self,nodes,values,slopes,lib):
        super().__init__(); self.nodes,self.values,self.slopes,self.lib=nodes,values,slopes,lib
        self.calls=self.elements=0; self.low=math.inf; self.high=-math.inf
    def forward(self,x):
        assert x.device.type=='cpu' and x.dtype==torch.float32
        a=x.contiguous().numpy(); out=np.empty_like(a); bounds=np.empty(2,dtype=np.float64)
        status=self.lib.hermite(a.ctypes.data,out.ctypes.data,a.size,self.nodes.ctypes.data,self.values.ctypes.data,self.slopes.ctypes.data,len(self.nodes)-1,bounds.ctypes.data)
        if status: raise ValueError('Nonfinite GELU input or input outside [-64,64]')
        self.calls+=1; self.elements+=a.size; self.low=min(self.low,float(bounds[0])); self.high=max(self.high,float(bounds[1]))
        return torch.from_numpy(out)

def coefficients(nodes,source):
    with mp.workdps(90):
        values=np.array([float(source.exact(-abs(mp.mpf(float(x))))) for x in nodes],dtype=np.float64)
        # At zero, residual derivative is +0.5 from the negative side and -0.5
        # from the positive side. Store slopes per cell to retain both limits.
        slopes=[]
        for a,b in zip(nodes,nodes[1:]):
            positive=a>=0
            slopes.extend(float(-source.derivative(-mp.mpf(float(x))) if positive else source.derivative(mp.mpf(float(x)))) for x in (a,b))
    return values,np.array(slopes,dtype=np.float64)

def validate(nodes,coeff,lib,source):
    rng=np.random.default_rng(20261005)
    points=np.concatenate([nodes.astype(np.float32),np.nextafter(nodes.astype(np.float32),np.float32(-np.inf)),np.nextafter(nodes.astype(np.float32),np.float32(np.inf)),rng.uniform(-64,64,1500).astype(np.float32)])
    points=points[(points>=-64)&(points<=64)]
    actual=Hermite(nodes,*coeff,lib)(torch.from_numpy(points)).numpy(); expected=[]
    with mp.workdps(90):
        for raw in points:
            j=min(np.searchsorted(nodes,float(raw),side='right')-1,len(nodes)-2)
            x,a,b=map(mp.mpf,(float(raw),float(nodes[j]),float(nodes[j+1])))
            h=b-a;t=(x-a)/h;u=1-t
            y=u*u*(1+2*t)*source.exact(a)+t*u*u*h*source.derivative(a)+t*t*(3-2*t)*source.exact(b)-t*t*u*h*source.derivative(b)
            expected.append(np.float32(float(y)))
    expected=np.array(expected); diff=abs(actual.astype(float)-expected.astype(float)); ulp=abs(np.spacing(abs(expected))).astype(float)
    assert np.all(diff<=ulp), f'Kernel mismatch: {diff.max()}'
    for raw in [float('nan'),float('inf'),float('-inf'),-65,65]:
        try: Hermite(nodes,*coeff,lib)(torch.tensor([raw],dtype=torch.float32))
        except ValueError: pass
        else: raise AssertionError('Invalid input accepted')
    return dict(passed=True,points=len(points),max_absolute_difference=float(diff.max()),oracle='Independent 90-digit direct endpoint Hermite',invalid_inputs_rejected=True)

def summary(result,baseline,condition):
    matches=sum(a['last_top1']==b['last_top1'] for a,b in zip(result['samples'],baseline['samples']))
    return dict(condition=condition,ppl=result['ppl'],delta_ppl_pct=100*(result['ppl']/baseline['ppl']-1),last_token_top1_match_pct=100*matches/result['paragraphs'],matching_paragraphs=matches,paragraphs=result['paragraphs'])

def plot(out,rows,stats,sections,base_width=2,parent=False,baseline_name='erf 基準'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'svg.fonttype':'none','pdf.fonttype':42,'font.size':12})
    fig,axes=plt.subplots(2,1,figsize=(16,10));fig.subplots_adjust(top=.80,bottom=.12,hspace=.65,left=.09,right=.97)
    fig.suptitle('GELU 區段拆細：平均近似誤差與模型結果',fontsize=23,y=.98)
    fig.text(.09,.91,'拆細設定：'+', '.join(sections)+'（左端:右端:interval）',fontsize=12)
    fig.text(.09,.875,f'GPT-2 / WikiText-2 test / 2,185 段 / 最多 64 tokens / 全部 12 層替換 / 未量化\n{baseline_name} PPL = {rows[0]["ppl"]:.8f}；top-1 比較每段最後位置；PPL 變化皆相對上述 baseline。',fontsize=11,linespacing=1.5)
    ymax=max(float(s['uniform_interval_mae'])*1e6 for s in stats)*1.2
    for ax,metric in zip(axes,rows[1:]):
        selected=[s for s in stats if s['condition']==metric['condition']]
        mids=[(s['left']+s['right'])/2 for s in selected]
        ax.bar(mids,[float(s['uniform_interval_mae'])*1e6 for s in selected],width=[(s['right']-s['left'])*.86 for s in selected],color='#3564bb',zorder=3)
        ax.set_xticks(mids,[f'[{s["left"]:g}, {s["right"]:g})' for s in selected],rotation=45,ha='right')
        ax.set_xlim(-8.1,8.1);ax.set_ylim(0,ymax);ax.grid(axis='y',alpha=.2);ax.set_ylabel('格內平均絕對誤差 U（×10⁻⁶）')
        ax.set_title(('前一輪拆細結果' if parent else f'原 h={base_width:g}') if metric['condition']=='original' else '指定區段拆細後',loc='left',pad=40,fontsize=17)
        ax.text(1,1.05,f'Last-token top-1 match: {metric["last_token_top1_match_pct"]:.4f}% ({metric["matching_paragraphs"]:,} / 2,185)\nPPL: {metric["ppl"]:.8f} | PPL 相對變化: {metric["delta_ppl_pct"]:+.6f}%',transform=ax.transAxes,ha='right',fontsize=11)
    fig.text(.09,.025,'柱高為均勻連續輸入的區間平均絕對誤差；兩圖共用縱軸。圖示 [-8,8]，模型近似表涵蓋 [-64,64]。',fontsize=11)
    for ext in ['png','svg','pdf']: fig.savefig(out/f'comparison.{ext}',dpi=150)
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=DEFAULT_REFERENCE)
    p.add_argument('--parent',type=Path,help='Continue refining an existing completed experiment')
    p.add_argument('--base-width',type=float,default=2)
    p.add_argument('--halve-all',action='store_true',help='Halve every cell in the parent table, including outside the plotted range')
    p.add_argument('--section',action='append',help='Use --section=-2:0:1 (left:right:interval); repeat for multiple sections')
    p.add_argument('--nodes',type=Path,help='JSON array of complete sorted nodes; refines parent or the base grid, excludes section/halve-all')
    p.add_argument('--output',type=Path,required=True,help='A new directory; existing directories are rejected')
    p.add_argument('--threads',type=int,default=4)
    args=p.parse_args()
    parent=args.parent.resolve() if args.parent else None
    parent_nodes=None; parent_manifest=None
    if parent:
        parent_manifest=json.loads((parent/'manifest.json').read_text())
        assert parent_manifest['status']=='complete' and parent_manifest['base_width']==args.base_width
        assert Path(parent_manifest['reference_directory']).resolve()==args.reference.resolve(), 'Parent must use the same reference'
        parent_nodes=np.load(parent/'coefficients.npz')['nodes']
        assert np.array_equal(parent_nodes,parent_manifest['table_nodes'])
        hashes=json.loads((parent/'artifact_hashes.json').read_text())
        for name in ['refined.json','coefficients.npz','manifest.json']:
            assert sha(parent/name)==hashes[name], f'Parent changed: {name}'
    if args.nodes:
        if args.section or args.halve_all:p.error('--nodes excludes --section/--halve-all')
        nodes=explicit_grid(json.loads(args.nodes.read_text()),parent_nodes if parent_nodes is not None else grid(args.base_width,[]))
        args.section=[]
    elif args.halve_all:
        if parent_nodes is None or args.section: p.error('--halve-all requires --parent and cannot be combined with --section')
        args.section=[f'{a:g}:{b:g}:{(b-a)/2:g}' for a,b in zip(parent_nodes,parent_nodes[1:])]
    elif not args.section: p.error('Provide --section or --halve-all')
    if not args.nodes:nodes=grid(args.base_width,args.section,parent_nodes)
    ref=args.reference.resolve(); out=args.output.resolve(); assert not out.exists(),'Use a new output directory'
    source=load_module(ref/'run_model.py','model_helpers'); integration=load_module(ref/'run_intervals.py','interval_helpers')
    old_manifest=json.loads((ref/'manifest.json').read_text())
    if (ref/'artifact_hashes.json').exists():
        reference_hashes=json.loads((ref/'artifact_hashes.json').read_text())
        for name in ['token_ids.json','baseline_erf.json',f'h{args.base_width:g}.json']:
            assert sha(ref/name)==reference_hashes[name], f'Reference result changed: {name}'
    for name,digest in old_manifest['source_sha256'].items(): assert sha(ref/name)==digest, f'Reference source changed: {name}'
    modelpath=verified_model_path(old_manifest)
    for name,digest in old_manifest['model_files'].items(): assert sha(modelpath/name)==digest, f'Model changed: {name}'
    assert torch.__version__==old_manifest['torch'] and __import__('transformers').__version__==old_manifest['transformers']
    assert sha(Path(old_manifest['dataset_path']))==old_manifest['dataset_sha256']
    ids=json.loads((ref/'token_ids.json').read_text()); baseline=json.loads((ref/'baseline_erf.json').read_text()); original=json.loads(((parent/'refined.json') if parent else (ref/f'h{args.base_width:g}.json')).read_text())
    assert len(ids)==baseline['paragraphs']==2185 and sum(len(x)-1 for x in ids)==113711
    for result in [baseline,original]:
        samples=result['samples'];assert [r['sample'] for r in samples]==list(range(len(ids)))
        assert [r['scored_tokens'] for r in samples]==[len(x)-1 for x in ids]
        nll=math.fsum(r['nll']*r['scored_tokens'] for r in samples if r['scored_tokens'])/113711
        assert math.exp(nll)==result['ppl']
    parent_reference=json.loads((parent/'comparison_baseline.json').read_text()) if parent_manifest and parent_manifest.get('metric_baseline_directory') else baseline
    if parent_manifest and parent_manifest.get('metric_baseline_directory'):
        assert sha(parent/'comparison_baseline.json')==parent_manifest['metric_baseline_sha256']
    assert sum(a['last_top1']==b['last_top1'] for a,b in zip(original['samples'],parent_reference['samples']))==original['matching_paragraphs']
    metric_directory=None  # Model metrics always compare with erf GELU.
    out.mkdir(parents=True);source.HERE=out
    if args.nodes:save(out/'requested_nodes.json',nodes.tolist())
    for file in ['run.py','native.cpp']: shutil.copy2(HERE/file,out/file)
    for file in ['run_model.py','run_intervals.py','manifest.json','token_ids.json','baseline_erf.json',f'h{args.base_width:g}.json']:
        shutil.copy2(ref/file,out/('reference_'+file))
    if parent:
        for file in ['manifest.json','refined.json','coefficients.npz']:
            shutil.copy2(parent/file,out/('parent_'+file))
    flags=['-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-dynamiclib']
    subprocess.run(['clang++',*flags,str(out/'native.cpp'),'-o',str(out/'hermite.dylib')],check=True)
    lib=ctypes.CDLL(str(out/'hermite.dylib'));lib.hermite.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p];lib.hermite.restype=ctypes.c_int
    coeff=coefficients(nodes,source);np.savez(out/'coefficients.npz',nodes=nodes,values=coeff[0],cell_slopes=coeff[1])
    save(out/'kernel_validation.json',validate(nodes,coeff,lib,source));print('Kernel validation passed',flush=True)
    manifest=dict(status='running',refinement_mode='halve_all' if args.halve_all else 'selected_sections',halving_factor=0.5 if args.halve_all else None,metric_baseline_directory=str(metric_directory) if metric_directory else None,metric_baseline_sha256=sha(out/'comparison_baseline.json') if metric_directory else None,parent_directory=str(parent) if parent else None,parent_files={f.name:sha(f) for f in out.glob('parent_*')},base_width=args.base_width,sections=args.section,table_nodes=nodes.tolist(),reference_directory=str(ref),reference_files={f.name:sha(f) for f in out.glob('reference_*')},reference_reused=True,fresh_variant_inference=True,fresh_variant_coefficients=True,quantization=False,table_domain=[-64,64],plot_domain=[-8,8],all_12_layers_replaced=True,threads=args.threads,input_dtype='float32',coefficient_dtype='float64',evaluation_dtype='float64',output_dtype='float32',command=__import__('sys').argv,source_sha256={f:sha(out/f) for f in ['run.py','native.cpp']})
    if args.nodes:
        manifest.update(refinement_mode='explicit_nodes',requested_nodes_sha256=sha(out/'requested_nodes.json'))
    save(out/'manifest.json',manifest)
    torch.set_num_threads(args.threads);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    model=GPT2LMHeadModel.from_pretrained(modelpath,local_files_only=True,attn_implementation='eager').eval();model.requires_grad_(False)
    encoded=[dict(input_ids=torch.tensor([x]),attention_mask=torch.ones((1,len(x)),dtype=torch.long)) for x in ids]
    # Reuse the audited evaluator; supply the nonuniform activation constructor.
    source.Hermite=lambda h,values,slopes,library: Hermite(nodes,values,slopes,library)
    variant,_=source.evaluate(model,encoded,args.base_width,coeff,lib,[r['last_top1'] for r in baseline['samples']])
    shutil.move(out/f'h{args.base_width:g}.json',out/'refined.json')
    results=[summary(baseline,baseline,'baseline_selected' if metric_directory else 'baseline_erf'),summary(original,baseline,'original'),summary(variant,baseline,'refined')]
    results[-1]['delta_ppl_vs_original_pct']=100*(variant['ppl']/original['ppl']-1)
    save(out/'results.json',results)
    fields=list(dict.fromkeys(k for row in results for k in row))
    with (out/'results.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(results)
    stats=[]
    for condition,grid_nodes in [('original',parent_nodes if parent is not None else grid(args.base_width,[])),('refined',nodes)]:
        for a,b in zip(grid_nodes,grid_nodes[1:]):
            if not (-8<=a<b<=8): continue
            r=integrate_endpoints(integration,a,b);r['condition']=condition;stats.append(r)
        print(f'{condition}: interval integration passed',flush=True)
    fields=['condition','left','right','h','uniform_interval_mae']
    with (out/'interval_stats.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows({k:r[k] for k in fields} for r in stats)
    save(out/'integration_validation.json',stats)
    plot_sections=['全部 interval × 0.5（中央 1→0.5；其餘 2→1）'] if args.halve_all else args.section
    if args.nodes:plot_sections=[f'直接指定不等距節點，共 {len(nodes)-1} 格；完整設定見 requested_nodes.json']
    plot(out,results,stats,plot_sections,args.base_width,parent is not None,'erf 基準')
    manifest['status']='complete';save(out/'manifest.json',manifest)
    save(out/'artifact_hashes.json',{f.name:sha(f) for f in out.iterdir() if f.is_file() and f.name!='artifact_hashes.json'})
    print(json.dumps(results,indent=2),flush=True)

if __name__=='__main__': main()
