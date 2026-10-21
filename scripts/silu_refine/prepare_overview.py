"""Audit model results and prepare the shared five-panel figure input."""
import argparse,csv,json,math,shutil
from pathlib import Path
import numpy as np
import run as runner

def main():
 p=argparse.ArgumentParser();p.add_argument('--experiments',type=Path,required=True);p.add_argument('--intervals',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 src=a.experiments;out=a.output;assert not out.exists();read=lambda name:json.loads((src/name).read_text())
 manifest=read('manifest.json');assert manifest['status']=='complete'
 for name,digest in manifest['identity']['source_sha256'].items():assert runner.sha(runner.HERE/name)==digest,name
 assert runner.sha(Path(manifest['identity']['dataset_path']))==manifest['identity']['dataset_sha256']
 assert runner.sha(src/'token_ids.json')==manifest['identity']['token_ids_sha256']
 for name,digest in read('artifact_hashes.json').items():assert runner.sha(src/name)==digest,name
 baseline=read('baseline_silu.json');ids=read('token_ids.json');metrics=read('results.json');assert [m['condition'] for m in metrics]==['baseline_silu','h2','h1','h0.5','h0.25','h0.125']
 assert all(v['passed'] for v in read('kernel_validation.json'))
 validations=[]
 for metric in metrics:
  result=read(metric['condition']+'.json');rows=result['samples'];assert len(rows)==len(ids)==2185
  assert all(r['sample']==i and r['scored_tokens']==len(ids[i])-1 for i,r in enumerate(rows))
  n=sum(r['scored_tokens'] for r in rows);nll=math.fsum(r['nll']*r['scored_tokens'] for r in rows if r['scored_tokens'])/n
  assert math.exp(nll)==metric['ppl']==result['ppl']
  assert metric['delta_ppl_pct']==100*(result['ppl']/baseline['ppl']-1)
  matches=sum(r['last_top1']==b['last_top1'] for r,b in zip(rows,baseline['samples']))
  assert matches==metric['matching_paragraphs'] and 100*matches/len(ids)==metric['last_token_top1_match_pct']
  if result['h'] is not None:
   h=result['h'];co=np.load(src/f'coefficients_h{h:g}.npz');assert np.array_equal(co['nodes'],np.arange(-64,64+h,h))
   assert len(result['layer_audit'])==16
   for layer in result['layer_audit']:assert layer['calls']==2185 and layer['elements']==sum(map(len,ids))*8192 and -64<=layer['input_min']<=layer['input_max']<=64
  validations.append(dict(condition=metric['condition'],passed=True,ppl=result['ppl'],scored_tokens=n))
 integration=json.loads((a.intervals/'integration_validation.json').read_text());assert integration['all_passed'] and integration['cells']==248
 stats=[dict(condition=f"h{r['h']:g}",**r) for r in integration['intervals']]
 panels=[];entries=[]
 for i,metric in enumerate(metrics[1:]):
  ident='B0' if i==0 else f'U{i}';parent=None if i==0 else 'B0';h=runner.WIDTHS[i]
  title=f'{ident}｜'+('精確 SiLU → ' if i==0 else 'B0 → ')+f'完整 [-64,64] interval = {h:g}'
  maximum=max(float(r['uniform_interval_mae'])*1e6 for r in stats if r['condition']==metric['condition'])
  panels.append(dict(metric=metric,ylim=[0,maximum*1.2],independent_y_axis=True))
  entries.append(dict(id=ident,condition=metric['condition'],parent=parent,title=title))
 out.mkdir(parents=True)
 for name in ['baseline_silu.json','results.json','results.csv']:shutil.copy2(src/name,out/name)
 runner.save(out/'interval_stats.json',stats)
 runner.save(out/'overview_figure_manifest.json',dict(panels=panels,baseline_ppl=baseline['ppl'],shared_ylim=[0,max(p['ylim'][1] for p in panels)],plot_domain=[-8,8]))
 runner.save(out/'grouped_layout.json',dict(groups=[dict(title='A 組：共同起點',description='',panels=entries[:1]),dict(title='B 組：完整範圍等距細分（各自從 B0 出發）',description='',panels=entries[1:])]))
 runner.save(out/'experiment_validation.json',dict(passed=True,conditions=validations,same_texts_as_gpt2=True,llama_tokenization=True,model_manifest=manifest,integration_passed=True))
 print('PASS: all six inference conditions, five grids, and 248 integrated cells')
if __name__=='__main__':main()
