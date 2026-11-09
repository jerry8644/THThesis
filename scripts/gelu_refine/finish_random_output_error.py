"""Add uniform-noise distribution expectations and measured metrics to both overviews."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import run as runner

def read(p):return json.loads(p.read_text())

def call(script,args,out,name):
    with (out/name).open('w') as f:
        subprocess.run([sys.executable,str(runner.HERE/script),*map(str,args)],stdout=f,stderr=subprocess.STDOUT,check=True)

def stage(out, fixed=False):
    assert read(out/'completion.json')['passed']
    previous=runner.ROOT/'output/gelu-overview-parent-comparison-2026-10-06'
    signed=runner.ROOT/'output/gelu-overview-signed-parent-comparison-2026-10-06'
    backup=out/'previous_overview';(backup/'pdf').mkdir(parents=True,exist_ok=False)
    for stem in ['gelu_overview_parent_comparison_2026-10-06','gelu_overview_signed_parent_comparison_2026-10-06']:
        shutil.copy2(runner.ROOT/'output/pdf'/f'{stem}.pdf',backup/'pdf'/f'{stem}.pdf')
        shutil.copy2(runner.ROOT/'output'/f'{stem}.zip',backup/f'{stem}.zip')
    for kind,src in [('absolute',previous),('signed',signed)]:
        (backup/kind).mkdir()
        for name in ['overview_figure_manifest.json','grouped_layout.json','artifact_hashes.json']:
            shutil.copy2(src/name,backup/kind/name)
    ext=out/'extended';ext.mkdir()
    manifest=read(previous/'overview_figure_manifest.json')
    stats=read(previous/'interval_stats.json');results=read(previous/'results.json')
    layout=read(previous/'grouped_layout.json');panels=[];experiments=[]
    plan=read(out/'plan.json')
    for c in plan['cases']:
        name=c['id'];r=read(out/name/'refined.json')
        baseline=read(previous/'baseline_erf.json')
        assert baseline['samples']==read(out/'baseline_control/baseline_erf.json')['samples']
        metric=runner.summary(r,baseline,name);results.append(metric)
        power={1:'¹',2:'²',3:'³'}[c['power']]
        if fixed:
            sign='+' if c['delta']>0 else '−'
            title=f'{name}｜每次 GELU 固定加入 {sign}10⁻{power}；全部輸入、12層'
            stats.append(dict(condition=name,left=-8.,right=8.,h=16.,
                              approximation_kind='fixed_output_error',delta=str(c['delta']),
                              uniform_interval_mae=str(abs(c['delta'])),
                              interpretation='Ideal added offset before final float32 rounding; not an interpolation cell'))
            ymax=abs(c['delta'])*1e6*1.2
        else:
            title=f'{name}｜每次 GELU 隨機加入 ±10⁻{power}；全部輸入、12層；一次實測'
            epsilon=str(c['epsilon']);mae=str(c['epsilon']/2)
            stats.append(dict(condition=name,left=-8.,right=8.,h=16.,
                          approximation_kind='uniform_random_output_error',epsilon=epsilon,
                          uniform_interval_mae=mae,expected_signed_error='0',
                          interpretation='Expectation over noise at each x; this is not an interpolation cell'))
            ymax=c['epsilon']/2*1e6*1.2
        manifest['panels'].append(dict(title=title,bars=1,labels=['[-8, 8)'],metric=metric,
                                       ylim=[0,ymax],independent_y_axis=True))
        panels.append(dict(id=name,condition=name,parent=None,title=title,ymax=ymax))
        experiments.append(dict(id=name,delta=c['delta']) if fixed else dict(id=name,epsilon=c['epsilon'],seed=c['seed']))
    group='Y 組｜固定正負偏移：每次輸出都加入相同數值（圖示取整前誤差）' if fixed else 'X 組｜均勻隨機誤差：絕對圖顯示期望 |error|，正負圖顯示期望 error'
    layout['groups'].append(dict(title=group,description='',panels=panels))
    runner.save(out/'grouped_layout.json',layout)
    runner.save(ext/'overview_figure_manifest.json',manifest)
    runner.save(ext/'interval_stats.json',stats);runner.save(ext/'results.json',results)
    with (ext/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    shutil.copy2(previous/'baseline_erf.json',ext/'baseline_erf.json')
    runner.save(ext/'manifest.json',dict(status='complete',previous_overview=str(previous),
                new_experiments=experiments,metric_reference='erf GELU',
                stochastic_error_curves_show_expectation=not fixed,panels=len(manifest['panels'])))
    runner.save(out/'search_plan.json',dict(experiments=experiments,group_title=group,
                experiment_type='fixed_output_error' if fixed else 'uniform_random_output_error',plan_sha256=runner.sha(out/'plan.json')))
    (out/'search_plan.sha256').write_text(runner.sha(out/'search_plan.json')+'\n')
    shutil.copy2(out/'results.json',out/'search_results.json')
    runner.save(out/'search_complete.json',dict(complete=True,all_audits_passed=True,search_performed=False))
    call('plot_grouped.py',['--source',ext,'--layout',out/'grouped_layout.json','--output',out/'absolute'],out,'absolute_plot.log')
    call('plot_signed_grouped.py',['--source',out/'absolute','--base-pdf',out/'absolute/overview.pdf',
         '--output',out/'signed','--validated-cache',signed],out,'signed_plot.log')
    for kind,old in [('absolute',previous),('signed',signed)]:
        call('audit_overview_geometry.py',['--source',out/kind,'--previous',old],out,kind+'_geometry.log')
    call('check_overview_alignment.py',['--absolute-source',out/'absolute','--signed-source',out/'signed',
         '--absolute-pdf',out/'absolute/overview.pdf','--signed-pdf',out/'signed/overview.pdf',
         '--output',out/'pair_alignment.json'],out,'alignment.log')
    print('STAGED: both overviews passed geometry and alignment',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();stage(a.output.resolve())
