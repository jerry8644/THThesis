"""Finalize the frozen U1 recursive-frequency 12-local-cell comparison."""
import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import run as runner


def call(script, args, logfile=None):
    cmd = [sys.executable, str(runner.HERE/script), *map(str,args)]
    if logfile:
        with logfile.open('w') as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    else:
        subprocess.run(cmd, check=True)


def prepare(out):
    search = out/'search'
    protocol = json.loads((out/'protocol.json').read_text())
    assert runner.sha(out/'protocol.json') == (out/'protocol.sha256').read_text().strip()
    m = json.loads((search/'manifest.json').read_text())
    assert m['status'] == 'complete' and m['steps'] == 6 and m['selection_domain'] == [-4,2]
    hashes = json.loads((search/'artifact_hashes.json').read_text())
    for name,digest in hashes.items():
        assert runner.sha(search/name) == digest
    parent = runner.ROOT/protocol['parent']
    parent_coeff = np.load(parent/'coefficients.npz')
    base = parent_coeff['nodes']
    ids = json.loads((runner.DEFAULT_REFERENCE/'token_ids.json').read_text())
    expected = sum(map(len,ids))*3072
    steps=[]
    for step in range(7):
        d = search/f'step_{step:02}'
        assert json.loads((d/'validation.json').read_text())['passed']
        c = np.load(d/'coefficients.npz'); n = c['nodes']
        counts = np.load(d/'counts.npz')
        assert np.array_equal(counts['nodes'], n) and np.all(counts['counts'].sum(1)==expected)
        assert sum((n[:-1]>=-4)&(n[1:]<=2)) == 6+step
        assert np.array_equal(n[(n<=-4)|(n>=2)], base[(base<=-4)|(base>=2)])
        for j,(a,b) in enumerate(zip(base,base[1:])):
            if b<=-4 or a>=2:
                k=int(np.searchsorted(n,a))
                assert n[k+1] == b
                assert np.array_equal(c['values'][k:k+2],parent_coeff['values'][j:j+2])
                assert np.array_equal(c['cell_slopes'][2*k:2*k+2],parent_coeff['cell_slopes'][2*j:2*j+2])
        r = json.loads((d/'refined.json').read_text())
        nll=math.fsum(v['nll']*v['scored_tokens'] for v in r['samples'] if v['scored_tokens'])/113711
        assert math.exp(nll) == r['ppl']
        row=dict(step=step,local_cells=6+step,ppl=r['ppl'],local_nodes=n[(n>=-4)&(n<=2)].tolist())
        if step < 6:
            pooled = counts['counts'].sum(0)
            eligible=[j for j,(a,b) in enumerate(zip(n,n[1:])) if -4<=a<b<=2]
            j=max(eligible,key=lambda j:(int(pooled[j]),-n[j]))
            choice=json.loads((d/'next_selection.json').read_text())
            assert choice['left']==n[j] and choice['right']==n[j+1] and choice['count']==int(pooled[j])
            next_n=np.load(search/f'step_{step+1:02}'/'coefficients.npz')['nodes']
            assert np.array_equal(next_n,np.sort(np.append(n,(n[j]+n[j+1])/2)))
            row['next_split']=choice
        steps.append(row)
    assert any(r['next_split']['width']<1 for r in steps[:-1]), 'No recursive split actually occurred'
    runner.save(out/'selection_validation.json',dict(passed=True,all_7_states_validated=True,
                all_actual_counts_checked=True,each_choice_is_current_maximum=True,
                outside_nodes_values_slopes_identical=True,all_full_ppl_recomputed=True,steps=steps))
    (out/'nodes').mkdir()
    final=np.load(search/'step_06/coefficients.npz')['nodes']
    runner.save(out/'nodes/RF12.json',final.tolist())
    control=runner.ROOT/protocol['primary_uniform_control']
    runner.save(out/'nodes/UF12.json',np.load(control/'coefficients.npz')['nodes'].tolist())
    items=[dict(id='UF12',sections=[],nodes_file='nodes/UF12.json',local_cells=12,
                title='U1 → UF12｜[-4,2] 均勻 interval=0.5；區域12格；其餘1',reused_directory=str(control)),
           dict(id='RF12',sections=[],nodes_file='nodes/RF12.json',local_cells=12,
                title='U1 → RF12｜[-4,2] 按頻率重複對半拆細；區域12格；其餘1')]
    for item in items:
        item['nodes_sha256']=runner.sha(out/item['nodes_file'])
    plan=dict(parent=protocol['parent'],parent_id='U1',outside_width=1,count_domain=[-4,2],target_local_cells=12,
              group_title='W 組｜U1 局部12格：均勻與可重複拆細的頻率策略',minimum_ymax=0,
              experiments=items,selection_protocol_sha256=runner.sha(out/'protocol.json'),
              note='Only final configuration and equal-budget uniform control added; intermediate states retained as selection history; no PPL-based selection')
    runner.save(out/'search_plan.json',plan)
    (out/'search_plan.sha256').write_text(runner.sha(out/'search_plan.json')+'\n')
    runner.save(out/'candidate_freeze.json',dict(nodes_sha256=items[1]['nodes_sha256'],
                protocol_sha256=runner.sha(out/'protocol.json'),selection_validation_sha256=runner.sha(out/'selection_validation.json'),
                independent_of_ppl_ranking=True,fixed_before_output_fidelity_evaluation=True))
    (out/'candidate_freeze.sha256').write_text(runner.sha(out/'candidate_freeze.json')+'\n')
    shutil.copytree(control,out/'UF12')
    runner.save(out/'uniform_control_provenance.json',dict(source=str(control),reused=True,
                original_coefficients_sha256=runner.sha(control/'coefficients.npz'),
                original_results_sha256=runner.sha(control/'refined.json')))
    print('RF12: fresh standard inference from frozen nodes',flush=True)
    call('run.py',['--parent',parent,'--nodes',out/'nodes/RF12.json','--output',out/'RF12'],out/'RF12.log')
    a=np.load(out/'RF12/coefficients.npz');b=np.load(search/'step_06/coefficients.npz')
    assert all(np.array_equal(a[k],b[k]) for k in a.files)
    actual=json.loads((out/'RF12/refined.json').read_text());prior=json.loads((search/'step_06/refined.json').read_text())
    assert actual['samples']==prior['samples'] and actual['ppl']==prior['ppl']
    call('audit.py',[out/'RF12'],out/'RF12_audit.log')
    runner.save(out/'standard_rerun_validation.json',dict(passed=True,all_coefficients_identical=True,
                all_2185_sample_scores_identical=True,all_113711_positions_scored=True,
                direct_formula_audit_passed=True))
    runner.save(out/'search_complete.json',dict(complete=True,all_audits_passed=True,
                final_local_cells=12,matched_uniform_control=True,recursive_child_split_occurred=True,
                no_performance_success_claim_before_fidelity=True))
    runner.save(out/'fidelity_cases.json',dict(U1=protocol['parent'].removeprefix('output/'),
                UF12=str(out/'UF12'),RF12=str(out/'RF12'),U2='gelu-b0-uniform-fine-2026-10-06/U2'))
    print('PREPARED AND AUDITED',flush=True)


def stage(out):
    assert json.loads((out/'search_complete.json').read_text())['all_audits_passed']
    previous=runner.ROOT/'output/gelu-overview-parent-comparison-2026-10-06'
    signed=runner.ROOT/'output/gelu-overview-signed-parent-comparison-2026-10-06'
    backup=out/'previous_overview';assert not backup.exists();(backup/'pdf').mkdir(parents=True)
    for stem in ['gelu_overview_parent_comparison_2026-10-06','gelu_overview_signed_parent_comparison_2026-10-06']:
        shutil.copy2(runner.ROOT/'output/pdf'/f'{stem}.pdf',backup/'pdf'/f'{stem}.pdf')
        shutil.copy2(runner.ROOT/'output'/f'{stem}.zip',backup/f'{stem}.zip')
    for kind,src in [('absolute',previous),('signed',signed)]:
        (backup/kind).mkdir()
        for name in ['overview_figure_manifest.json','grouped_layout.json','artifact_hashes.json']:
            shutil.copy2(src/name,backup/kind/name)
    layout=json.loads((previous/'grouped_layout.json').read_text())
    plan=json.loads((out/'search_plan.json').read_text());panels=[]
    args=['--previous',previous,'--output',out/'extended']
    for item in plan['experiments']:
        name=item['id'];stats=json.loads((out/name/'integration_validation.json').read_text())
        ymax=1.2*max(float(r['uniform_interval_mae'])*1e6 for r in stats if r['condition']=='refined')
        panels.append(dict(id=name,condition=name,parent='U1',title=item['title'],ymax=ymax,
                           adaptive_tick_labels=True,center_tick_labels=True,adaptive_root_labels=True))
        args += ['--experiment',out/name,'--title',item['title']]
    layout['groups'].append(dict(title=plan['group_title'],description='',panels=panels))
    runner.save(out/'grouped_layout.json',layout)
    call('extend_overview.py',args,out/'extend.log')
    em=json.loads((out/'extended/manifest.json').read_text())
    em.update(fresh_new_inference=False,inference_provenance=dict(UF12='reused verified full-data experiment',RF12='fresh full-data standard rerun identical to final dynamic state'))
    runner.save(out/'extended/manifest.json',em)
    call('plot_grouped.py',['--source',out/'extended','--layout',out/'grouped_layout.json','--output',out/'absolute'],out/'absolute_plot.log')
    call('plot_signed_grouped.py',['--source',out/'absolute','--base-pdf',out/'absolute/overview.pdf',
         '--output',out/'signed','--validated-cache',signed],out/'signed_plot.log')
    call('audit_overview_geometry.py',['--source',out/'absolute','--previous',previous],out/'absolute_geometry.log')
    call('audit_overview_geometry.py',['--source',out/'signed','--previous',signed],out/'signed_geometry.log')
    call('check_overview_alignment.py',['--absolute-source',out/'absolute','--signed-source',out/'signed',
         '--absolute-pdf',out/'absolute/overview.pdf','--signed-pdf',out/'signed/overview.pdf','--output',out/'pair_alignment.json'],out/'alignment.log')
    print('STAGED PAIR',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','stage']);p.add_argument('output',type=Path)
    a=p.parse_args();globals()[a.action](a.output.resolve())
