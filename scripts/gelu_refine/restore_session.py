"""Render all fresh session figures and replace active artifacts after preserving them."""
import argparse,csv,json,shutil,xml.etree.ElementTree as ET
from pathlib import Path
import matplotlib.pyplot as plt
import run as runner
from plot_sequence import draw

NAMES={'center_interval1':'gelu-h2-refined-center-2026-10-05','negative_step1':'gelu-h2-refined-negative-step1-2026-10-05','negative_step2':'gelu-h2-refined-negative-step2-2026-10-05','symmetric_outer':'gelu-h2-symmetric-outer-half-2026-10-05','symmetric_full':'gelu-h2-symmetric-full-half-2026-10-05'}
PARENTS={'center_interval1':'h2','negative_step1':'center_interval1','negative_step2':'negative_step1','symmetric_outer':'center_interval1','symmetric_full':'symmetric_outer'}
SECTIONS={'center_interval1':['-2:0:1','0:2:1'],'negative_step1':['-2:-1:.5'],'negative_step2':['-1:0:.5'],'symmetric_outer':['-2:-1:.5','1:2:.5'],'symmetric_full':['-1:0:.5','0:1:.5']}
TITLES={'h2':'原 h=2','center_interval1':'中央 [-2,2] interval=1','negative_step1':'單側第 1 輪：再拆 [-2,-1]，interval=0.5','negative_step2':'單側第 2 輪：再拆 [-1,0]，interval=0.5','symmetric_outer':'對稱第 1 組：從 interval=1 起始，外側兩格拆成 0.5','symmetric_full':'對稱第 2 組：再拆中央兩格，[-2,2] 全部為 0.5'}

def hashes(directory):
    runner.save(directory/'artifact_hashes.json',{f.name:runner.sha(f) for f in directory.iterdir() if f.is_file() and f.name!='artifact_hashes.json'})
def csvsave(path,rows):
    with path.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);args=p.parse_args();fresh=args.output.resolve();root=runner.ROOT
    manifest=json.loads((fresh/'manifest.json').read_text());assert manifest['status']=='complete'
    baseline=json.loads((fresh/'baseline_erf.json').read_text());rows=json.loads((fresh/'results.json').read_text());metrics={r['condition']:r for r in rows};stats={name:json.loads((fresh/name/'integration_validation.json').read_text()) for name in TITLES}
    figdir=fresh/'figures';figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'svg.fonttype':'none','pdf.fonttype':42,'font.size':12})
    ymax=max(float(r['uniform_interval_mae'])*1e6 for ss in stats.values() for r in ss)*1.2
    sym_ymax=max(float(r['uniform_interval_mae'])*1e6 for name in ['center_interval1','symmetric_outer','symmetric_full'] for r in stats[name])*1.2
    plans={
      'initial_comparison':['h2','center_interval1'],
      'negative_step1_comparison':['center_interval1','negative_step1'],
      'negative_step2_comparison':['negative_step1','negative_step2'],
      'negative_step1_stage':['negative_step1'],
      'negative_step2_stage':['negative_step2'],
      'negative_sequence':['h2','center_interval1','negative_step1','negative_step2'],
      'symmetric_outer_comparison':['center_interval1','symmetric_outer'],
      'symmetric_full_comparison':['symmetric_outer','symmetric_full'],
      'symmetric_outer_start_comparison':['center_interval1','symmetric_outer'],
      'symmetric_full_start_comparison':['center_interval1','symmetric_full'],
      'all_conditions':list(TITLES)}
    reviews=[]
    for filename,names in plans.items():
        description='全部數據重新計算；top-1 match 與 PPL 相對變化一律比較本次 erf GELU baseline。'
        draw([(metrics[n],stats[n],TITLES[n]) for n in names],metrics['baseline_erf'],figdir,filename,description,sym_ymax if filename.startswith('symmetric') else ymax,baseline_name='本次 erf GELU baseline')
        svg=(figdir/(filename+'.svg')).read_text();count=sum('#3564bb' in e.attrib.get('style','') for e in ET.fromstring(svg).iter() if e.tag.endswith('path'))
        assert count==sum(len(stats[n]) for n in names)
        assert 'interval=1 baseline' not in svg
        for name in names:
            assert f'{metrics[name]["last_token_top1_match_pct"]:.4f}%' in svg
            assert f'{metrics[name]["delta_ppl_pct"]:+.6f}%' in svg
        reviews.append(dict(figure=filename,conditions=names,bars=count,metric_reference='same-run erf',metrics_verified=True))
    runner.save(fresh/'figure_validation.json',dict(passed=True,figures=reviews,pdf_visual_review_pending=True))
    # Preserve all previous active outputs before replacing their data and charts.
    backup=fresh/'previous_artifacts';assert not backup.exists();backup.mkdir()
    active=[root/'output'/n for n in NAMES.values()]+[root/'output/gelu-h2-refined-sequence-2026-10-05',root/'output/gelu-h2-symmetric-baseline1-results-2026-10-05']
    for directory in active:shutil.copytree(directory,backup/directory.name)
    pdfbackup=backup/'pdf';pdfbackup.mkdir()
    for file in (root/'output/pdf').glob('gelu_h2_*.pdf'):shutil.copy2(file,pdfbackup/file.name)
    # Compatible fresh reference for future single-experiment runs.
    reference=fresh/'reference';reference.mkdir()
    for name in ['run_model.py','run_intervals.py']:shutil.copy2(fresh/'source'/name,reference/name)
    shutil.copy2(runner.DEFAULT_REFERENCE/'native.cpp',reference/'native.cpp')
    shutil.copy2(fresh/'baseline_erf.json',reference/'baseline_erf.json');shutil.copy2(fresh/'h2/inference.json',reference/'h2.json');shutil.copy2(fresh/'token_ids.json',reference/'token_ids.json')
    rm=dict(manifest);rm['source_sha256']={n:runner.sha(reference/n) for n in ['run_model.py','native.cpp']};rm['reference_template_note']='Native uniform source is a template; actual fresh inference source hashes are in the parent manifest.'
    runner.save(reference/'manifest.json',rm);hashes(reference)
    # Standard refinement artifacts, with exact fresh-run provenance.
    for name,oldname in NAMES.items():
        directory=root/'output'/oldname;parent_name=PARENTS[name];parent_path=root/'output'/NAMES[parent_name] if parent_name!='h2' else None
        result=json.loads((fresh/name/'inference.json').read_text());parent_result=json.loads((fresh/parent_name/'inference.json').read_text())
        for oldfile,newfile in [('refined.json','inference.json'),('coefficients.npz','coefficients.npz'),('kernel_validation.json','kernel_validation.json')]:shutil.copy2(fresh/name/newfile,directory/oldfile)
        for file in ['baseline_erf.json','h2.json','token_ids.json','manifest.json','run_model.py','run_intervals.py']:shutil.copy2(reference/file,directory/('reference_'+file))
        if parent_path:
            shutil.copy2(parent_path/'manifest.json',directory/'parent_manifest.json');shutil.copy2(fresh/parent_name/'inference.json',directory/'parent_refined.json');shutil.copy2(fresh/parent_name/'coefficients.npz',directory/'parent_coefficients.npz')
        if (directory/'comparison_baseline.json').exists():shutil.copy2(fresh/'baseline_erf.json',directory/'comparison_baseline.json')
        result_rows=[metrics['baseline_erf'],dict(metrics[parent_name],condition='original'),dict(metrics[name],condition='refined')]
        runner.save(directory/'results.json',result_rows);csvsave(directory/'results.csv',result_rows)
        compare_stats=[dict(s,condition='original') for s in stats[parent_name]]+[dict(s,condition='refined') for s in stats[name]]
        runner.save(directory/'integration_validation.json',compare_stats)
        with (directory/'interval_stats.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=['condition','left','right','h','uniform_interval_mae']);writer.writeheader();writer.writerows({k:s[k] for k in writer.fieldnames} for s in compare_stats)
        m=dict(status='complete',base_width=2,sections=SECTIONS[name],table_nodes=manifest['configurations'][name],reference_directory=str(reference),parent_directory=str(parent_path) if parent_path else None,metric_baseline_directory=None,metric_reference='fresh erf GELU',fresh_run_directory=str(fresh),fresh_baseline=True,fresh_variant_inference=True,fresh_variant_coefficients=True,historical_results_reused=False,parent_files={f.name:runner.sha(f) for f in directory.glob('parent_*') if f.is_file()},reference_files={f.name:runner.sha(f) for f in directory.glob('reference_*') if f.is_file()},execution_source_sha256=manifest['source_sha256'],quantization=False,all_12_layers_replaced=True)
        runner.save(directory/'manifest.json',m);runner.save(directory/'audit_validation.json',dict(json.loads((fresh/'audit_validation.json').read_text()),condition=name))
        (directory/'RESULTS.txt').write_text('已全部重新計算。top-1與PPL相對變化一律與本次erf GELU baseline比較。\n完整結果：'+str(fresh/'RESULTS.txt')+'\n')
    # Restore every previously generated chart name.
    mapping={
      ('center_interval1','comparison'):'initial_comparison',
      ('negative_step1','comparison'):'negative_step1_comparison',('negative_step1','stage'):'negative_step1_stage',
      ('negative_step2','comparison'):'negative_step2_comparison',('negative_step2','stage'):'negative_step2_stage',
      ('symmetric_outer','comparison'):'symmetric_outer_comparison',('symmetric_outer','baseline_comparison'):'symmetric_outer_start_comparison',
      ('symmetric_full','comparison'):'symmetric_full_comparison',('symmetric_full','baseline_comparison'):'symmetric_full_start_comparison'}
    for (condition,oldbase),newbase in mapping.items():
        directory=root/'output'/NAMES[condition]
        for ext in ['png','svg','pdf']:shutil.copy2(figdir/(newbase+'.'+ext),directory/(oldbase+'.'+ext))
        shutil.copy2(figdir/(newbase+'_figure_manifest.json'),directory/(oldbase+'_figure_manifest.json'))
    seq=root/'output/gelu-h2-refined-sequence-2026-10-05'
    for ext in ['png','svg','pdf']:shutil.copy2(figdir/('negative_sequence.'+ext),seq/('sequence.'+ext))
    shutil.copy2(figdir/'negative_sequence_figure_manifest.json',seq/'sequence_figure_manifest.json')
    runner.save(seq/'results.json',[metrics[n] for n in ['h2','center_interval1','negative_step1','negative_step2']]);csvsave(seq/'results.csv',[metrics[n] for n in ['h2','center_interval1','negative_step1','negative_step2']])
    runner.save(seq/'interval_stats.json',[dict(s,stage=n) for n in ['h2','center_interval1','negative_step1','negative_step2'] for s in stats[n]])
    sym=root/'output/gelu-h2-symmetric-baseline1-results-2026-10-05'
    runner.save(sym/'results.json',[metrics[n] for n in ['center_interval1','symmetric_outer','symmetric_full']]);csvsave(sym/'results.csv',[metrics[n] for n in ['center_interval1','symmetric_outer','symmetric_full']]);runner.save(sym/'manifest.json',dict(metric_reference='fresh erf GELU',fresh_run_directory=str(fresh),start_condition='center_interval1'))
    for directory in [seq,sym]:
        (directory/'RESULTS.txt').write_text('已全部重新計算。比較基準固定為本次erf GELU。完整結果：'+str(fresh/'RESULTS.txt')+'\n')
        runner.save(directory/'validation.json',dict(passed=True,fresh_run=str(fresh),metric_reference='erf'))
    pdfmapping={'gelu_h2_refined_center_2026-10-05.pdf':'initial_comparison','gelu_h2_refined_negative_step1_2026-10-05.pdf':'negative_step1_stage','gelu_h2_refined_negative_step2_2026-10-05.pdf':'negative_step2_stage','gelu_h2_refined_sequence_2026-10-05.pdf':'negative_sequence','gelu_h2_symmetric_group1_baseline1_2026-10-05.pdf':'symmetric_outer_start_comparison','gelu_h2_symmetric_group2_baseline1_2026-10-05.pdf':'symmetric_full_start_comparison'}
    for filename,newbase in pdfmapping.items():shutil.copy2(figdir/(newbase+'.pdf'),root/'output/pdf'/filename)
    shutil.copy2(figdir/'all_conditions.pdf',root/'output/pdf/gelu_session_erf_recomputed_all_2026-10-05.pdf')
    for directory in active:
        for file in ['run.py','native.cpp','audit.py','plot_sequence.py','plot_selected.py','README.txt']:
            shutil.copy2(runner.HERE/file,directory/file)
        hashes(directory)
    runner.save(fresh/'replaced_artifacts.json',dict(previous_backup=str(backup),active_directories=[str(d) for d in active],pdf_mapping=pdfmapping,figure_mapping={f'{n}/{old}':new for (n,old),new in mapping.items()}))
    print('ALL SESSION FIGURES REBUILT AND ACTIVE ARTIFACTS REPLACED',flush=True)
if __name__=='__main__':main()
