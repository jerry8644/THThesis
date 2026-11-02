"""Append new experiment panels once to a single-page erf-referenced overview."""
import argparse,csv,json,shutil
from pathlib import Path
import matplotlib.pyplot as plt
import run as runner
from plot_sequence import draw

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--experiment',type=Path,action='append',required=True)
    p.add_argument('--title',action='append',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--new-plot-domain',nargs=2,type=float,help='Display range for newly added experiments only')
    args=p.parse_args();assert len(args.experiment)==len(args.title)
    previous=args.previous.resolve();out=args.output.resolve();assert not out.exists(),'Use a fresh directory';out.mkdir(parents=True)
    figure_manifest=previous/'overview_figure_manifest.json'
    if not figure_manifest.exists():figure_manifest=previous/'figures/all_conditions_figure_manifest.json'
    saved=json.loads(figure_manifest.read_text());baseline=json.loads((previous/'baseline_erf.json').read_text());baseline_metric=runner.summary(baseline,baseline,'baseline_erf')
    previous_stats=json.loads((previous/'interval_stats.json').read_text()) if (previous/'interval_stats.json').exists() else None
    panels=[];all_stats=[];results=[baseline_metric];provenance=[]
    for panel in saved['panels']:
        metric=panel['metric'];name=metric['condition']
        if previous_stats is None:stats=json.loads((previous/name/'integration_validation.json').read_text())
        else:stats=[s for s in previous_stats if s['condition']==name]
        assert len(stats)==panel['bars']
        panels.append((metric,stats,panel['title']));results.append(metric);all_stats.extend(dict(s,condition=name) for s in stats)
    # Keep data for identical settings omitted from the visible layout.
    # Future grouping still validates these aliases without drawing them twice.
    if (previous/'results.json').exists():
        visible={r['condition'] for r in results}
        hidden=[r for r in json.loads((previous/'results.json').read_text()) if r['condition'] not in visible]
        results.extend(hidden)
        hidden_conditions={r['condition'] for r in hidden}
        if previous_stats is not None:
            all_stats.extend(r for r in previous_stats if r['condition'] in hidden_conditions)
    for directory,title in zip(args.experiment,args.title):
        directory=directory.resolve();manifest=json.loads((directory/'manifest.json').read_text());assert manifest['status']=='complete' and manifest.get('metric_baseline_directory') is None
        assert runner.sha(directory/'reference_baseline_erf.json')==runner.sha(previous/'baseline_erf.json'),'Every panel must share the same erf baseline'
        assert json.loads((directory/'audit_validation.json').read_text())['passed']
        result=json.loads((directory/'refined.json').read_text());name=directory.name
        assert name not in [r['condition'] for r in results],'Duplicate experiment'
        metric=runner.summary(result,baseline,name)
        stats=[dict(s,condition=name) for s in json.loads((directory/'integration_validation.json').read_text()) if s['condition']=='refined']
        if args.new_plot_domain:
            a,b=args.new_plot_domain;assert a<b
            stats=[s for s in stats if a<=s['left']<s['right']<=b]
            assert stats and stats[0]['left']==a and stats[-1]['right']==b
        panels.append((metric,stats,title));results.append(metric);all_stats.extend(stats)
        provenance.append(dict(directory=str(directory),sections=manifest['sections'],refinement_mode=manifest.get('refinement_mode','selected_sections'),requested_nodes_sha256=manifest.get('requested_nodes_sha256'),table_nodes=manifest['table_nodes'],inference_sha256=runner.sha(directory/'refined.json'),audit_sha256=runner.sha(directory/'audit_validation.json')))
    ymax=max(float(s['uniform_interval_mae'])*1e6 for s in all_stats)*1.2
    plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'svg.fonttype':'none','pdf.fonttype':42,'font.size':12})
    panel_ymax={p['metric']['condition']:p['ylim'][1] for p in saved['panels'] if p.get('independent_y_axis')}
    draw(panels,baseline_metric,out,'overview','每個版本只出現一次；新增路線從中央 interval=1 開始。所有指標比較同一份 erf GELU baseline。',ymax,baseline_name='erf GELU baseline',panel_ymax=panel_ymax)
    shutil.copy2(previous/'baseline_erf.json',out/'baseline_erf.json');runner.save(out/'results.json',results);runner.save(out/'interval_stats.json',all_stats)
    with (out/'results.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    runner.save(out/'manifest.json',dict(status='complete',previous_overview=str(previous),new_experiments=provenance,metric_reference='erf GELU',panels=len(panels),pdf_pages=1,reused_previous_panels=True,fresh_new_inference=True))
    shutil.copy2(Path(__file__),out/'extend_overview.py')
    print(json.dumps(results[-len(args.experiment):],indent=2),flush=True)
if __name__=='__main__':main()
