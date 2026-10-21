"""Compare each refinement against a fixed chosen experiment baseline."""
import argparse,csv,json
from pathlib import Path
import matplotlib.pyplot as plt
import run as runner
from plot_sequence import draw

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--experiment',type=Path,action='append',required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve();assert not out.exists();out.mkdir(parents=True)
    base=args.baseline.resolve();reference=json.loads((base/'refined.json').read_text());erf=json.loads((base/'reference_baseline_erf.json').read_text())
    bm=runner.summary(reference,erf,'interval1_start');bm['last_token_top1_match_vs_erf_pct']=runner.summary(reference,erf,'baseline')['last_token_top1_match_pct'];bm['delta_ppl_vs_erf_pct']=100*(reference['ppl']/erf['ppl']-1)
    base_stats=[r for r in json.loads((base/'integration_validation.json').read_text()) if r['condition']=='refined'];metrics=[bm];groups=[]
    for i,directory in enumerate(args.experiment,1):
        directory=directory.resolve();manifest=json.loads((directory/'manifest.json').read_text());assert manifest['status']=='complete';assert manifest.get('metric_baseline_directory') is None, 'Metrics must compare with erf'
        assert runner.sha(directory/'reference_baseline_erf.json')==runner.sha(base/'reference_baseline_erf.json')
        result=json.loads((directory/'refined.json').read_text());metric=runner.summary(result,erf,f'group{i}');metric['last_token_top1_match_vs_erf_pct']=runner.summary(result,erf,f'group{i}')['last_token_top1_match_pct'];metric['delta_ppl_vs_erf_pct']=100*(result['ppl']/erf['ppl']-1)
        stats=[r for r in json.loads((directory/'integration_validation.json').read_text()) if r['condition']=='refined'];groups.append((directory,metric,stats));metrics.append(metric)
    ymax=max(float(r['uniform_interval_mae'])*1e6 for r in base_stats+[r for _,_,stats in groups for r in stats])*1.2
    plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'svg.fonttype':'none','pdf.fonttype':42,'font.size':12})
    for i,(directory,metric,stats) in enumerate(groups,1):
        title=f'第 {i} 組：外側兩格 interval=0.5' if i==1 else f'第 {i} 組：再加中央兩格，[-2,2] 全部 interval=0.5'
        description='第一組同時拆 [-2,-1]、[1,2]；第二組再拆 [-1,0]、[0,1]。其餘區段維持 h=2。'
        draw([(bm,base_stats,'起始版本：[-2,2] interval=1'),(metric,stats,title)],runner.summary(erf,erf,'baseline_erf'),directory,'baseline_comparison',description,ymax,baseline_name='erf GELU baseline')
    runner.save(out/'results.json',metrics)
    fields=list(dict.fromkeys(k for r in metrics for k in r))
    with (out/'results.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(metrics)
    runner.save(out/'manifest.json',dict(baseline_directory=str(base),experiment_directories=[str(x.resolve()) for x in args.experiment],metric_definition='Last-token top1 and PPL relative change versus erf GELU baseline',supplemental_reference='erf',plot_domain=[-8,8],shared_ylim=[0,ymax]))
    print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__':main()
