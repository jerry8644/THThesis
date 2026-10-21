"""Append cumulative refinement panels to an existing experiment sequence."""
import argparse,csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import run as runner


def panel(ax,metric,stats,title,ymax):
    mids=[(s['left']+s['right'])/2 for s in stats]
    ax.bar(mids,[float(s['uniform_interval_mae'])*1e6 for s in stats],width=[(s['right']-s['left'])*.86 for s in stats],color='#3564bb',zorder=3)
    labels=[f'[{s["left"]:g}, {s["right"]:g})' for s in stats]
    ax.set_xticks(mids,labels,rotation=45,ha='right',fontsize=11)
    ax.set_xlim(-8.1,8.1);ax.set_ylim(0,ymax);ax.grid(axis='y',alpha=.2,zorder=0)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.set_ylabel('格內平均絕對誤差 U（×10⁻⁶）',fontsize=12)
    ax.set_title(title,loc='left',pad=51,fontsize=17)
    text=f'Last-token top-1 match: {metric["last_token_top1_match_pct"]:.4f}% ({metric["matching_paragraphs"]:,} / {metric["paragraphs"]:,})\nPPL: {metric["ppl"]:.8f} | PPL 相對變化: {metric["delta_ppl_pct"]:+.6f}%'
    ax.text(1,1.045,text,transform=ax.transAxes,ha='right',va='bottom',fontsize=11,linespacing=1.4)
    return dict(title=title,bars=len(stats),labels=labels,metric=metric)

def draw(panels,baseline,out,basename,description,ymax,baseline_name='erf 基準',panel_ymax=None):
    panel_ymax=panel_ymax or {}
    height=3.9*len(panels)+2.5
    fig=plt.figure(figsize=(16,height))
    fig.text(.09,1-.35/height,'GELU 區段逐步拆細：平均近似誤差與模型結果',fontsize=23,va='top')
    fig.text(.09,1-.85/height,description,fontsize=12,va='top')
    fig.text(.09,1-1.22/height,f'GPT-2 / WikiText-2 test / 2,185 段 / 最多 64 tokens / 全部 12 層替換 / 未量化\n{baseline_name} PPL = {baseline["ppl"]:.8f}；top-1 比較每段最後位置；PPL 變化皆相對上述 baseline。',fontsize=11,va='top',linespacing=1.5)
    records=[]
    for i,(metric,stats,title) in enumerate(panels):
        top=height-2.5-i*3.9
        ax=fig.add_axes([.09,(top-2.3)/height,.88,2.3/height])
        independent=metric['condition'] in panel_ymax
        limit=panel_ymax.get(metric['condition'],ymax)
        records.append(panel(ax,metric,stats,title,limit))
        records[-1].update(ylim=[0,limit],independent_y_axis=independent)
        if independent:
            ax.text(.01,.95,'縱軸獨立放大',transform=ax.transAxes,ha='left',va='top',fontsize=11,bbox=dict(facecolor='white',edgecolor='none',alpha=.9))
    scale_note='標示的面板使用獨立縱軸；其餘面板共用尺度。' if panel_ymax else '所有面板共用縱軸。'
    fig.text(.09,.22/height,'柱高：格內均勻連續輸入的平均絕對誤差；'+scale_note+'圖示 [-8,8]，模型近似表 [-64,64]。',fontsize=11)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    assert all(fig.bbox.contains(b.x0,b.y0) and fig.bbox.contains(b.x1,b.y1) for b in [t.get_window_extent(renderer) for t in fig.texts]),'Figure text exceeds canvas'
    for ext in ['png','svg','pdf']:fig.savefig(out/f'{basename}.{ext}',dpi=150)
    plt.close(fig)
    runner.save(out/f'{basename}_figure_manifest.json',dict(panels=records,shared_ylim=[0,ymax],plot_domain=[-8,8],baseline_ppl=baseline['ppl']))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--experiment',action='append',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    assert len(args.experiment)>=1
    out=args.output.resolve();assert not out.exists(),'Use a new output directory';out.mkdir(parents=True)
    plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'svg.fonttype':'none','pdf.fonttype':42,'font.size':12})
    panels=[];metrics=[];all_stats=[];baseline=None
    for i,directory in enumerate(args.experiment):
        directory=directory.resolve();manifest=json.loads((directory/'manifest.json').read_text());assert manifest['status']=='complete'
        rows=json.loads((directory/'results.json').read_text());stats=json.loads((directory/'integration_validation.json').read_text())
        if baseline is None:
            baseline=rows[0];panels.append((rows[1],[s for s in stats if s['condition']=='original'],f'原 h={manifest["base_width"]:g}'))
            metrics.append(dict(stage='original_h2',**rows[1]))
        else:
            assert rows[0]==baseline
            assert Path(manifest['parent_directory']).resolve()==args.experiment[i-1].resolve(), 'Experiments must be a cumulative chain'
            assert rows[1]['ppl']==panels[-1][0]['ppl']
        title=('已完成：' if i==0 else f'第 {i} 輪：再把 ')+', '.join('['+s.split(':')[0]+','+s.split(':')[1]+'] 拆成 interval='+s.split(':')[2] for s in manifest['sections'])+('（保留前面改動）' if i else '')
        selected=[s for s in stats if s['condition']=='refined'];panels.append((rows[2],selected,title))
        stage=f'refinement_{i}';metrics.append(dict(stage=stage,**rows[2]))
        all_stats.extend(dict(stage=stage,**s) for s in selected)
    ymax=max(float(s['uniform_interval_mae'])*1e6 for _,stats,_ in panels for s in stats)*1.2
    draw(panels,baseline,out,'sequence','由上到下依序累積拆細；下方每一輪都保留前面的改動。',ymax)
    for i,directory in enumerate(args.experiment[1:],1):
        draw([panels[i+1]],baseline,directory.resolve(),'stage',f'累積拆細第 {i} 輪；其餘區段沿用前一輪。',ymax)
    runner.save(out/'results.json',metrics);runner.save(out/'interval_stats.json',all_stats)
    fields=list(dict.fromkeys(k for r in metrics for k in r))
    with (out/'results.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(metrics)
    print('Sequence figure complete',flush=True)
if __name__=='__main__':main()
