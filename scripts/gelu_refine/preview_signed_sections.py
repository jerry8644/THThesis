"""Preview section brackets on one saved signed-error panel."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch,Rectangle
from matplotlib import transforms
from matplotlib.ticker import MaxNLocator
from plot_grouped import comparison_table

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--panel',default='B0')
    p.add_argument('--style',choices=['brackets','columns','purple','gray'],default='brackets')
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();src=args.source
    saved=json.loads((src/'overview_figure_manifest.json').read_text())
    panel=next(r for r in saved['panels'] if r['id']==args.panel)
    pieces=[r for r in json.loads((src/'signed_interval_stats.json').read_text()) if r['condition']==panel['metric']['condition']]
    cells=sorted({(r['cell_left'],r['cell_right']) for r in pieces})
    plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'font.size':12})
    columns=args.style in ['columns','purple','gray']
    purple=args.style in ['purple','gray']
    fig=plt.figure(figsize=(16,6.8));ax=fig.add_axes([.09,.23 if columns else .25,.88,.4 if columns else .45])
    fig.text(.09,.96,f'{panel["title"]}｜section 範圍標示預覽',fontsize=21,va='top')
    rows,highlights=comparison_table(ax,panel['comparison_parent_metric'],panel['metric'],panel['comparison_parent_id'],panel['id'],bbox=[0,1.035 if purple else 1.18,1,.38] if columns else None)
    assert rows==panel['comparison_rows'] and highlights==panel['highlighted_cells']
    for i,(left,right) in enumerate(cells):
        if i%2==0:ax.axvspan(left,right,color='#e4e4e4' if args.style=='gray' else ('#e1c9f2' if purple else ('#e3ebf5' if columns else '#eaf0f7')),alpha=.85 if purple else (.8 if columns else .6),zorder=0)
    for r in pieces:
        left,right=float(r['left']),float(r['right'])
        ax.bar((left+right)/2,float(r['signed_mean_error'])*1e6,width=right-left,color='#3564bb' if r['sign']>0 else '#e37c34',linewidth=0,zorder=3)
    for x in sorted({x for cell in cells for x in cell}):ax.axvline(x,color='#777777' if args.style=='gray' else ('#45566c' if columns else '#8493a5'),ls='-' if columns else '--',lw=1 if args.style=='gray' else (1.3 if columns else .8),alpha=1 if columns else .65,zorder=4 if columns else 2)
    ax.axhline(0,color='#404040',lw=1.2,zorder=4)
    ax.set_xlim(-8 if columns else -8.1,8 if columns else 8.1);ax.set_ylim(panel['ylim']);ax.set_xticks(sorted({x for c in cells for x in c}) if columns else [])
    ax.yaxis.set_major_locator(MaxNLocator(6));ax.grid(axis='y',alpha=.2,zorder=1)
    ax.set_ylabel('每個同號小段的平均 error（×10⁻⁶）',fontsize=12)
    ax.legend(handles=[Patch(color='#3564bb',label='正 error'),Patch(color='#e37c34',label='負 error')],loc='upper center' if columns else 'upper left',bbox_to_anchor=(.5,-.17) if columns else (0,1),ncol=2 if columns else 1,frameon=False)
    span=panel['ylim'][1]-panel['ylim'][0]
    for i,x in enumerate(panel['sign_changes']):
        ax.plot(x,0,marker='D',ms=5,color='#99711e',markeredgecolor='white',zorder=5)
        label=f'x ≈ {x:+.5f}' if abs(x-round(x))>1e-8 else f'x = {x:+g}'
        ax.annotate(label,xy=(x,0),xytext=(x+(-.15 if x<0 else .15),-span*(.06 if i%2==0 else .14)),fontsize=9,color='#99711e',ha='right' if x<0 else 'left',arrowprops=dict(arrowstyle='-',color='#99711e',lw=.7),bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1),zorder=6)
    transform=transforms.blended_transform_factory(ax.transData,ax.transAxes)
    for i,(left,right) in enumerate(cells):
        # Exact endpoints group all signed pieces from the same original cell.
        if columns:
            if not purple:
                ax.add_patch(Rectangle((left,1),right-left,.13,transform=transform,facecolor='#d4e1f0' if i%2==0 else '#f3f5f8',edgecolor='#45566c',linewidth=1.3,clip_on=False))
                ax.text((left+right)/2,1.065,f'[{left:g}, {right:g})',transform=transform,ha='center',va='center',fontsize=15,weight='bold',color='#24354c')
        else:
            ax.plot([left,left,right,right],[-.055,-.105,-.105,-.055],transform=transform,color='#33475d',lw=1.15,clip_on=False)
            ax.text((left+right)/2,-.145,f'[{left:g}, {right:g})',transform=transform,ha='center',va='top',fontsize=13,color='#33475d')
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    texts=list(fig.texts)+[t for t in ax.texts if '[' in t.get_text()]
    for t in texts:
        b=t.get_window_extent(renderer);assert fig.bbox.contains(b.x0,b.y0) and fig.bbox.contains(b.x1,b.y1)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=180);plt.close(fig)
    report={'panel':panel['id'],'style':args.style,'cells':cells,'signed_bars':len(pieces),'section_boundaries_exact':True,'metrics_and_highlights_unchanged':True,'production_pdfs_unchanged':True}
    args.output.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(f'Preview complete: {len(cells)} section brackets and {len(pieces)} signed bars')
if __name__=='__main__':main()
