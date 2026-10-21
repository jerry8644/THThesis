"""Compare external section markers using existing signed data; do not edit production PDFs."""
import argparse,json,hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Patch
from matplotlib import transforms
from matplotlib.ticker import MaxNLocator
from plot_grouped import comparison_table

ROOT=Path(__file__).resolve().parents[2]

def draw(ax,panel,pieces,style,domain,table=True):
    cells=sorted({(r['cell_left'],r['cell_right']) for r in pieces if r['cell_right']>domain[0] and r['cell_left']<domain[1]})
    bounds=sorted({max(domain[0],min(domain[1],x)) for cell in cells for x in cell})
    ax.set_xlim(*domain);ax.set_ylim(panel['ylim'])
    for r in pieces:
        l,h=float(r['left']),float(r['right'])
        ax.bar((l+h)/2,float(r['signed_mean_error'])*1e6,width=h-l,color='#3564bb' if r['sign']>0 else '#e37c34',linewidth=0,zorder=3)
    for x in bounds:
        ax.axvline(x,color='#999999',lw=.7,ls='--',zorder=4,alpha=.65)
    ax.axhline(0,color='#404040',lw=1,zorder=4)
    ax.grid(axis='y',alpha=.18,zorder=0)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.set_ylabel('同號小段的平均 error（×10⁻⁶）',fontsize=11)
    ax.set_xticks(bounds);ax.tick_params(axis='x',labelbottom=False,length=3)
    trans=transforms.blended_transform_factory(ax.transData,ax.transAxes)
    pad=(domain[1]-domain[0])/ax.figure.get_figwidth()/.88/72*1.5
    for i,(l,h) in enumerate(cells):
        l=max(l,domain[0]);h=min(h,domain[1])
        if style=='brackets':
            top=-.055;bottom=-.12 if i%2==0 else -.17
            ax.plot([l+pad,l+pad,h-pad,h-pad],[top,bottom,bottom,top],transform=trans,color='#333333',lw=1.6,clip_on=False)
        else:
            ax.add_patch(Rectangle((l,-.17),h-l,.115,transform=trans,facecolor='#e8e8e8' if i%2==0 else 'white',edgecolor='#333333',lw=1.2,clip_on=False))
    ax.text(-.012,-.1125,'section',transform=ax.transAxes,ha='right',va='center',fontsize=9,color='#333333',clip_on=False)
    for x in bounds:
        ax.text(x,-.245,f'{x:g}',transform=trans,ha='center',va='center',fontsize=10,color='#222222',clip_on=False)
    span=panel['ylim'][1]-panel['ylim'][0]
    for i,x in enumerate(panel['sign_changes']):
        if not domain[0]<=x<=domain[1]:continue
        ax.plot(x,0,marker='D',ms=4.5,color='#99711e',markeredgecolor='white',zorder=5)
        label=f'x ≈ {x:+.5f}' if abs(x-round(x))>1e-8 else f'x = {x:+g}'
        # Short offsets in display points remain readable at either zoom level.
        ax.annotate(label,xy=(x,0),xytext=(-9 if x<0 else 9,-16 if i%2==0 else -30),textcoords='offset points',fontsize=8.5,color='#99711e',ha='right' if x<0 else 'left',arrowprops=dict(arrowstyle='-',color='#99711e',lw=.7),bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=1),zorder=6)
    if table:
        rows,highlights=comparison_table(ax,panel['comparison_parent_metric'],panel['metric'],panel['comparison_parent_id'],panel['id'])
        assert rows==panel['comparison_rows'] and highlights==panel['highlighted_cells']
    return {'id':panel['id'],'domain':list(domain),'section_boundaries':bounds,'sections':len(cells),'table_preserved':table}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'output/gelu-overview-signed-parent-comparison-2026-10-06')
    p.add_argument('--output',type=Path,default=ROOT/'output/gelu-section-readability-study-2026-10-06')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    pdfs=[ROOT/'output/pdf'/f'gelu_overview_{s}parent_comparison_2026-10-06.pdf' for s in ['', 'signed_']]
    hash_before={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in pdfs}
    manifest=json.loads((args.source/'overview_figure_manifest.json').read_text())
    data=json.loads((args.source/'signed_interval_stats.json').read_text())
    plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'font.size':11})
    for style,title in [('brackets','A｜下方獨立括號'),('strip','B｜下方獨立 section 格條')]:
        fig=plt.figure(figsize=(16,14));fig.text(.09,.987,title,fontsize=22,va='top')
        checks=[]
        for ident,bottom,domain,table in [('B0',.69,(-8,8),True),('H1',.36,(-8,8),True),('H1',.075,(-2,2),False)]:
            panel=next(r for r in manifest['panels'] if r['id']==ident)
            pieces=[r for r in data if r['condition']==panel['metric']['condition']]
            ax=fig.add_axes([.09,bottom,.88,.17])
            t=panel['title'] if table else 'H1 中央 [-2,2] 放大｜每個 section 寬度為 0.5'
            fig.text(.09,bottom+.25 if table else bottom+.202,t,fontsize=16,va='bottom')
            checks.append(draw(ax,panel,pieces,style,domain,table))
        fig.legend(handles=[Patch(color='#3564bb',label='正 error'),Patch(color='#e37c34',label='負 error')],loc='lower center',bbox_to_anchor=(.53,.008),ncol=2,frameon=False,fontsize=12)
        name=args.output/style
        fig.savefig(name.with_suffix('.png'),dpi=140)
        fig.savefig(name.with_suffix('.svg'))
        plt.close(fig)
        name.with_suffix('.json').write_text(json.dumps({'style':style,'panels':checks,'reused_experiment_data':True,'production_pdfs_unchanged':True},ensure_ascii=False,indent=2)+'\n')
    assert hash_before=={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in pdfs}
    print('Created A/B previews, including B0, H1, and central 0.5-section zoom. Production PDFs unchanged.')
if __name__=='__main__':main()
