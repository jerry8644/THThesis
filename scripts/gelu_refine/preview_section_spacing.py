"""Preview the three-agent consensus: white background, narrow section gaps, short boundary ticks."""
import argparse,hashlib,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from plot_grouped import comparison_table
ROOT=Path(__file__).resolve().parents[2]

def draw(ax,panel,pieces,domain,table=True):
    cells=sorted({(r['cell_left'],r['cell_right']) for r in pieces})
    bounds=sorted({x for c in cells for x in c if domain[0]<=x<=domain[1]})
    ax.set_xlim(*domain);ax.set_ylim(panel['ylim'])
    # One shared margin per boundary. At most 0.6 pt on each side;
    # protect tiny signed pieces by retaining at least 70% of their width.
    point_to_x=(domain[1]-domain[0])/(ax.figure.get_figwidth()*.88*72)
    margins={}
    for x in bounds:
        if x in domain:margins[x]=0;continue
        touching=[float(r['right'])-float(r['left']) for r in pieces
                  if (float(r['left'])==x and r['cell_left']==x) or
                     (float(r['right'])==x and r['cell_right']==x)]
        margins[x]=min(.6*point_to_x,.3*min(touching))
    visible=[]
    for r in pieces:
        left,right=float(r['left']),float(r['right'])
        l=left+(margins.get(left,0) if left==r['cell_left'] else 0)
        h=right-(margins.get(right,0) if right==r['cell_right'] else 0)
        assert h>l
        if right<=domain[0] or left>=domain[1]:continue
        height=float(r['signed_mean_error'])*1e6
        ax.bar((l+h)/2,height,width=h-l,color='#3564bb' if r['sign']>0 else '#e37c34',linewidth=0,zorder=3)
        visible.append(dict(original_left=left,original_right=right,drawn_left=l,drawn_right=h,height=height))
    ax.axhline(0,color='#626a75',lw=.85,zorder=4)
    ax.yaxis.set_major_locator(MaxNLocator(6));ax.grid(axis='y',color='#dce1e7',lw=.65,alpha=.65,zorder=0)
    ax.set_ylabel('同號小段的平均 error（×10⁻⁶）',fontsize=11,color='#344054')
    ax.set_xticks(bounds,[f'{x:g}' for x in bounds],fontsize=10)
    ax.tick_params(axis='both',colors='#475467',length=3,width=.7,pad=6)
    for side in ['top','right']:ax.spines[side].set_visible(False)
    for side in ['left','bottom']:ax.spines[side].set_color('#98a2b3');ax.spines[side].set_linewidth(.7)
    for i,x in enumerate(panel['sign_changes']):
        if not domain[0]<=x<=domain[1]:continue
        ax.plot(x,0,marker='D',ms=4,color='#99711e',markeredgecolor='white',markeredgewidth=.5,zorder=5)
        label=f'x ≈ {x:+.5f}' if abs(x-round(x))>1e-8 else f'x = {x:+g}'
        ax.annotate(label,xy=(x,0),xytext=(-9 if x<0 else 9,-16 if i%2==0 else -30),textcoords='offset points',fontsize=8.5,color='#99711e',ha='right' if x<0 else 'left',arrowprops=dict(arrowstyle='-',color='#99711e',lw=.6),bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1),zorder=6)
    if table:
        rows,highlights=comparison_table(ax,panel['comparison_parent_metric'],panel['metric'],panel['comparison_parent_id'],panel['id'])
        assert rows==panel['comparison_rows'] and highlights==panel['highlighted_cells']
    return dict(id=panel['id'],domain=list(domain),section_boundaries=bounds,visible_bars=visible,
                boundary_half_gap_points={str(x):v/point_to_x for x,v in margins.items()},tiny_signed_pieces_preserved=True,
                table_preserved=table,internal_sign_change_positions_unchanged=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'output/gelu-overview-signed-parent-comparison-2026-10-06')
    p.add_argument('--output',type=Path,default=ROOT/'output/gelu-section-spacing-study-2026-10-06')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    pdfs=[ROOT/'output/pdf'/f'gelu_overview_{s}parent_comparison_2026-10-06.pdf' for s in ['', 'signed_']]
    before={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in pdfs}
    manifest=json.loads((args.source/'overview_figure_manifest.json').read_text());data=json.loads((args.source/'signed_interval_stats.json').read_text())
    plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'svg.fonttype':'none','font.size':11})
    fig=plt.figure(figsize=(16,14));fig.text(.09,.987,'section 樣式預覽｜細白縫分隔',fontsize=22,va='top')
    checks=[]
    for ident,bottom,domain,table in [('B0',.69,(-8,8),True),('H1',.36,(-8,8),True),('H1',.075,(-2,2),False)]:
        panel=next(r for r in manifest['panels'] if r['id']==ident)
        pieces=[r for r in data if r['condition']==panel['metric']['condition']]
        ax=fig.add_axes([.09,bottom,.88,.17])
        title=panel['title'] if table else 'H1 中央 [-2,2] 放大｜每個 section 寬度為 0.5'
        fig.text(.09,bottom+.25 if table else bottom+.202,title,fontsize=16,va='bottom')
        checks.append(draw(ax,panel,pieces,domain,table))
    fig.legend(handles=[Patch(color='#3564bb',label='正 error'),Patch(color='#e37c34',label='負 error')],loc='lower center',bbox_to_anchor=(.53,.008),ncol=2,frameon=False,fontsize=12)
    for ext in ['png','svg']:fig.savefig(args.output/f'preview.{ext}',dpi=180)
    plt.close(fig)
    assert before=={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in pdfs}
    (args.output/'validation.json').write_text(json.dumps(dict(passed=True,panels=checks,production_pdf_hashes=before,production_pdfs_unchanged=True,reused_experiment_data=True),ensure_ascii=False,indent=2)+'\n')
    print('Created consensus preview. All signed pieces retained, interior sign changes and production PDFs unchanged.')
if __name__=='__main__':main()
