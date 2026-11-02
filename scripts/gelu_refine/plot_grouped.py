"""Reorder saved GELU panels by explicit parent relationships, without rerunning experiments."""
import argparse,json,shutil,math
from pathlib import Path
import matplotlib.patches as patches
import plot_sequence as plot
import run as runner

def section_style(ax,cells,pieces=None,adaptive_tick_labels=False,center_tick_labels=False):
    """Shared white-background style; gaps are drawing space, not new intervals."""
    boundaries=sorted({float(r[k]) for r in cells for k in ['left','right']})
    ax.set_xlim(boundaries[0],boundaries[-1])
    points_to_x=(boundaries[-1]-boundaries[0])/(ax.figure.get_figwidth()*ax.get_position().width*72)
    half_gaps={}
    for x in boundaries:
        if x in [boundaries[0],boundaries[-1]]:half_gaps[x]=0;continue
        if pieces is None:
            touching=[float(r['right'])-float(r['left']) for r in cells if float(r['left'])==x or float(r['right'])==x]
        else:
            touching=[float(r['right'])-float(r['left']) for r in pieces
                      if (float(r['left'])==x and r['cell_left']==x) or (float(r['right'])==x and r['cell_right']==x)]
        half_gaps[x]=min(.6*points_to_x,.3*min(touching))
    # A cell may lose space at both ends: cap their combined loss at 30%.
    # Signed pieces only have gaps at original section boundaries.
    reductions={x:1.0 for x in boundaries}
    for row in (cells if pieces is None else pieces):
        left,right=float(row['left']),float(row['right'])
        ends=[x for x,outer in [(left,pieces is None or left==row['cell_left']),
                               (right,pieces is None or right==row['cell_right'])]
              if outer and x in half_gaps]
        loss=sum(half_gaps[x] for x in ends)
        if loss>.3*(right-left):
            factor=.3*(right-left)/loss
            for x in ends:reductions[x]=min(reductions[x],factor)
    half_gaps={x:gap*reductions[x] for x,gap in half_gaps.items()}
    # Keep every section boundary as a tick, but space dense numeric labels.
    stride=max(1,math.ceil((len(boundaries)-1)/32))
    major=boundaries[::stride]
    if major[-1]!=boundaries[-1]:major.append(boundaries[-1])
    # Nonuniform grids can pack many labels into a small central region even
    # when the total label count is low. Keep all boundary ticks below.
    if any(b-a<.5-1e-12 for a,b in zip(major,major[1:])):
        spaced=[major[0]]
        for x in major[1:]:
            if x-spaced[-1]>=.5-1e-12:spaced.append(x)
        if spaced[-1]!=boundaries[-1]:
            if boundaries[-1]-spaced[-1]<.5-1e-12:spaced.pop()
            spaced.append(boundaries[-1])
        major=spaced
    if adaptive_tick_labels:
        from matplotlib.textpath import TextPath
        from matplotlib.font_manager import FontProperties
        font=FontProperties(size=10)
        widths={x:TextPath((0,0),f'{x:g}',prop=font).get_extents().width for x in major}
        def separated(a,b):
            return (b-a)/points_to_x >= (widths[a]+widths[b])/2+6
        spaced=[major[0]]
        for x in major[1:-1]:
            if separated(spaced[-1],x):spaced.append(x)
        while len(spaced)>1 and not separated(spaced[-1],major[-1]):spaced.pop()
        spaced.append(major[-1]);major=spaced
    minor=[x for x in boundaries if x not in major]
    labels=[f'{x:g}' for x in major]
    ax.set_xticks(major,labels,fontsize=10,rotation=0)
    if center_tick_labels:
        for label in ax.get_xticklabels():label.set_horizontalalignment('center')
    ax.set_xticks(minor,minor=True)
    ax.tick_params(axis='x',which='minor',colors='#98a2b3',length=1.8,width=.5)
    ax.tick_params(axis='both',colors='#475467',length=3,width=.7,pad=6)
    ax.grid(axis='y',color='#dce1e7',lw=.65,alpha=.65,zorder=0)
    for side in ['top','right']:ax.spines[side].set_visible(False)
    for side in ['left','bottom']:ax.spines[side].set_color('#98a2b3');ax.spines[side].set_linewidth(.7)
    ax.yaxis.label.set_color('#344054')
    record=dict(section_style='white_background_narrow_section_gaps',section_boundaries=boundaries,x_tick_labels=labels,x_tick_positions=major,minor_section_tick_positions=minor,
                section_half_gaps=[dict(boundary=x,half_gap=v,half_gap_points=v/points_to_x) for x,v in half_gaps.items()],
                tiny_piece_minimum_retained_width_fraction=.7)
    return record


def comparison_table(ax,parent_metric,metric,parent_id,current_id,bbox=None):
    rows=[['版本','top-1 match','PPL 相對變化（vs erf）','PPL'],
          [f'起點 {parent_id}',f'{parent_metric["last_token_top1_match_pct"]:.4f}%',f'{parent_metric["delta_ppl_pct"]:+.6f}%',f'{parent_metric["ppl"]:.8f}'],
          [f'結果 {current_id}',f'{metric["last_token_top1_match_pct"]:.4f}%',f'{metric["delta_ppl_pct"]:+.6f}%',f'{metric["ppl"]:.8f}']]
    table=ax.table(cellText=rows,colWidths=[.21,.23,.32,.24],cellLoc='center',bbox=bbox or [0,1.035,1,.38])
    table.auto_set_font_size(False);table.set_fontsize(12)
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor('#d9e1ec');cell.set_linewidth(.6)
        cell.set_facecolor('#eef1f5' if row==0 else ('#e8f0fc' if row==2 else 'white'))
        if row in [0,2]:cell.get_text().set_weight('bold')
        if row==2:cell.get_text().set_color('#234c82')
    highlighted=[]
    for col,key,higher_better in [(1,'last_token_top1_match_pct',True),(2,'delta_ppl_pct',False)]:
        parent_value=parent_metric[key] if higher_better else abs(parent_metric[key])
        current_value=metric[key] if higher_better else abs(metric[key])
        precision=4 if higher_better else 6
        if round(parent_value,precision)==round(current_value,precision):continue
        parent_wins=parent_value>current_value if higher_better else parent_value<current_value
        row=1 if parent_wins else 2
        table[row,col].get_text().set_color('#c62828')
        table[row,col].get_text().set_weight('bold')
        highlighted.append(dict(row=row,column=col,metric=key,version=parent_id if parent_wins else current_id))
    return rows,highlighted

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--layout',type=Path,default=Path(__file__).with_name('grouped_layout.json'))
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();src=args.source.resolve();out=args.output.resolve()
    assert not out.exists(),'Use a new output directory'
    saved=json.loads((src/'overview_figure_manifest.json').read_text())
    stats=json.loads((src/'interval_stats.json').read_text())
    layout=json.loads(args.layout.read_text());entries=[r for g in layout['groups'] for r in g['panels']]
    source_panels={r['metric']['condition']:r for r in saved['panels']}
    aliases=layout.get('aliases',[])
    omitted={r['condition'] for r in aliases}
    active_omitted=omitted & set(source_panels)
    assert len(entries)+len(active_omitted)==len(source_panels)
    assert {r['condition'] for r in entries}|active_omitted==set(source_panels)
    results_by_condition={r['condition']:r for r in json.loads((src/'results.json').read_text())}
    by_id={r['id']:r for r in entries}
    for alias in aliases:
        other=by_id[alias['same_as']]['condition']
        for key in ['ppl','delta_ppl_pct','last_token_top1_match_pct']:
            assert results_by_condition[alias['condition']][key]==source_panels[other]['metric'][key]
        cells=lambda condition:[(s['left'],s['right'],float(s['uniform_interval_mae'])) for s in stats if s['condition']==condition]
        assert cells(alias['condition'])==cells(other),'Only identical grids and results may be omitted'
    assert len({r['id'] for r in entries})==len(entries)
    seen={}
    for r in entries:
        rows=[s for s in stats if s['condition']==r['condition']]
        nodes=sorted({s[k] for s in rows for k in ['left','right']})
        if r['parent'] is not None:
            assert r['parent'] in seen,'Parents must precede children'
            if r.get('coefficient_compensation',False):
                domain=r.get('plot_domain',saved['plot_domain'])
                assert [x for x in seen[r['parent']] if domain[0]<=x<=domain[1]]==nodes,'Coefficient compensation must retain every visible parent cell'
                assert all(s.get('approximation_kind') in ['remez_cubic','shared_degree8','remez_degree8'] for s in rows)
            else:
                assert set(seen[r['parent']])<set(nodes),'Child must strictly refine parent nodes'
        seen[r['id']]=nodes
    out.mkdir(parents=True)
    plot.plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'svg.fonttype':'none','pdf.fonttype':42,'font.size':12})
    metrics_by_id={r['id']:source_panels[r['condition']]['metric'] for r in entries}
    erf_metric=dict(ppl=saved['baseline_ppl'],delta_ppl_pct=0,last_token_top1_match_pct=100)
    height=2.2+len(entries)*4.5+len(layout['groups'])*.75+.5
    fig=plot.plt.figure(figsize=(16,height))
    fig.text(.09,1-.35/height,'GELU 實驗分組總覽：按起點與實驗關係排列',fontsize=23,va='top')
    fig.text(.09,1-.88/height,'藍底＝結果；紅字＝top-1 match 較高、PPL 相對變化絕對值較小；PPL 數值不標紅。',fontsize=12,va='top')
    fig.text(.09,1-1.28/height,f'所有 PPL 相對變化與 top-1 match 都比較 erf GELU baseline（PPL = {saved["baseline_ppl"]:.8f}）。\nGPT-2 / WikiText-2 test / 2,185 段 / 最多 64 tokens / 全部 12 層替換 / 未量化',fontsize=11,va='top',linespacing=1.5)
    cursor=height-2.2;records=[]
    for group in layout['groups']:
        fig.add_artist(patches.Rectangle((.085,(cursor-.5)/height),.89,.46/height,transform=fig.transFigure,facecolor='#e8eef8',edgecolor='none'))
        fig.text(.095,(cursor-.12)/height,group['title'],fontsize=18,va='top',weight='bold',color='#234c82')
        cursor-=.75
        for entry in group['panels']:
            original=source_panels[entry['condition']];metric=original['metric']
            rows=[s for s in stats if s['condition']==entry['condition']]
            limit=entry.get('ymax',original['ylim'][1]);independent=original.get('independent_y_axis',False) or 'ymax' in entry
            ax=fig.add_axes([.09,(cursor-1.45-2.3)/height,.88,2.3/height])
            record=plot.panel(ax,metric,rows,entry['title'],limit)
            record.update(section_style(ax,rows,adaptive_tick_labels=entry.get('adaptive_tick_labels',False),center_tick_labels=entry.get('center_tick_labels',False)))
            gaps={r['boundary']:r['half_gap'] for r in record['section_half_gaps']}
            drawn=[]
            for bar,cell in zip(ax.containers[0].patches,rows):
                left=float(cell['left']);right=float(cell['right'])
                l=left+gaps[left];r=right-gaps[right]
                assert r>l
                bar.set_x(l);bar.set_width(r-l)
                drawn.append(dict(original_left=left,original_right=right,drawn_left=l,drawn_right=r,height=bar.get_height()))
            record['drawn_bars']=drawn
            ax.set_title('',loc='left')
            for text in list(ax.texts):text.remove()
            fig.text(.09,(cursor-.05)/height,entry['title'],fontsize=17,va='top')
            parent_id=entry['parent'] or 'erf GELU'
            parent_metric=metrics_by_id[entry['parent']] if entry['parent'] else erf_metric
            comparison_rows,highlighted=comparison_table(ax,parent_metric,metric,parent_id,entry['id'])
            record.update(id=entry['id'],parent=entry['parent'],group=group['title'],ylim=[0,limit],independent_y_axis=independent)
            if 'plot_domain' in entry:record['plot_domain']=entry['plot_domain']
            record.update(comparison_parent_id=parent_id,comparison_parent_metric=parent_metric,comparison_rows=comparison_rows)
            record.update(highlighted_cells=highlighted)
            records.append(record)
            cursor-=4.5
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    assert all(fig.bbox.contains(b.x0,b.y0) and fig.bbox.contains(b.x1,b.y1) for b in [t.get_window_extent(renderer) for t in fig.texts])
    for ext in ['png','svg','pdf']:fig.savefig(out/f'overview.{ext}',dpi=150)
    plot.plt.close(fig)
    runner.save(out/'overview_figure_manifest.json',dict(panels=records,groups=layout['groups'],aliases=aliases,shared_ylim=saved['shared_ylim'],plot_domain=saved['plot_domain'],baseline_ppl=saved['baseline_ppl'],source_directory=str(src),reused_experiment_data=True))
    for name in ['baseline_erf.json','results.json','results.csv','interval_stats.json']:shutil.copy2(src/name,out/name)
    shutil.copy2(args.layout,out/'grouped_layout.json')
    (out/'source').mkdir()
    for name in ['plot_grouped.py','plot_sequence.py','run.py']:shutil.copy2(Path(__file__).parent/name,out/'source'/name)
    shutil.copy2(args.layout,out/'source/grouped_layout.json')
    runner.save(out/'manifest.json',dict(status='complete',source_directory=str(src),panels=len(records),pdf_pages=1,unique_conditions=True,metric_reference='erf GELU',reused_experiment_data=True,layout_sha256=runner.sha(args.layout),unchanged_data_sha256={name:runner.sha(out/name) for name in ['baseline_erf.json','results.json','results.csv','interval_stats.json']}))
    print(f'Grouped figure complete: {len(records)} unique panels, {len(layout["groups"])} groups, parent relationships checked',flush=True)
if __name__=='__main__':main()
