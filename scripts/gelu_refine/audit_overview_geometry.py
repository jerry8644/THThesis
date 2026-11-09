"""Validate plotted bars, model tables, dense ticks, and section spacing against saved numeric data."""
import argparse,json,math,re,xml.etree.ElementTree as ET
from pathlib import Path
from pypdf import PdfReader
NS={'s':'http://www.w3.org/2000/svg'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--previous',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args();src=args.source
    read=lambda f:json.loads((src/f).read_text())
    manifest=read('overview_figure_manifest.json');panels=manifest['panels'];signed=(src/'signed_interval_stats.json').exists()
    numeric=read('signed_interval_stats.json' if signed else 'interval_stats.json');base_numeric=read('interval_stats.json') if signed else numeric
    metrics={r['condition']:r for r in read('results.json')}
    baseline=read('baseline_erf.json');assert baseline['ppl']==manifest['baseline_ppl']
    root=ET.parse(src/'overview.svg').getroot()
    axes=[g for g in root.iter('{'+NS['s']+'}g') if re.fullmatch('axes_\\d+',g.get('id',''))]
    assert len(axes)==len(panels)
    old={r['id']:r for r in json.loads((args.previous/'overview_figure_manifest.json').read_text())['panels']} if args.previous else {}
    widths=[];bar_count=0;cells_checked=0;highlight_count=0;grids=[];approximations=[]
    for ax,panel in zip(axes,panels):
        c=panel['metric']['condition'];rows=[r for r in numeric if r['condition']==c]
        assert panel['metric']==metrics[c]
        assert abs(panel['metric']['delta_ppl_pct']-100*(metrics[c]['ppl']/baseline['ppl']-1))<1e-12
        if panel['id'] in old:
            for key in ['parent','title','metric','labels','ylim','comparison_rows','highlighted_cells','section_boundaries','drawn_bars']:
                assert old[panel['id']][key]==panel[key],(panel['id'],key)
        bds=panel['section_boundaries'];grids.append(tuple(bds))
        base_rows=[r for r in base_numeric if r['condition']==c] if signed else rows
        approximations.append((tuple(bds),tuple((r.get('approximation_kind','endpoint_hermite'),(r['delta'],) if r.get('approximation_kind')=='fixed_output_error' else (r['epsilon'],) if r.get('approximation_kind')=='uniform_random_output_error' else tuple(r.get('positive_residual_coefficients',[])) if r.get('approximation_kind') in ['remez_cubic','shared_degree8','remez_degree8'] else ()) for r in base_rows)))
        assert sorted(panel['x_tick_positions']+panel['minor_section_tick_positions'])==bds
        assert len(panel['x_tick_labels'])==len(panel['x_tick_positions'])
        assert panel['x_tick_labels']==[f'{x:g}' for x in panel['x_tick_positions']]
        xaxis=next(g for g in ax.iter('{'+NS['s']+'}g') if re.fullmatch(r'matplotlib.axis_\d+',g.get('id','')))
        tick_uses=[float(u.get('x')) for g in xaxis.findall('./s:g',NS) if re.fullmatch(r'xtick_\d+',g.get('id','')) for u in g.findall('.//s:use',NS) if u.get('x') is not None]
        domain=panel.get('plot_domain',manifest['plot_domain']);assert [bds[0],bds[-1]]==domain
        expected_ticks=[103.68+(x-domain[0])/(domain[1]-domain[0])*.88*16*72 for x in bds]
        assert len(tick_uses)==len(expected_ticks)
        assert all(abs(a-b)<2e-6 for a,b in zip(sorted(tick_uses),expected_ticks))
        for gap in panel['section_half_gaps']:assert 0<=gap['half_gap_points']<=.6000001
        paths=[x for x in ax.findall('.//s:path',NS) if any('fill: '+col in x.get('style','') for col in ['#3564bb','#e37c34'])]
        if signed:paths=paths[:-2]  # Legend swatches are not numeric bars.
        assert len(paths)==len(rows)==len(panel['drawn_bars'])
        axis_width=.88*16*72
        for path,row,drawn in zip(paths,rows,panel['drawn_bars']):
            left,right=float(row['left']),float(row['right'])
            assert drawn['original_left']==left and drawn['original_right']==right
            value=float(row['signed_mean_error'] if signed else row['uniform_interval_mae'])*1e6
            assert panel['ylim'][0]<=value<=panel['ylim'][1], (panel['id'],'bar clipped by y-axis',value)
            assert drawn['height']==value
            if signed:
                if left!=row['cell_left']:assert drawn['drawn_left']==left
                if right!=row['cell_right']:assert drawn['drawn_right']==right
            v=list(map(float,re.findall(r'-?\d+(?:\.\d+)?',path.get('d'))));xs=v[::2];ys=v[1::2]
            l=103.68+(drawn['drawn_left']-domain[0])/(domain[1]-domain[0])*axis_width
            w=(drawn['drawn_right']-drawn['drawn_left'])/(domain[1]-domain[0])*axis_width
            h=abs(value)/(panel['ylim'][1]-panel['ylim'][0])*(2.55 if signed else 2.3)*72
            assert max(abs(min(xs)-l),abs(max(xs)-min(xs)-w),abs(max(ys)-min(ys)-h))<2e-6
            expected='#3564bb' if not signed or row['sign']>0 else '#e37c34'
            assert 'fill: '+expected in path.get('style','')
            ratio=(drawn['drawn_right']-drawn['drawn_left'])/(right-left)
            assert ratio>=.699999; widths.append(ratio)
        table=next(g for g in ax.iter('{'+NS['s']+'}g') if re.fullmatch('table_\\d+',g.get('id','')))
        texts=list(table.iter('{'+NS['s']+'}text'));assert len(texts)==12
        expectedtext=[x for row in panel['comparison_rows'] for x in row]
        assert [''.join(t.itertext()) for t in texts]==expectedtext
        red={(h['row'],h['column']) for h in panel['highlighted_cells']}
        for i,t in enumerate(texts):assert ('#c62828' in t.get('style',''))==((i//4,i%4) in red)
        assert all(col!=3 for _,col in red)
        assert not any('#e4e4e4' in q.get('style','') or '#777777' in q.get('style','') for q in ax.findall('.//s:path',NS))
        bar_count+=len(paths);cells_checked+=12;highlight_count+=len(red)
    assert len(set(approximations))==len(approximations),'Duplicate grid and approximation'
    pdf=PdfReader(src/'overview.pdf');assert len(pdf.pages)==1
    assert '縱軸獨立放大' not in pdf.pages[0].extract_text()
    report=dict(passed=True,panels=len(panels),groups=len(manifest['groups']),pdf_pages=1,svg_bars=bar_count,
                comparison_cells_checked=cells_checked,highlighted_cells=highlight_count,
                actual_numeric_bar_heights_widths_and_colors_verified=True,all_tick_boundaries_preserved=True,
                minimum_retained_piece_width_fraction=min(widths),raw_ppl_not_highlighted=True,
                all_visible_grids_unique=len(set(grids))==len(grids),all_visible_approximations_unique=True,previous_panels_preserved=bool(old),metric_reference='erf GELU')
    (args.output or src/'geometry_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(f'PASS: {len(panels)} panels, {bar_count} bars, {cells_checked} table cells; numeric geometry and dense ticks verified')
if __name__=='__main__':main()
