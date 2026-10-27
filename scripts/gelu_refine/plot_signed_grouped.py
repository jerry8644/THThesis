"""Draw signed, root-split mean GELU errors using a saved grouped overview."""
import argparse,csv,hashlib,json,math,shutil,importlib.util
from pathlib import Path
import mpmath as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch,Rectangle
from matplotlib.ticker import MaxNLocator
import run as runner

def fine_axis_limit(value):
    """Readable independent limits even when error is much smaller than 25."""
    target=value*1.2
    if target<=0:return 1
    unit=10**math.floor(math.log10(target))
    return next(m*unit for m in [1,2,2.5,5,10] if m*unit>=target)

def segments_for_cell(row,module):
    with mp.workdps(90):
        a,b=mp.mpf(row['left']),mp.mpf(row['right']);h=b-a
        residual,primitive,roots=module.cell(a,h)
        saved=[mp.mpf(x) for x in row['checks']['high']['residual_roots']]
        assert len(saved)==len(roots) and all(abs(x-y)<mp.mpf('1e-55') for x,y in zip(saved,roots))
        f=lambda x:x*mp.erfc(-x/mp.sqrt(2))/2
        d=lambda x:mp.erfc(-x/mp.sqrt(2))/2+x*mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
        ya,yb,ma,mb=f(a),f(b),d(a),d(b)
        def direct(x):
            t=(x-a)/h;u=1-t
            return f(x)-(u*u*(1+2*t)*ya+t*u*u*h*ma+t*t*(3-2*t)*yb-t*t*u*h*mb)
        cuts=[a]+roots+[b];pieces=[];errors=[]
        for l,r in zip(cuts,cuts[1:]):
            area=primitive(r)-primitive(l);mean=area/(r-l);oracle=mp.quad(direct,[l,(l+r)/2,r])/(r-l)
            relative=abs(mean-oracle)/abs(mean);assert relative<mp.mpf('1e-35');errors.append(float(relative))
            assert all(mp.sign(direct(l+(r-l)*i/16))==mp.sign(mean) for i in range(1,16))
            pieces.append(dict(cell_left=float(a),cell_right=float(b),left=mp.nstr(l,70),right=mp.nstr(r,70),signed_mean_error=mp.nstr(mean,70),signed_area=mp.nstr(area,70),sign=int(mp.sign(mean))))
        rebuilt=mp.fsum(abs(mp.mpf(p['signed_area'])) for p in pieces)/h
        assert abs(rebuilt-mp.mpf(row['uniform_interval_mae']))/rebuilt<mp.mpf('1e-35')
        return dict(pieces=pieces,interior_roots=[mp.nstr(x,70) for x in roots],maximum_independent_relative_difference=max(errors),old_mae_reconstruction_passed=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--base-pdf',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--integration-source',type=Path,default=runner.DEFAULT_REFERENCE/'run_intervals.py')
    args=p.parse_args();src=args.source.resolve();out=args.output.resolve();assert not out.exists(),'Use a new output directory'
    assert args.base_pdf.read_bytes()==(src/'overview.pdf').read_bytes(),'PDF must match source overview'
    saved=json.loads((src/'overview_figure_manifest.json').read_text());rows=json.loads((src/'interval_stats.json').read_text())
    spec=importlib.util.spec_from_file_location('integrator',args.integration_source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    unique={}
    for row in rows:
        key=(row['left'],row['right'])
        if key not in unique:unique[key]=segments_for_cell(row,module)
    out.mkdir(parents=True)
    active={r['metric']['condition'] for r in saved['panels']}
    all_pieces=[dict(condition=row['condition'],**piece) for row in rows if row['condition'] in active for piece in unique[(row['left'],row['right'])]['pieces']]
    runner.save(out/'signed_interval_stats.json',all_pieces)
    with (out/'signed_interval_stats.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(all_pieces[0]));w.writeheader();w.writerows(all_pieces)
    groups=saved['groups'];panels={r['metric']['condition']:r for r in saved['panels']}
    plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'svg.fonttype':'none','pdf.fonttype':42,'font.size':12})
    table_mode=all('comparison_rows' in r for r in saved['panels'])
    table_module=runner.load_module(src/'source/plot_grouped.py','comparison_style') if table_mode else None
    n=len(panels);height=(2.2+n*4.75+len(groups)*.75+.5) if table_mode else (2.6+n*4.25+len(groups)*1.05+.5)
    fig=plt.figure(figsize=(16,height))
    fig.text(.09,1-.35/height,'GELU 實驗分組總覽：正負 error 與變號位置',fontsize=23,va='top')
    if table_mode:
        fig.text(.09,1-.88/height,'藍底＝結果；紅字＝top-1 match 較高、PPL 相對變化絕對值較小；PPL 數值不標紅。',fontsize=12,va='top')
        fig.text(.09,1-1.28/height,f'error = erf GELU − 近似 GELU；柱高為每個同號小段的平均 error；菱形標示變號位置。\n所有模型指標皆比較 erf GELU baseline（PPL = {saved["baseline_ppl"]:.8f}）；模型與資料設定沿用原版。',fontsize=11,va='top',linespacing=1.5)
    else:
        fig.text(.09,1-.88/height,'error = erf GELU − 近似 GELU；每個同號小段各畫一根柱，柱高為該小段的平均 error。',fontsize=12,va='top')
        fig.text(.09,1-1.25/height,f'所有 PPL 相對變化與 top-1 match 都比較 erf GELU baseline（PPL = {saved["baseline_ppl"]:.8f}）。\n箭頭表示格子設定的起點；F 組各自從 B0 開始。模型、資料與原分組不變。',fontsize=11,va='top',linespacing=1.5)
        fig.text(.09,1-1.8/height,'菱形標示 error 變號的位置；原始 interval 標籤保留，正負小段在 interval 內連續排列。',fontsize=11,va='top')
    shared=[-2000,8000];cursor=height-(2.2 if table_mode else 2.6);records=[]
    for group in groups:
        fig.add_artist(Rectangle((.085,(cursor-.5)/height),.89,.46/height,transform=fig.transFigure,facecolor='#e8eef8',edgecolor='none'))
        fig.text(.095,(cursor-.12)/height,group['title'],fontsize=18,va='top',weight='bold',color='#234c82')
        if table_mode:cursor-=.75
        else:
            description=group['description']
            if group['title'].startswith('E 組'):description='從 B1 開始：完整 [-64,64] 表每格 × 2⁻¹；此組的正負 error 使用獨立放大縱軸。'
            fig.text(.095,(cursor-.63)/height,description,fontsize=12,va='top');cursor-=1.05
        for entry in group['panels']:
            original=panels[entry['condition']];metric=original['metric']
            selected=[x for x in all_pieces if x['condition']==entry['condition']]
            cells=[x for x in rows if x['condition']==entry['condition']]
            independent=original['independent_y_axis']
            positive=max([float(x['signed_mean_error'])*1e6 for x in selected if x['sign']>0]+[0])
            negative=max([-float(x['signed_mean_error'])*1e6 for x in selected if x['sign']<0]+[0])
            if independent and max(positive,negative)<25:
                limits=[-fine_axis_limit(negative),fine_axis_limit(positive)]
            else:
                limits=[-max(25,math.ceil(negative*1.2/25)*25),max(25,math.ceil(positive*1.2/25)*25)] if independent else shared
            assert limits[0]<-negative and limits[1]>positive
            ax=fig.add_axes([.09,(cursor-(1.45 if table_mode else .85)-2.55)/height,.88,2.55/height])
            ax.set_ylim(*limits)
            section_record=table_module.section_style(ax,cells,selected,adaptive_tick_labels=entry.get('adaptive_tick_labels',False),center_tick_labels=entry.get('center_tick_labels',False)) if table_mode else {}
            gaps={r['boundary']:r['half_gap'] for r in section_record.get('section_half_gaps',[])}
            drawn=[]
            for piece in selected:
                l,r=float(piece['left']),float(piece['right']);value=float(piece['signed_mean_error'])*1e6
                left=l;right=r
                l+=gaps.get(left,0) if left==piece['cell_left'] else 0
                r-=gaps.get(right,0) if right==piece['cell_right'] else 0
                assert r>l
                ax.bar((l+r)/2,value,width=r-l,color='#3564bb' if piece['sign']>0 else '#e37c34',zorder=3,linewidth=0)
                drawn.append(dict(original_left=left,original_right=right,drawn_left=l,drawn_right=r,height=value))
            ax.axhline(0,color='#626a75',lw=.85,zorder=4)
            ax.yaxis.set_major_locator(MaxNLocator(6))
            if not table_mode:
                ax.set_xlim(-8.1,8.1);ax.grid(axis='y',alpha=.2,zorder=0)
                ax.set_xticks([(x['left']+x['right'])/2 for x in cells],original['labels'],rotation=45,ha='right',fontsize=11)
            ax.set_ylabel('每個同號小段的平均 error（×10⁻⁶）',fontsize=12)
            if table_mode:
                fig.text(.09,(cursor-.05)/height,entry['title'],fontsize=17,va='top')
                comparison_rows,highlighted=table_module.comparison_table(ax,original['comparison_parent_metric'],metric,original['comparison_parent_id'],entry['id'])
                assert comparison_rows==original['comparison_rows'] and highlighted==original['highlighted_cells']
            else:
                ax.set_title(entry['title'],loc='left',pad=51,fontsize=17)
                text=f'Last-token top-1 match: {metric["last_token_top1_match_pct"]:.4f}% ({metric["matching_paragraphs"]:,} / {metric["paragraphs"]:,})\nPPL: {metric["ppl"]:.8f} | PPL 相對變化: {metric["delta_ppl_pct"]:+.6f}%'
                ax.text(1,1.045,text,transform=ax.transAxes,ha='right',va='bottom',fontsize=11,linespacing=1.4)
            ax.legend(handles=[Patch(color='#3564bb',label='正 error'),Patch(color='#e37c34',label='負 error')],loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2,frameon=False,fontsize=11)
            changes=[]
            for left,right in zip(selected,selected[1:]):
                if left['sign']!=right['sign']:
                    x=float(left['right']);changes.append(x)
            span=limits[1]-limits[0]
            for i,x in enumerate(changes):
                ax.plot(x,0,marker='D',ms=5,color='#99711e',markeredgecolor='white',markeredgewidth=.5,zorder=5)
                label=f'x ≈ {x:+.5f}' if abs(x-round(x))>1e-8 else f'x = {x:+g}'
                # Keep two annotation rows inside the axes when zero is near its bottom.
                lower_space_points=(-limits[0]/span)*ax.get_position().height*fig.get_figheight()*72
                above=entry.get('adaptive_root_labels',False) and lower_space_points<42
                offset=(16 if i%2==0 else 30)*(1 if above else -1)
                ax.annotate(label,xy=(x,0),xytext=(-9 if x<0 else 9,offset),textcoords='offset points',fontsize=8.5,color='#99711e',ha='right' if x<0 else 'left',va='bottom' if above else 'top',arrowprops=dict(arrowstyle='-',color='#99711e',lw=.7),zorder=6,bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1))
            records.append(dict(id=entry['id'],parent=entry['parent'],group=group['title'],title=entry['title'],metric=metric,bars=len(selected),original_cells=len(cells),labels=original['labels'],ylim=limits,independent_y_axis=independent,sign_changes=changes))
            records[-1].update(section_record)
            records[-1]['drawn_bars']=drawn
            if table_mode:
                for key in ['comparison_parent_id','comparison_parent_metric','comparison_rows','highlighted_cells']:records[-1][key]=original[key]
            cursor-=4.75 if table_mode else 4.25
    if not table_mode:fig.text(.09,.22/height,'藍色向上：正 error；橘色向下：負 error。E 組獨立放大，其餘共用尺度。圖示 [-8,8]；模型近似表 [-64,64]。',fontsize=11)
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    assert all(fig.bbox.contains(b.x0,b.y0) and fig.bbox.contains(b.x1,b.y1) for b in [t.get_window_extent(renderer) for t in fig.texts])
    for ext in ['png','svg','pdf']:fig.savefig(out/f'overview.{ext}',dpi=150)
    plt.close(fig)
    runner.save(out/'overview_figure_manifest.json',dict(panels=records,groups=groups,aliases=saved.get('aliases',[]),comparison_tables_preserved=table_mode,shared_ylim=shared,plot_domain=[-8,8],baseline_ppl=saved['baseline_ppl'],source_directory=str(src),error_definition='erf_GELU(x) - endpoint_Hermite(x)',bar_definition='signed integral over sign-constant subinterval divided by that subinterval width',source_pdf_sha256=runner.sha(args.base_pdf)))
    runner.save(out/'signed_numeric_validation.json',dict(passed=True,unique_cells=len(unique),independent_direct_quadrature=True,all_subinterval_sign_samples_passed=True,all_original_mae_reconstructed=True,maximum_relative_difference=max(v['maximum_independent_relative_difference'] for v in unique.values()),cells=[dict(left=k[0],right=k[1],**v) for k,v in unique.items()]))
    for name in ['results.json','results.csv','baseline_erf.json','interval_stats.json','grouped_layout.json']:shutil.copy2(src/name,out/name)
    (out/'source').mkdir();shutil.copy2(Path(__file__),out/'source/plot_signed_grouped.py');shutil.copy2(args.integration_source,out/'source/run_intervals.py');shutil.copy2(Path(__file__).with_name('run.py'),out/'source/run.py')
    if table_mode:shutil.copy2(src/'source/plot_grouped.py',out/'source/plot_grouped.py');shutil.copy2(src/'source/plot_sequence.py',out/'source/plot_sequence.py')
    print(f'Signed plot complete: {len(records)} panels, {len(all_pieces)} signed bars, {len(unique)} independently checked cells',flush=True)
if __name__=='__main__':main()
