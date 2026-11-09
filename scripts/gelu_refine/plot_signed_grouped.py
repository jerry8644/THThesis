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

def cell_key(row):
    if row.get('approximation_kind')=='fixed_output_error':
        return (row['left'],row['right'],row['approximation_kind'],(row['delta'],))
    if row.get('approximation_kind')=='uniform_random_output_error':
        return (row['left'],row['right'],row['approximation_kind'],(row['epsilon'],))
    return (row['left'],row['right'],row.get('approximation_kind','endpoint_hermite'),
            tuple(row.get('positive_residual_coefficients',[])) if row.get('approximation_kind') in ['remez_cubic','shared_degree8','remez_degree8'] else ())

def compensated_segments(row):
    import remez_cubic as rc
    with mp.workdps(100):
        a,b=mp.mpf(row['left']),mp.mpf(row['right'])
        origin=mp.mpf(row['coefficient_origin']);coeff=list(map(mp.mpf,row['positive_residual_coefficients']))
        if row.get('approximation_kind') in ['shared_degree8','remez_degree8']:
            import polynomial_gelu as pg
            result=pg.analyze(origin,coeff,endpoint_hermite=row.get('endpoint_hermite',False),quadrature=True)
        else:result=rc.analyze_cell(origin,coeff,quadrature=True)
        pieces=[]
        for p in (result['pieces'] if a>=0 else reversed(result['pieces'])):
            item=dict(p)
            if a<0:item.update(left=mp.nstr(-mp.mpf(p['right']),80),right=mp.nstr(-mp.mpf(p['left']),80))
            item.update(cell_left=float(a),cell_right=float(b));pieces.append(item)
        rebuilt=mp.fsum(abs(mp.mpf(p['signed_area'])) for p in pieces)/(b-a)
        assert abs(rebuilt/mp.mpf(row['uniform_interval_mae'])-1)<mp.mpf('1e-35')
        assert len(pieces)==len(row['signed_pieces'])
        for computed,saved in zip(pieces,row['signed_pieces']):
            for k in ['left','right','signed_mean_error']:
                assert abs(mp.mpf(computed[k])-mp.mpf(saved[k]))<mp.mpf('1e-55')
        return dict(pieces=pieces,interior_roots=[p['right'] for p in pieces[:-1]],
                    maximum_independent_relative_difference=float(result['quadrature_relative_difference']),
                    old_mae_reconstruction_passed=True,approximation_kind=row['approximation_kind'])

def fine_axis_limit(value):
    """Readable independent limits even when error is much smaller than 25."""
    target=value*1.2
    if target<=0:return 1
    unit=10**math.floor(math.log10(target))
    return next(m*unit for m in [1,2,2.5,5,10] if m*unit>=target)

def segments_for_cell(row,module):
    if row.get('approximation_kind')=='fixed_output_error':
        with mp.workdps(90):
            delta=mp.mpf(row['delta']);mean=-delta
            a,b=mp.mpf(row['left']),mp.mpf(row['right'])
            assert mp.mpf(row['uniform_interval_mae'])==abs(delta)
            area=mp.quad(lambda x:-delta,[a,b])
            assert abs(area/(b-a)-mean)<mp.mpf('1e-80')
            return dict(pieces=[dict(cell_left=float(a),cell_right=float(b),left=str(a),right=str(b),
                        signed_mean_error=str(mean),signed_area=str(area),sign=int(mp.sign(mean)))],
                        interior_roots=[],maximum_independent_relative_difference=0.,
                        old_mae_reconstruction_passed=True,approximation_kind=row['approximation_kind'],
                        note='Ideal added offset before final float32 rounding; error = exact - perturbed = -delta')
    if row.get('approximation_kind')=='uniform_random_output_error':
        # Random noise has no fixed x-dependent sign or zero crossing.
        # This panel explicitly shows expectation, never a sampled error curve.
        with mp.workdps(90):
            epsilon=mp.mpf(row['epsilon'])
            assert mp.mpf(row['uniform_interval_mae'])==epsilon/2
            a,b=row['left'],row['right']
            return dict(pieces=[dict(cell_left=a,cell_right=b,left=str(a),right=str(b),
                        signed_mean_error='0',signed_area='0',sign=0)],interior_roots=[],
                        maximum_independent_relative_difference=0.,old_mae_reconstruction_passed=False,
                        approximation_kind=row['approximation_kind'],
                        expected_absolute_error=str(epsilon/2),expected_signed_error='0',
                        note='Distribution expectations; absolute expectation is not absolute of signed expectation')
    if row.get('approximation_kind') in ['remez_cubic','shared_degree8','remez_degree8']:return compensated_segments(row)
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
    p.add_argument('--validated-cache',type=Path,help='Reuse hash-verified, unchanged signed integration records')
    args=p.parse_args();src=args.source.resolve();out=args.output.resolve();assert not out.exists(),'Use a new output directory'
    assert args.base_pdf.read_bytes()==(src/'overview.pdf').read_bytes(),'PDF must match source overview'
    saved=json.loads((src/'overview_figure_manifest.json').read_text());rows=json.loads((src/'interval_stats.json').read_text())
    spec=importlib.util.spec_from_file_location('integrator',args.integration_source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    unique={};cached={};cache_rows={};compensated_cache={};cache_provenance=None;reused=0
    if args.validated_cache:
        cache=args.validated_cache.resolve();hashes=json.loads((cache/'artifact_hashes.json').read_text())
        for name in ['signed_numeric_validation.json','interval_stats.json']:
            assert runner.sha(cache/name)==hashes[name],f'Changed numeric cache: {name}'
        numeric=json.loads((cache/'signed_numeric_validation.json').read_text());assert numeric['passed']
        cached={(v['left'],v['right']):v for v in numeric['cells'] if v.get('approximation_kind','endpoint_hermite')=='endpoint_hermite'}
        for r in json.loads((cache/'interval_stats.json').read_text()):
            if r.get('approximation_kind','endpoint_hermite')=='endpoint_hermite':cache_rows.setdefault((r['left'],r['right']),[]).append(r)
            elif r.get('approximation_kind') in ['remez_cubic','shared_degree8','remez_degree8']:
                matches=[v for v in numeric['cells'] if v.get('approximation_kind')==r['approximation_kind']
                         and v['left']==r['left'] and v['right']==r['right'] and v['pieces']==r['signed_pieces']]
                if matches:
                    compensated_cache[cell_key(r)]=(r,matches[0])
        cache_provenance=dict(directory=str(cache),files={n:hashes[n] for n in ['signed_numeric_validation.json','interval_stats.json']})
    for row in rows:
        key=cell_key(row)
        if key not in unique:
            oldkey=key[:2]
            eligible=key[2]=='endpoint_hermite' and oldkey in cached and any(row['uniform_interval_mae']==r['uniform_interval_mae'] and row['checks']==r['checks'] for r in cache_rows.get(oldkey,[]))
            if eligible:
                unique[key]={k:v for k,v in cached[oldkey].items() if k not in ['left','right']};reused+=1
            elif key in compensated_cache and all(row.get(k)==v for k,v in compensated_cache[key][0].items() if k!='condition'):
                unique[key]={k:v for k,v in compensated_cache[key][1].items() if k not in ['left','right']};reused+=1
            else:unique[key]=segments_for_cell(row,module)
    out.mkdir(parents=True)
    active={r['metric']['condition'] for r in saved['panels']}
    all_pieces=[dict(condition=row['condition'],**piece) for row in rows if row['condition'] in active for piece in unique[cell_key(row)]['pieces']]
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
            if cells[0].get('approximation_kind')=='uniform_random_output_error':
                ax.set_ylabel('隨機誤差的期望值（×10⁻⁶）',fontsize=12)
                ax.text(.5,.7,'期望 error = 0；每次仍有正負誤差，沒有固定變號位置',
                        transform=ax.transAxes,ha='center',va='center',fontsize=12)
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
                if entry.get('vertical_root_labels',False):
                    above=i%2==0
                    ax.annotate(label,xy=(x,0),xytext=(0,10 if above else -10),textcoords='offset points',fontsize=7,rotation=90,color='#99711e',ha='center',va='bottom' if above else 'top',arrowprops=dict(arrowstyle='-',color='#99711e',lw=.5),zorder=6,bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=.5))
                else:
                    ax.annotate(label,xy=(x,0),xytext=(-9 if x<0 else 9,offset),textcoords='offset points',fontsize=8.5,color='#99711e',ha='right' if x<0 else 'left',va='bottom' if above else 'top',arrowprops=dict(arrowstyle='-',color='#99711e',lw=.7),zorder=6,bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1))
            records.append(dict(id=entry['id'],parent=entry['parent'],group=group['title'],title=entry['title'],metric=metric,bars=len(selected),original_cells=len(cells),labels=original['labels'],ylim=limits,independent_y_axis=independent,sign_changes=changes))
            records[-1].update(section_record)
            if 'plot_domain' in original:records[-1]['plot_domain']=original['plot_domain']
            records[-1]['drawn_bars']=drawn
            if table_mode:
                for key in ['comparison_parent_id','comparison_parent_metric','comparison_rows','highlighted_cells']:records[-1][key]=original[key]
            cursor-=4.75 if table_mode else 4.25
    if not table_mode:fig.text(.09,.22/height,'藍色向上：正 error；橘色向下：負 error。E 組獨立放大，其餘共用尺度。圖示 [-8,8]；模型近似表 [-64,64]。',fontsize=11)
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    assert all(fig.bbox.contains(b.x0,b.y0) and fig.bbox.contains(b.x1,b.y1) for b in [t.get_window_extent(renderer) for t in fig.texts])
    for ext in ['png','svg','pdf']:fig.savefig(out/f'overview.{ext}',dpi=150)
    plt.close(fig)
    runner.save(out/'overview_figure_manifest.json',dict(panels=records,groups=groups,aliases=saved.get('aliases',[]),comparison_tables_preserved=table_mode,shared_ylim=shared,plot_domain=[-8,8],baseline_ppl=saved['baseline_ppl'],source_directory=str(src),error_definition='erf_GELU(x) - cell approximation(x)',bar_definition='signed integral over sign-constant subinterval divided by that subinterval width',source_pdf_sha256=runner.sha(args.base_pdf)))
    runner.save(out/'signed_numeric_validation.json',dict(passed=True,unique_cells=len(unique),independent_direct_quadrature=True,all_subinterval_sign_samples_passed=True,all_original_mae_reconstructed=all(v['old_mae_reconstruction_passed'] for v in unique.values()),deterministic_cell_mae_reconstructed=True,random_distribution_expectations_checked=True,maximum_relative_difference=max(v['maximum_independent_relative_difference'] for v in unique.values()),reused_validated_cells=reused,freshly_validated_cells=len(unique)-reused,cache_provenance=cache_provenance,cells=[dict(left=k[0],right=k[1],**v) for k,v in unique.items()]))
    for name in ['results.json','results.csv','baseline_erf.json','interval_stats.json','grouped_layout.json']:shutil.copy2(src/name,out/name)
    (out/'source').mkdir();shutil.copy2(Path(__file__),out/'source/plot_signed_grouped.py');shutil.copy2(args.integration_source,out/'source/run_intervals.py');shutil.copy2(Path(__file__).with_name('run.py'),out/'source/run.py')
    if any(r.get('approximation_kind')=='remez_cubic' for r in rows):shutil.copy2(Path(__file__).with_name('remez_cubic.py'),out/'source/remez_cubic.py')
    if any(r.get('approximation_kind') in ['shared_degree8','remez_degree8'] for r in rows):
        for name in ['polynomial_gelu.py','remez_cubic.py']:shutil.copy2(Path(__file__).with_name(name),out/'source'/name)
    if table_mode:shutil.copy2(src/'source/plot_grouped.py',out/'source/plot_grouped.py');shutil.copy2(src/'source/plot_sequence.py',out/'source/plot_sequence.py')
    print(f'Signed plot complete: {len(records)} panels, {len(all_pieces)} signed bars, {len(unique)} independently checked cells',flush=True)
if __name__=='__main__':main()
