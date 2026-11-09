"""Compare original Hermite with a chosen frozen Remez degree, in one image."""
import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import mpmath as mp
import numpy as np

import degree_error_table as study
from plot_uncompensated_error import BLUE, ORANGE, GOLD, style, curve


def main(source, original, out, degree):
    out.mkdir(parents=True,exist_ok=False)
    frozen=json.loads((source/'coefficient_freeze.json').read_text())
    assert study.sha(source/'coefficients.json')==frozen['coefficients.json']
    assert json.loads((source/'validation.json').read_text())['all_passed']
    original_hashes=json.loads((original/'artifact_hashes.json').read_text())
    assert study.sha(original/'curve_data.json')==original_hashes['curve_data.json']
    before=json.loads((original/'curve_data.json').read_text())['cells']
    rows=[r for r in json.loads((source/'coefficients.json').read_text()) if r['degree']==degree]
    assert len(rows)==6
    after=[]
    with mp.workdps(140):
        for row in rows:
            a,b=mp.mpf(row['left']),mp.mpf(row['right'])
            p=list(map(mp.mpf,row['merged']))
            check=json.loads((source/'checks'/f'cell{row["left"]+2}_degree{degree:02}.json').read_text())
            mean=json.loads((source/'mean_checks'/f'cell{row["left"]+2}_degree{degree:02}.json').read_text())
            maximum,extrema,values,_=study.independent_maximum(a,p)
            assert abs(maximum/mp.mpf(check['maximum_absolute_error'])-1)<mp.mpf('1e-65')
            roots=list(map(mp.mpf,mean['zero_locations']))
            points=sorted(set([a+(b-a)*k/1200 for k in range(1201)]+extrema+roots))
            error=lambda x: study.gelu(x)-mp.polyval(list(reversed(p)),x-a)
            errors=[mp.mpf(0) if x in roots else error(x) for x in points]
            assert max(map(abs,errors))<=maximum*(1+mp.mpf('1e-65'))
            # Endpoints are NOT forced to zero; adjacent cells are plotted separately.
            after.append(dict(left=int(a),right=int(b),degree=degree,
                              x=[float(x) for x in points],error=[float(x) for x in errors],
                              roots=[float(x) for x in roots],
                              extrema=[dict(x=mp.nstr(x,85),error=mp.nstr(y,85)) for x,y in zip(extrema,values)],
                              maximum_absolute_error=mp.nstr(maximum,80)))
    plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,
                         'font.size':11,'svg.fonttype':'none','figure.facecolor':'white'})
    fig=plt.figure(figsize=(16,12),facecolor='white')
    outer=fig.add_gridspec(3,1,left=.065,right=.97,top=.84,bottom=.07,hspace=.68)
    top=outer[0].subgridspec(1,2,wspace=.23)
    fig.text(.065,.965,f'Hermite ＋ {degree} 次 Remez：補償前後的誤差曲線',
             fontsize=24,weight='bold',color='#172b46')
    fig.text(.065,.925,'固定 [-2,4] 六格｜誤差 = 精確 GELU − 近似值｜下方為補償後各格細節',
             fontsize=13,color='#475466')
    before_max=max(float(r['maximum_absolute_error']) for r in before)
    after_max=max(float(r['maximum_absolute_error']) for r in after)
    def power_text(value):
        mantissa,exponent=f'{value:.3e}'.split('e')
        return '$'+mantissa+r'\times10^{'+str(int(exponent))+'}$'
    fig.text(.065,.887,'六格最大絕對誤差：'+power_text(before_max)+' → '+power_text(after_max),fontsize=13,color='#172b46')
    legend=[Line2D([0],[0],color=BLUE,lw=2,label='正誤差：近似值偏低'),
            Line2D([0],[0],color=ORANGE,lw=2,label='負誤差：近似值偏高'),
            Line2D([0],[0],color=GOLD,marker='D',linestyle='none',markersize=4,label='格內變號')]
    fig.legend(handles=legend,loc='upper right',bbox_to_anchor=(.975,.913),ncol=3,frameon=False,fontsize=10)
    for j,(dataset,title) in enumerate([(before,'補償前｜原三次 Hermite'),(after,f'補償後｜合併為 {degree} 次多項式')]):
        ax=fig.add_subplot(top[0,j]);style(ax)
        largest=max(float(r['maximum_absolute_error']) for r in dataset)
        exponent=int(np.floor(np.log10(largest)))
        scale=10.**exponent
        for r in dataset:
            curve(ax,np.array(r['x']),np.array(r['error']),scale,linewidth=1.7)
        ax.set(xlim=(-2,4),ylim=(-largest/scale*1.2,largest/scale*1.2),
               xticks=np.arange(-2,5),xlabel='x',ylabel=r'誤差（$\times10^{'+str(exponent)+r'}$）')
        ax.set_title(title,loc='left',fontsize=14,pad=12)
    for row_index in range(2):
        small=outer[row_index+1].subgridspec(1,3,wspace=.29)
        for col in range(3):
            r=after[row_index*3+col]
            ax=fig.add_subplot(small[0,col]);style(ax)
            largest=float(r['maximum_absolute_error'])
            exponent=int(np.floor(np.log10(largest)))
            scale=10.**exponent
            curve(ax,np.array(r['x']),np.array(r['error']),scale,linewidth=1.7)
            ax.plot(r['roots'],[0]*len(r['roots']),'D',color=GOLD,markersize=3,zorder=5)
            ax.set(xlim=(r['left'],r['right']),ylim=(-largest/scale*1.22,largest/scale*1.22),
                   xticks=np.linspace(r['left'],r['right'],5),xlabel='x',
                   ylabel=r'誤差（$\times10^{'+str(exponent)+r'}$）')
            ax.set_title(f'補償後 [{r["left"]},{r["right"]}]',loc='left',fontsize=14,pad=12)
    fig.savefig(out/'hermite_remez_error_curves.png',dpi=180,facecolor='white')
    fig.savefig(out/'hermite_remez_error_curves.svg',facecolor='white')
    plt.close(fig)
    study.save(out/'curve_data.json',dict(degree=degree,degree_is_display_choice_not_final_selection=True,
                                        coefficient_sha256=study.sha(source/'coefficients.json'),
                                        original_curve_sha256=study.sha(original/'curve_data.json'),
                                        error_definition='exact erf GELU minus approximation',before=before,after=after))
    study.save(out/'validation.json',dict(all_passed=True,source_hashes_checked=True,
                                        all_six_continuous_maxima_rechecked=True,all_extrema_and_zeros_included=True,
                                        endpoints_preserved_as_fitted=True,adjacent_cells_not_connected=True,
                                        coefficient_refit=False,model_inference=False))
    shutil.copy2(Path(__file__),out/Path(__file__).name)
    study.save(out/'artifact_hashes.json',{p.name:study.sha(p) for p in out.iterdir() if p.is_file()})
    print(out/'hermite_remez_error_curves.png')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('original',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--degree',type=int,choices=range(3,11),default=8)
    args=p.parse_args()
    main(args.source.resolve(),args.original.resolve(),args.output.resolve(),args.degree)
