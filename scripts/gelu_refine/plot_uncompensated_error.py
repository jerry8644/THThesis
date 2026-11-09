"""Plot the signed error inside the six uncompensated Hermite cells."""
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

BLUE = '#2365ad'
ORANGE = '#d07025'
GOLD = '#bd8c17'


def style(ax):
    ax.set_facecolor('white')
    for name in ['top', 'right']:
        ax.spines[name].set_visible(False)
    for name in ['left', 'bottom']:
        ax.spines[name].set_color('#bdc4ce')
    ax.tick_params(colors='#424a56', length=3, labelsize=10)
    ax.axhline(0, color='#9aa3ad', linewidth=.7, zorder=0)


def curve(ax, x, y, scale, linewidth=2):
    ax.plot(x, np.where(y>=0, y/scale, np.nan), color=BLUE, linewidth=linewidth)
    ax.plot(x, np.where(y<=0, y/scale, np.nan), color=ORANGE, linewidth=linewidth)


def main(input_dir, out):
    out.mkdir(parents=True, exist_ok=False)
    saved = json.loads((input_dir/'results.json').read_text())
    validation = json.loads((input_dir/'validation.json').read_text())
    assert validation['all_passed'] and not validation['compensation']
    source_hashes = json.loads((input_dir/'artifact_hashes.json').read_text())
    assert study.sha(input_dir/'results.json') == source_hashes['results.json']
    curves = []
    with mp.workdps(140):
        for row in saved['cells']:
            a, b = mp.mpf(row['left']), mp.mpf(row['right'])
            # Reconstruct exact endpoint Hermite, avoiding rounded plot coefficients.
            v0, v1 = study.gelu(a), study.gelu(b)
            m0, m1 = study.f_derivative(a,1), study.f_derivative(b,1)
            coeff = [v0,m0,-3*v0+3*v1-2*m0-m1,2*v0-2*v1+m0+m1]
            maximum, extrema, errors, _ = study.independent_maximum(a,coeff)
            assert abs(maximum/mp.mpf(row['maximum_absolute_error'])-1) < mp.mpf('1e-65')
            roots = list(map(mp.mpf,row['zero_locations']))
            points = sorted(set([a+(b-a)*k/800 for k in range(801)]+extrema+roots))
            values = [study.gelu(x)-mp.polyval(list(reversed(coeff)),x-a) for x in points]
            values = [mp.mpf(0) if x in [a,b]+roots else y for x,y in zip(points,values)]
            assert max(map(abs,values)) <= maximum*(1+mp.mpf('1e-65'))
            curves.append(dict(left=int(a),right=int(b),x=[float(x) for x in points],
                               error=[float(y) for y in values], roots=[float(x) for x in roots],
                               extrema=[dict(x=mp.nstr(x,80),error=mp.nstr(y,80)) for x,y in zip(extrema,errors)],
                               maximum_absolute_error=row['maximum_absolute_error']))
    plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,
                         'font.size':11,'svg.fonttype':'none','figure.facecolor':'white'})
    fig = plt.figure(figsize=(16,12),facecolor='white')
    grid = fig.add_gridspec(3,3,left=.065,right=.97,bottom=.065,top=.865,
                           hspace=.65,wspace=.28,height_ratios=[1.1,1,1])
    fig.text(.065,.963,'原 Hermite 的區間內誤差曲線',fontsize=25,weight='bold',color='#172b46')
    fig.text(.065,.925,'未加入 Remez 補償｜每格寬度 1｜誤差 = 精確 GELU − Hermite',fontsize=14,color='#475466')
    overview = fig.add_subplot(grid[0,:]);style(overview)
    for c in curves:
        curve(overview,np.array(c['x']),np.array(c['error']),1e-3)
    overview.set(xlim=(-2,4),ylim=(-2.5,2.5),xticks=np.arange(-2,5),yticks=[-2,-1,0,1,2],
                 xlabel='x',ylabel=r'誤差（$\times10^{-3}$）')
    overview.set_title('整體 [-2,4]',loc='left',fontsize=14,pad=12)
    overview.plot(np.arange(-2,5),np.zeros(7),'o',color='#66717e',markersize=4)
    handles=[Line2D([0],[0],color=BLUE,lw=2,label='正誤差：Hermite 偏低'),
             Line2D([0],[0],color=ORANGE,lw=2,label='負誤差：Hermite 偏高'),
             Line2D([0],[0],color=GOLD,marker='D',linestyle='none',markersize=5,label='格內變號位置')]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.97,.91),frameon=False,ncol=3,fontsize=11)
    for i,c in enumerate(curves):
        ax=fig.add_subplot(grid[1+i//3,i%3]);style(ax)
        x,y=np.array(c['x']),np.array(c['error'])
        exponent = -3 if c['left']<2 else -4
        scale=10.**exponent
        curve(ax,x,y,scale)
        ax.set_xlim(c['left'],c['right'])
        ax.set_xticks(np.linspace(c['left'],c['right'],5))
        ymax=max(float(y.max()/scale),0);ymin=min(float(y.min()/scale),0)
        span=ymax-ymin
        ax.set_ylim(ymin-.13*span,ymax+.24*span)
        ax.set_xlabel('x')
        ax.set_ylabel(r'誤差（$\times10^{'+str(exponent)+r'}$）')
        ax.set_title(f'[{c["left"]},{c["right"]}]',loc='left',fontsize=15,pad=13)
        ax.plot([c['left'],c['right']],[0,0],'o',color='#66717e',markersize=4)
        if c['roots']:
            ax.plot(c['roots'],[0]*len(c['roots']),'D',color=GOLD,markersize=5,zorder=5)
            # The small negative lobe is real but tiny beside the positive peak.
            inset=ax.inset_axes([.62,.58,.36,.30]);style(inset)
            mask=x>=2.87
            curve(inset,x[mask],y[mask],1e-7,linewidth=1.6)
            inset.set(xlim=(2.87,3),ylim=(-4.5,4.5),xticks=[2.9,3],yticks=[-4,0,4])
            inset.tick_params(labelsize=8)
            inset.set_title(r'變號附近（$\times10^{-7}$）',fontsize=9,pad=5)
            inset.plot(c['roots'],[0],'D',color=GOLD,markersize=4)
            ax.set_title('[2,3]｜變號 x ≈ 2.898433',loc='left',fontsize=12,pad=13)
    fig.savefig(out/'hermite_error_curves.png',dpi=180,facecolor='white')
    fig.savefig(out/'hermite_error_curves.svg',facecolor='white')
    plt.close(fig)
    study.save(out/'curve_data.json',dict(error_definition='exact erf GELU minus uncompensated cubic Hermite',
                                        source_results_sha256=study.sha(input_dir/'results.json'),cells=curves))
    study.save(out/'validation.json',dict(all_passed=True,continuous_maxima_match=True,
                                        includes_all_extrema_and_internal_zeros=True,endpoint_error_zero=True,
                                        source_data_verified=True,model_inference=False))
    shutil.copy2(Path(__file__),out/Path(__file__).name)
    study.save(out/'artifact_hashes.json',{p.name:study.sha(p) for p in out.iterdir() if p.is_file()})
    print(out/'hermite_error_curves.png')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    main(args.input.resolve(),args.output.resolve())
