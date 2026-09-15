"""Reproduce the two supplied figure styles and independently audit integrals."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import mpmath as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, MaxNLocator


def main():
    parser=argparse.ArgumentParser();parser.add_argument('out',type=Path)
    args=parser.parse_args();out=args.out.resolve()
    sys.path.insert(0,str(out/'source'))
    from uniform_stage import configure_width, cell, relative, save, sha
    manifest=json.loads((out/'manifest.json').read_text());h=manifest['settings']['h']
    mp.mp.dps=170;configure_width(h);width=mp.mpf(h)
    with (out/'uniform_interval_stats.csv').open() as stream:rows=list(csv.DictReader(stream))
    checks=json.loads((out/'precision_checks.json').read_text())['stage1']
    assert len(rows)==int(128/width) and checks['all_passed']
    def primitive_negative(x):
        phi=mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
        return ((x*x-1)*mp.erfc(-x/mp.sqrt(2))/2+x*phi)/2
    errors=[];crossings=[]
    for j,row in enumerate(rows):
        a,b,g,gp,*_=cell(j)
        primitive=primitive_negative if b<=0 else lambda x:-primitive_negative(-x)
        ya,yb,ma,mb=g(a),g(b),gp(a),gp(b)
        def integrated_residual(t):
            hermite=(t**4/2-t**3+t)*ya+(t**4/4-2*t**3/3+t*t/2)*width*ma
            hermite+=(-t**4/2+t**3)*yb+(t**4/4-t**3/3)*width*mb
            return primitive(a+width*t)/width-hermite
        proof=checks['intervals'][j]['evaluations'][1]
        cuts=[mp.mpf(v) for v in proof['residual_cuts_t']]
        independent=mp.fsum(abs(integrated_residual(r)-integrated_residual(l)) for l,r in zip(cuts,cuts[1:]))
        delta=relative(independent,mp.mpf(row['uniform_interval_mae']))
        assert delta<mp.mpf('1e-90'),(j,delta)
        errors.append(delta)
        if len(cuts)>2:crossings.append(j)
        assert row['uniform_interval_mae']==rows[-1-j]['uniform_interval_mae']
        assert mp.mpf(row['right'])-mp.mpf(row['left'])==width
    figures=out/'figures';figures.mkdir(exist_ok=True)
    selected=[r for r in rows if mp.mpf(r['left'])>=-5 and mp.mpf(r['right'])<=5]
    left=[float(r['left']) for r in selected];right=[float(r['right']) for r in selected]
    mid=[(a+b)/2 for a,b in zip(left,right)];values=[float(r['uniform_interval_mae']) for r in selected]
    assert len(selected)==int(10/width) and left[0]==-5 and right[-1]==5
    assert all(b==a for b,a in zip(right,left[1:]))
    plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,
                         'font.size':12,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(20 if len(selected)>40 else 16,7.5))
    fig.subplots_adjust(left=.07,right=.985,bottom=.25,top=.90)
    ax.bar(mid,[v*1e6 for v in values],width=float(width)*.86,color='#3564bb',zorder=3)
    ax.set_xlim(-5.04,5.04);ax.set_ylim(0,max(values)*1e6*1.08)
    digits=3 if h=='0.125' else 2
    ax.set_xticks(mid,[f'[{a:.{digits}f}, {b:.{digits}f})' for a,b in zip(left,right)],rotation=90,fontsize=8 if len(selected)>40 else 10)
    ax.tick_params(axis='x',length=0,pad=9);ax.yaxis.set_major_locator(MaxNLocator(9))
    ax.set_ylabel('格內平均絕對誤差 U（×10⁻⁶）',labelpad=12,fontsize=14)
    ax.set_xlabel(f'區間（格寬 {h}）',fontsize=12,labelpad=12)
    ax.grid(axis='y',color='#e7e9ed',linewidth=.7,zorder=0)
    ax.set_title(f'GELU 各區間平均近似誤差（h = {h}）',loc='left',fontsize=21,pad=20)
    for suffix in ['png','svg']:fig.savefig(figures/f'uniform_interval_mae_h{h}.{suffix}',dpi=200)
    plt.close(fig)
    x=[i/100 for i in range(-500,501)]
    y=[abs(-v**4+7*v**2-4)*math.exp(-v*v/2)/math.sqrt(2*math.pi) for v in x]
    fig,ax=plt.subplots(figsize=(12,6.5),layout='constrained')
    ax.plot(x,y,color='#2457b7',linewidth=1,marker='o',markersize=2,markerfacecolor='#2457b7',markeredgewidth=0)
    ax.set_title(f'GELU 四階導數絕對值（h = {h} 對照）',loc='left',fontsize=21,pad=20)
    ax.set_xlabel('輸入位置 x（取樣間隔 0.01）',labelpad=10);ax.set_ylabel('四階導數絕對值',labelpad=10)
    ax.set_xlim(-5.08,5.08);ax.set_ylim(0,1.7)
    ax.xaxis.set_major_locator(MultipleLocator(.5));ax.yaxis.set_major_locator(MultipleLocator(.2))
    ax.grid(axis='y',color='#e7e9ed',linewidth=.7);ax.set_axisbelow(True)
    for suffix in ['png','svg']:fig.savefig(figures/f'gelu_abs_fourth_derivative_h{h}.{suffix}',dpi=200)
    plt.close(fig)
    with (figures/'fourth_derivative_samples.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['x','abs_fourth_derivative']);writer.writerows(zip(x,y))
    audit={'h':h,'all_passed':True,'intervals':len(rows),'figure_intervals':len(selected),
           'independent_validation':'closed-form antiderivative of f-H, split at all certified residual crossings before summing absolute integrals',
           'max_relative_difference':mp.nstr(max(errors),40),'required_relative_difference':'1e-90',
           'crossing_intervals':crossings,'fourth_derivative_h_independent':True,'fourth_derivative_sampling_step':'0.01',
           'all_figures_y_units':'uniform MAE in 1e-6; derivative in original units',
           'plot_program_sha256':sha(Path(__file__))}
    save(out/'independent_integral_checks.json',audit)
    print(json.dumps(audit,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
