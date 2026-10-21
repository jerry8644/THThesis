"""Uniform continuous-input MAE of the actual quantized implementation.

Integrate |Q_h(x)-erf_GELU(x)| over each display interval. Q_h is constant
on each input-rounding bin. Split at GELU's stationary point and every
Q_h-f crossing, then use an analytic antiderivative, independently checked
by adaptive quadrature. Does not confuse uniform MAE with model-weighted MAE.
"""
import csv,json,math
from pathlib import Path
import argparse
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
from scipy.integrate import quad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
A=2048

def f(x):return x*ndtr(x)
def primitive(x):return ((x*x-1)*ndtr(x)+x*math.exp(-x*x/2)/math.sqrt(2*math.pi))/2
stationary=brentq(lambda x:ndtr(x)+x*math.exp(-x*x/2)/math.sqrt(2*math.pi),-1,0)

def piece(l,r,y):
    cuts=[l]+([stationary] if l<stationary<r else [])+[r]
    roots=[]
    for a,b in zip(cuts,cuts[1:]):
        if (f(a)-y)*(f(b)-y)<0:roots.append(brentq(lambda x:f(x)-y,a,b,xtol=5e-15))
    cuts=sorted(cuts+roots)
    # Constant offset is exact; the analytic f primitive is evaluated in float64.
    value=math.fsum(abs(primitive(b)-primitive(a)-y*(b-a)) for a,b in zip(cuts,cuts[1:]))
    return value,cuts

def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--h',type=float,nargs='+',default=[1,.5,.25]);p.add_argument('--range',type=float,nargs=2,default=[-5,5],dest='bounds');args=p.parse_args();out=args.out.resolve()
    lo,hi=args.bounds
    if not -64 < lo < hi < 64 or any(h<=0 or not math.isclose((hi-lo)/h,round((hi-lo)/h)) for h in args.h):
        p.error('Range must lie inside (-64,64) and contain an integer number of intervals for each h')
    # Function-error plots require validated integer tables, not a GPT-2 run.
    for h in args.h:
        validation=json.loads((out/f'h{h:g}'/'validation.json').read_text())
        assert validation['all_passed']
        assert validation['config']['scale_step']/A == h
    dest=out/('figures' if (lo,hi)==(-5,5) else f'figures_range_{lo:g}_{hi:g}');dest.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'font.size':12,'axes.spines.top':False,'axes.spines.right':False})
    audit=[];allrows=[]
    for h in args.h:
        ys=np.load(out/f'h{h:g}'/'integer_outputs.npy');rows=[];check_errors=[]
        for index in range(round((hi-lo)/h)):
            left=lo+index*h;right=left+h;terms=[]
            for q in range(round(left*A),round(right*A)+1):
                l=max(left,(q-.5)/A);r=min(right,(q+.5)/A)
                if r<=l:continue
                y=float(ys[q+64*A]);v,cuts=piece(l,r,y);terms.append(v)
                # Independent quadrature for every quantization bin, using the same
                # certified monotonic pieces and roots; retain aggregate discrepancy.
                numerical=sum((b-a)*quad(lambda t:abs(f(a+(b-a)*t)-y),0,1,epsabs=1e-12,epsrel=1e-10)[0] for a,b in zip(cuts,cuts[1:]) if b>a)
                check_errors.append(abs(v-numerical))
            u=math.fsum(terms)/h
            rows.append(dict(h=h,left=left,right=right,uniform_integer_mae=u))
        assert max(check_errors)<1e-13
        audit.append(dict(h=h,intervals=len(rows),quadrature_bins=len(check_errors),max_bin_integral_disagreement=max(check_errors),sum_absolute_integral_disagreement=math.fsum(check_errors),all_passed=True))
        allrows.extend(rows)
        fig,ax=plt.subplots(figsize=(18 if len(rows)>160 else max(16, len(rows)*.30),7.5));fig.subplots_adjust(left=.075,right=.985,bottom=.25,top=.87)
        mid=[(r['left']+r['right'])/2 for r in rows]
        ax.bar(mid,[r['uniform_integer_mae']*1e6 for r in rows],width=h*.86,color='#3564bb',zorder=3)
        digits=4 if h < .125 else (3 if h < .25 else 2)
        ax.set_xticks(mid,[f"[{r['left']:.{digits}f}, {r['right']:.{digits}f})" for r in rows],rotation=90,fontsize=8 if len(rows)>40 else 10)
        if len(rows)>160:
            ax.set_xticks(np.arange(math.ceil(lo),math.floor(hi)+1),[str(v) for v in range(math.ceil(lo),math.floor(hi)+1)],rotation=0,fontsize=11)
        ax.tick_params(axis='x',length=0,pad=9);ax.set_xlim(lo-.04,hi+.04);ax.set_ylim(bottom=0)
        ax.grid(axis='y',color='#e7e9ed',linewidth=.7,zorder=0)
        ax.set_title(f'GELU 各區間平均近似誤差（整數實作，h = {h:g}）',loc='left',fontsize=21,pad=25)
        ax.text(0,1.015,'包含輸入取整、表格量化與輸出向下取整；相對 erf GELU',transform=ax.transAxes,fontsize=11,color='#555555')
        ax.set_ylabel('格內平均絕對誤差 U（×10⁻⁶）',fontsize=14,labelpad=12)
        ax.set_xlabel(f'輸入位置 x（每根柱子代表格寬 {h:g} 的區間）' if len(rows)>160 else f'區間（格寬 {h:g}）',labelpad=12)
        for ext in ('png','svg'):fig.savefig(dest/f'integer_uniform_mae_h{h:g}.{ext}',dpi=200)
        plt.close(fig)
    with (dest/'uniform_integer_mae.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
    (dest/'integration_validation.json').write_text(json.dumps(dict(plot_range=[lo,hi],definition='U=(1/h)*integral_a^b |integer_Hermite(round(2048*x))-erf_GELU(x)| dx',input_distribution='uniform continuous input in each interval, not empirical GPT-2 input density',method='analytic primitive, split at quantizer boundaries, stationary point and all residual roots',independent_check='adaptive quadrature in every quantizer bin',checks=audit),indent=2)+'\n')
    print(json.dumps(audit),flush=True)
if __name__=='__main__':main()
