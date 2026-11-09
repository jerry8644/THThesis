"""Raw GELU/Phi cubic Hermite comparison: one, two and three uniform cells."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from compare_gelu_phi_curves import approximations, density

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'output/gelu-phi-curve-comparison-2026-11-03/results.json'
BLUE, ORANGE = '#2066a8', '#cd752b'


def panels(axs, n, row):
    nodes, hg, hp = approximations(n, 'hermite3')
    x = np.unique(np.r_[np.linspace(-4, 2, 12001), nodes])
    g, p = x*ndtr(x), ndtr(x)
    eg, ep = hg(x)-g, hp(x)-p
    for ax, exact, approx, color, name, ylim in [
        (axs[0], g, hg(x), BLUE, 'GELU', (-.65, 2.1)),
        (axs[1], p, hp(x), ORANGE, 'Φ', (-.08, 1.08))]:
        ax.plot(x, exact, c='#30343b', lw=2, label='原始曲線')
        ax.plot(x, approx, c=color, lw=1.8, ls='--', label='三次近似')
        ax.scatter(nodes, nodes*ndtr(nodes) if name=='GELU' else ndtr(nodes),
                   c=color, s=24, zorder=4)
        ax.set_ylim(*ylim)
        ax.set_ylabel(name+' 函數值')
        ax.legend(frameon=False, fontsize=9, loc='upper left')
    for ax, y1, y2, name in [(axs[2], eg, ep, '正負誤差：近似 − 原值'),
                              (axs[3], abs(eg), abs(ep), '絕對誤差')]:
        ax.plot(x, y1, color=BLUE, lw=1.8, label='GELU')
        ax.plot(x, y2, color=ORANGE, lw=1.8, label='Φ')
        bound = max(row['gelu']['max_abs'], row['phi']['max_abs'])*1.13
        ax.set_ylim((-bound, bound) if ax is axs[2] else (0, bound))
        ax.axhline(0, color='#a3a7ac', lw=.6)
        ax.set_ylabel(name)
        ax.legend(frameon=False, fontsize=9, loc='upper right')
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    for ax in axs:
        ax.set_xlim(-4, 2)
        ax.set_xticks(nodes)
        ax.tick_params(axis='x', length=4)
        ax.spines[['top','right']].set_visible(False)
    axs[0].set_title(f'{n} 格｜每格寬 {6/n:g}\n分割點：'+ '、'.join(f'{v:g}' for v in nodes),
                     loc='left', fontsize=14, pad=12)
    axs[-1].set_xlabel('x\n平均絕對誤差：GELU '+f"{row['gelu']['mean_abs']:.6g}"+
                        '；Φ '+f"{row['phi']['mean_abs']:.6g}", fontsize=10)


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    data=json.loads(SOURCE.read_text())
    rows={r['cells']:r for r in data['rows'] if r['method']=='hermite3' and r['cells']<=3}
    mp.mp.dps=60
    phi=lambda x:mp.erfc(-x/mp.sqrt(2))/2
    gelu=lambda x:x*phi(x)
    cell_results=[]
    for n, row in rows.items():
        nodes,hg,hp=approximations(n,'hermite3')
        for fn,spline,derivative in [(ndtr,hp,density),
                                    (lambda x:x*ndtr(x),hg,lambda x:ndtr(x)+x*density(x))]:
            assert np.max(abs(spline(nodes)-fn(nodes)))<2e-14
            assert np.max(abs(spline(nodes,1)-derivative(nodes)))<2e-14
        for name, spline, fun in [('gelu',hg,gelu),('phi',hp,phi)]:
            total=0
            for a,b in zip(nodes[:-1],nodes[1:]):
                aa,bb=mp.mpf(float(a)),mp.mpf(float(b));h=bb-aa
                fa,fb,da,db=fun(aa),fun(bb),mp.diff(fun,aa),mp.diff(fun,bb)
                # High precision independent endpoint-basis samples.
                for k in range(65):
                    u=mp.mpf(k)/64;x=aa+h*u
                    y=(2*u**3-3*u*u+1)*fa+(u**3-2*u*u+u)*h*da+(-2*u**3+3*u*u)*fb+(u**3-u*u)*h*db
                    assert abs(float(y)-float(spline(float(x))))<3e-14
                exact=ndtr if name=='phi' else lambda x:x*ndtr(x)
                error=lambda x:float(spline(x)-exact(x))
                cuts=np.linspace(a,b,65)
                area=sum(quad(lambda x:abs(error(x)),l,r,epsabs=1e-15)[0]
                         for l,r in zip(cuts[:-1],cuts[1:]))
                total+=area
                cell_results.append(dict(cells=n,curve=name,left=float(a),right=float(b),
                                         mean_abs=area/(b-a),whole_interval_contribution=area/6))
            assert abs(total/6-row[name]['mean_abs'])<3e-12
    # Independently verify the analytic fourth derivatives used in the explanation.
    for x in [-3.7,-2.5,-1.3,-.4,0.,.8,1.7]:
        t=mp.mpf(x);pdf=mp.exp(-t*t/2)/mp.sqrt(2*mp.pi)
        assert abs(mp.diff(phi,t,4)-(3*t-t**3)*pdf)<mp.mpf('1e-55')
        assert abs(mp.diff(gelu,t,4)-(-t**4+7*t*t-4)*pdf)<mp.mpf('1e-55')
    # For cubic interpolation, Hermite error is a weighted contribution of f''''.
    # Do not claim that absolute errors cancel between cells or opposite signs.
    evidence=dict(source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        rows=rows,cells=cell_results,passed=True,
        derivative_formulas=dict(phi_fourth='(3*x-x^3)*normal_density(x)',
                                 gelu_fourth='(-x^4+7*x^2-4)*normal_density(x)'),
        two_to_three_mean_reduction_factors={name:rows[2][name]['mean_abs']/rows[3][name]['mean_abs']
                                            for name in ['gelu','phi']},
        explanation_limits=['Uniform cubic endpoint Hermite only, not global best cubic approximation.',
                            'Zero becomes a node with three cells, but this alone does not prove superiority.',
                            'Fourth-derivative sign variation influences interpolation error; absolute errors are never canceled in the metric.',
                            'Plots compare raw Phi, not x times approximated Phi.'])
    (out/'diagnostics.json').write_text(json.dumps(evidence,indent=2)+'\n')
    (out/'source.py').write_text(Path(__file__).read_text())
    plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,
                         'font.size':11,'figure.facecolor':'white','svg.fonttype':'none'})
    fig,axes=plt.subplots(4,3,figsize=(16,13),layout='constrained')
    for col,n in enumerate([1,2,3]):panels(axes[:,col],n,rows[n])
    fig.suptitle('GELU 與 Φ：相同分割點、相同三次 Hermite\n黑實線＝原曲線；彩色虛線＝近似；圓點＝端點值與斜率吻合處',fontsize=19)
    fig.savefig(out/'comparison.png',dpi=180)
    fig.savefig(out/'comparison.svg')
    plt.close(fig)
    for n in [1,2,3]:
        fig,axes=plt.subplots(2,2,figsize=(12,7.8),layout='constrained')
        panels([axes[0,0],axes[0,1],axes[1,0],axes[1,1]],n,rows[n])
        fig.suptitle(f'{n} 格對照｜GELU 與 Φ 本身的三次 Hermite 近似',fontsize=18)
        fig.savefig(out/f'{n}_cells.png',dpi=180)
        plt.close(fig)
    print(json.dumps(evidence['two_to_three_mean_reduction_factors']))
    print(json.dumps(cell_results,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);main(p.parse_args().output)
