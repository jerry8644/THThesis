"""Append cumulative refinement panels to an existing experiment sequence."""
import argparse,csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import run as runner


def panel(ax,metric,stats,title,ymax):
    mids=[(s['left']+s['right'])/2 for s in stats]
    ax.bar(mids,[float(s['uniform_interval_mae'])*1e6 for s in stats],width=[(s['right']-s['left'])*.86 for s in stats],color='#3564bb',zorder=3)
    labels=[f'[{s["left"]:g}, {s["right"]:g})' for s in stats]
    ax.set_xticks(mids,labels,rotation=45,ha='right',fontsize=11)
    ax.set_xlim(-8.1,8.1);ax.set_ylim(0,ymax);ax.grid(axis='y',alpha=.2,zorder=0)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.set_ylabel('格內平均絕對誤差 U（×10⁻⁶）',fontsize=12)
    ax.set_title(title,loc='left',pad=51,fontsize=17)
    text=f'Last-token top-1 match: {metric["last_token_top1_match_pct"]:.4f}% ({metric["matching_paragraphs"]:,} / {metric["paragraphs"]:,})\nPPL: {metric["ppl"]:.8f} | PPL 相對變化: {metric["delta_ppl_pct"]:+.6f}%'
    ax.text(1,1.045,text,transform=ax.transAxes,ha='right',va='bottom',fontsize=11,linespacing=1.4)
    return dict(title=title,bars=len(stats),labels=labels,metric=metric)
