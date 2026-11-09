"""Plot the frozen maximum-guard candidate and its own held-out comparison."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def main(folder):
    results = json.loads((folder / 'results.json').read_text())
    tables = {name: json.loads((folder / 'tables' / f'{name}.json').read_text())
              for name in ['H05', 'W10C']}
    plt.rcParams.update({'font.family': 'Arial Unicode MS', 'font.size': 12,
                         'axes.unicode_minus': False, 'savefig.facecolor': 'white'})
    colors = {'H05': '#3975ad', 'W10C': '#db8c31'}
    names = {'H05': '原版 H05', 'W10C': '新表 W10C'}
    fig = plt.figure(figsize=(11, 7.1), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.35])
    layout = fig.add_subplot(grid[0, :])
    for y, name in [(1, 'H05'), (0, 'W10C')]:
        nodes = tables[name]['nodes']
        for left, right in zip(nodes[:-1], nodes[1:]):
            layout.add_patch(Rectangle((left, y-.17), right-left, .34,
                                      facecolor=colors[name], edgecolor='white', linewidth=1))
        layout.vlines(nodes, y-.24, y-.18, color=colors[name], linewidth=.8)
    layout.set(xlim=(-4, 2), ylim=(-.65, 1.55), xticks=np.arange(-4, 3),
               yticks=[0, 1], yticklabels=['新表：10 格', '原版：12 格'], xlabel='x')
    layout.set_title('節點重新分配；兩者儲存容量上限均為 400 bytes', pad=12)
    layout.spines[['top', 'right', 'left']].set_visible(False)
    layout.tick_params(axis='y', length=0)
    metrics = results['heldout_aggregate']['metrics']
    for col, (metric, title) in enumerate([
        ('product_mean_abs', '乘 B 後：平均絕對誤差'),
        ('product_max_abs', '乘 B 後：最大單項絕對誤差'),
    ]):
        ax = fig.add_subplot(grid[1, col])
        ratios = [metrics[name][metric] / metrics['H05'][metric] for name in tables]
        bars = ax.bar([0, 1], ratios, color=[colors[name] for name in tables], width=.55)
        ax.set(xticks=[0, 1], xticklabels=[names[name] for name in tables],
               ylim=(0, max(ratios)*1.28), ylabel='相對原版（原版 = 1）')
        ax.set_title(title, pad=12)
        ax.spines[['top', 'right']].set_visible(False)
        for bar, ratio, name in zip(bars, ratios, tables):
            ax.text(bar.get_x()+bar.get_width()/2, ratio+.03*max(ratios),
                    f'{ratio:.3f}\n{metrics[name][metric]:.4e}', ha='center', va='bottom')
    indices = '、'.join(map(str, results['new_heldout_indices']))
    fig.suptitle('共享加權非均勻 Hermite：獨立四段資料比較', fontsize=17)
    fig.supxlabel(f'驗證段落 {indices}；65,536 筆輸入。原版有效 400 bytes；新表有效 372 bytes、補齊 28 bytes。\n'
                  'Hermite 已量化；B 使用原模型權重，乘積未另取整。未量測 proving time 或證明期間 memory。',
                  fontsize=10)
    path = folder / 'comparison.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    main(parser.parse_args().folder.resolve())
