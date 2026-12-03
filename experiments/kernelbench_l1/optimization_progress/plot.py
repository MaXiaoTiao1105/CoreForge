"""Reproduce six publication figures from the frozen, validated JSON snapshot.

Input: ../figure_data/optimization_progress.json in the delivered directory.
Columns: stage 0..4, paired speedup, outcome, best_so_far, is_best.
Filters: latest complete four-round run per task; excluded tasks listed in JSON.
Transforms: none in plotting; best_so_far and paired ratios audited in data preparation.
PDF uses embedded TrueType fonts; PNG previews are 600 dpi, as requested.
"""
from pathlib import Path
import argparse
import json
import math
import os

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/coreforge-mpl-progress')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

INPUT_PATH = Path(__file__).resolve().parents[1] / 'figure_data/optimization_progress.json'
FIGURE_SIZE_IN = (7.0, 4.55)
PNG_DPI = 600
# Okabe-Ito colorblind-friendly palette plus redundant line/marker encodings.
BLUE, ORANGE, PURPLE, GREY = '#0072B2', '#D55E00', '#CC79A7', '#737373'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=INPUT_PATH)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
        'axes.linewidth': .65, 'lines.linewidth': 1.4,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white',
        'axes.spines.top': False, 'axes.spines.right': False,
    })
    generated = []
    for module in ['GEMM', 'Conv2D']:
        tasks = [t for t in data['tasks'] if t['module'] == module]
        for page in range(math.ceil(len(tasks) / 6)):
            subset = tasks[page * 6:(page + 1) * 6]
            fig, axes = plt.subplots(2, 3, figsize=FIGURE_SIZE_IN)
            fig.subplots_adjust(left=.085, right=.982, top=.862, bottom=.195,
                                wspace=.40, hspace=.57)
            for ax, task in zip(axes.flat, subset):
                points = task['points']
                x = np.array([p['stage'] for p in points])
                y = np.array([p['speedup'] if p['speedup'] is not None else np.nan for p in points])
                running = np.array([p['best_so_far'] for p in points])
                best = next(p for p in points if p['is_best'])
                ax.axhline(1, color=GREY, lw=1, ls=(0, (1.5, 2.5)), zorder=1)
                ax.step(x, running, where='post', color=ORANGE, lw=1.3,
                        ls=(0, (4, 2.5)), zorder=2)
                ax.plot(x, y, color=BLUE, marker='o', markersize=3.8,
                        markeredgewidth=.5, markeredgecolor='white', zorder=3)
                ax.scatter([best['stage']], [best['speedup']], marker='D', s=49,
                           facecolor='white', edgecolor=PURPLE, linewidth=1.6, zorder=5)
                ymax = max(1, float(np.nanmax(y))) * 1.29
                ax.set_ylim(0, ymax)
                ax.set_xlim(-.23, 4.23)
                ax.set_xticks(range(5), ['Start', 'R1', 'R2', 'R3', 'R4'])
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
                ax.grid(axis='y', color='#E5E5E5', lw=.5, zorder=0)
                ax.set_axisbelow(True)
                ax.tick_params(length=2.8, width=.6)
                ax.set_ylabel('Speedup (x)', labelpad=3)
                ax.set_title(f"L1/{task['problem']:02d}", loc='left', fontweight='bold', pad=6)
                label = 'Start' if best['stage'] == 0 else f"R{best['stage']}"
                ax.text(.98, .985, f"Best {best['speedup']:.3f}x ({label})",
                        transform=ax.transAxes, ha='right', va='top', fontsize=7.7,
                        color='#333333')
                for point in points:
                    if point['speedup'] is None:
                        text = 'invalid' if point['outcome'] == 'invalid_candidate' else 'blocked'
                        ax.annotate(text, xy=(point['stage'], .055),
                                    xycoords=('data', 'axes fraction'), ha='center',
                                    va='bottom', color='#555555', fontsize=7,
                                    bbox=dict(facecolor='white', edgecolor='none', pad=.5))
            for ax in list(axes.flat)[len(subset):]:
                ax.set_visible(False)
            if len(subset) < 6:
                ax = list(axes.flat)[len(subset)]
                ax.set_visible(True)
                ax.axis('off')
                ax.text(0, .92, 'Snapshot coverage', va='top', weight='bold', fontsize=9)
                ax.text(0, .72, '16 complete Conv2D tasks\nL1/75, 81: failed before\ncompleting four rounds\nL1/87: still running',
                        va='top', fontsize=8.5, linespacing=1.65, color='#444444')
            fig.suptitle(f'{module}: optimization trajectories', x=.085, y=.977,
                         ha='left', fontsize=11, weight='bold')
            fig.text(.982, .966, f'{page + 1} / {math.ceil(len(tasks) / 6)}', ha='right', fontsize=8.5)
            fig.text(.085, .913, 'Paired speedup relative to PyTorch CPU; each panel uses its own y-axis scale.',
                     fontsize=8, color='#444444')
            handles = [
                Line2D([0], [0], color=BLUE, marker='o', markersize=4, label='Measured candidate'),
                Line2D([0], [0], color=ORANGE, ls='--', label='Best so far'),
                Line2D([0], [0], color=PURPLE, marker='D', markerfacecolor='white',
                       markeredgewidth=1.4, ls='none', markersize=5, label='Selected optimum'),
                Line2D([0], [0], color=GREY, ls=':', label='PyTorch CPU (1x)'),
            ]
            fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.52, .073),
                       ncol=4, frameon=False, handlelength=2.2, columnspacing=1.25)
            fig.text(.085, .047, 'Start = Architector; R1-R4 = search rounds. Missing candidates are not assigned a speedup.',
                     fontsize=7.4, color='#555555')
            fig.text(.085, .018, 'Each valid point uses paired medians; repaired rounds show their final evaluation. No confidence intervals inferred.',
                     fontsize=7, color='#555555')
            stem = f'{module.lower()}_speedup_{page + 1:02d}'
            fig.savefig(args.output / f'{stem}.pdf', metadata={
                'Title': f'{module} optimization trajectories, page {page + 1}',
                'Subject': 'Original-size KernelBench L1 CPU; latest complete four-round runs',
                'Creator': 'Matplotlib; reproducible plot.py'})
            fig.savefig(args.output / f'{stem}.png', dpi=PNG_DPI)
            generated.append(stem)
            plt.close(fig)
    print(json.dumps({'figures': generated, 'size_inches': FIGURE_SIZE_IN, 'png_dpi': PNG_DPI}))


if __name__ == '__main__':
    main()
