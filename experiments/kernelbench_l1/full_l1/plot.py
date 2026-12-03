"""Reproduce three KernelBench L1 figures from the audited, read-only JSON snapshot.

Install: python -m pip install matplotlib scienceplots
Run: python plot.py
Input: ../figure_data/full_l1_results.json; all 100 tasks, no exclusions.
Metric: paired PyTorch CPU median / candidate median, three timing samples.
Start and best: one selected complete run per task, never maximum across runs.
Trajectories: recorded best-so-far; aggregate geometric mean across tasks.
Boxplots summarize between-task spread, not experimental uncertainty.
Output: three one-page vector PDFs; no rasterization or hidden outlier filtering.
"""
from pathlib import Path
import argparse
import json
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator
import numpy as np
import scienceplots  # noqa: F401 - registers the journal styles

INPUT_PATH = Path(__file__).resolve().parents[1] / 'figure_data/full_l1_results.json'
OUTPUT_PATH = Path(__file__).resolve().parent
# Explicit physical sizes; the task-level and 3x3 plots need extra height for 8pt text.
FIGURE_SIZE_IN = {'category_distribution': (7.0, 3.8),
                  'task_comparison': (7.0, 5.3),
                  'optimization_trajectory': (7.0, 4.8)}
# Okabe-Ito: shapes/line styles distinguish the conditions in grayscale too.
BLUE, ORANGE = '#0072B2', '#D55E00'
INK, GREY, GRID = '#222222', '#666666', '#E3E5E8'
DISPLAY = {'Matrix-related':'Matrix-related', 'Activation':'Activation',
           'Normalization':'Norm.', 'Pooling':'Pooling', 'Reduction':'Reduction',
           'Convolution':'Convolution', 'Scan':'Scan', 'Loss':'Loss', 'Attention':'Attention'}


def style():
    plt.style.use(['science', 'nature', 'no-latex'])
    plt.rcParams.update({
        'font.family':'sans-serif', 'font.sans-serif':['Arial','DejaVu Sans'],
        'font.size':8.5, 'axes.labelsize':9, 'axes.titlesize':9,
        'xtick.labelsize':8, 'ytick.labelsize':8, 'legend.fontsize':8.5,
        'pdf.fonttype':42, 'ps.fonttype':42, 'axes.linewidth':.65,
        'axes.spines.top':False, 'axes.spines.right':False,
        'xtick.top':False, 'ytick.right':False,
        'xtick.minor.visible':False, 'ytick.minor.visible':False,
        'lines.linewidth':1.25, 'savefig.facecolor':'white',
        'savefig.bbox':None, 'figure.facecolor':'white',
        'text.color':INK, 'axes.labelcolor':INK, 'axes.edgecolor':INK,
        'xtick.color':INK, 'ytick.color':INK,
    })


def log_axis(ax, low=.18, high=90, ticks=(.25,.5,1,2,4,8,16,32,64)):
    ax.set_yscale('log', base=2)
    ax.set_ylim(low,high)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.set_yticks(ticks,[f'{v:g}' for v in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis='y',color=GRID,linewidth=.5,zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(1,color=GREY,lw=.95,ls=(0,(4,3)),zorder=1)
    ax.tick_params(axis='both',length=3,width=.65,direction='out')


def legend_handles():
    return [Line2D([],[],color=BLUE,marker='o',mfc='white',mew=1,ms=4,lw=0,
                   label='Architector start'),
            Line2D([],[],color=ORANGE,marker='D',ms=3.7,lw=0,
                   label='Best after 4 rounds'),
            Line2D([],[],color=GREY,lw=.95,ls=(0,(4,3)),label='PyTorch CPU (1×)')]


def export(fig, output, stem):
    fig.canvas.draw()
    # Bounds test for visible text: a tight bounding box is not used to hide clipping.
    renderer=fig.canvas.get_renderer()
    width,height=fig.canvas.get_width_height()
    for text in fig.findobj(matplotlib.text.Text):
        if not text.get_visible() or not text.get_text():continue
        box=text.get_window_extent(renderer)
        assert box.x0>=-1 and box.y0>=-1 and box.x1<=width+1 and box.y1<=height+1, (
            stem,'text outside canvas',text.get_text(),tuple(box.bounds))
    path=output/(stem+'.pdf')
    temp=output/(stem+'.tmp.pdf')
    fig.savefig(temp,metadata={'Title':stem.replace('_',' '),
        'Subject':'Original-size KernelBench L1, 100 tasks; single-thread ARM CPU',
        'Creator':'CoreForge; Matplotlib + SciencePlots; reproducible plot.py'})
    temp.replace(path)
    plt.close(fig)


def category_distribution(data, output):
    fig,ax=plt.subplots(figsize=FIGURE_SIZE_IN['category_distribution'])
    fig.subplots_adjust(left=.084,right=.985,bottom=.20,top=.80)
    log_axis(ax)
    rng=np.random.default_rng(317)
    categories=data['categories']
    for i,cat in enumerate(categories):
        ts=[t for t in data['tasks'] if t['category']==cat]
        jitter=rng.uniform(-.095,.095,len(ts))
        for offset,key,color,marker in [(-.19,'start_speedup',BLUE,'o'),
                                        (.19,'best_speedup',ORANGE,'D')]:
            values=[t[key] for t in ts]
            if len(ts)>1:
                b=ax.boxplot([values],positions=[i+offset],widths=.28,whis=1.5,
                    patch_artist=True,showfliers=False,manage_ticks=False,
                    boxprops={'facecolor':matplotlib.colors.to_rgba(color,.14),
                              'edgecolor':color,'linewidth':1},
                    whiskerprops={'color':color,'linewidth':.9},
                    capprops={'color':color,'linewidth':.9},
                    medianprops={'color':INK,'linewidth':1.15})
            ax.scatter(i+offset+jitter,values,s=11 if len(ts)>1 else 26,
                marker=marker,facecolors='white' if key=='start_speedup' else color,
                edgecolors=color,linewidths=.55,alpha=.65 if len(ts)>1 else 1,zorder=3)
    ax.set_xlim(-.65,len(categories)-.35)
    counts={s['category']:s['n'] for s in data['summary']}
    labels=[('Matrix-\nrelated' if c=='Matrix-related' else DISPLAY[c])+f'\n(n={counts[c]})'
            for c in categories]
    ax.set_xticks(range(len(categories)),labels)
    ax.tick_params(axis='x',length=0,pad=8)
    ax.set_ylabel('Speedup over PyTorch CPU (log scale)',labelpad=7)
    all_row=data['summary'][-1]
    fig.text(.084,.95,'KernelBench L1: performance across operator categories',
             fontsize=10.5,weight='bold',ha='left',va='top')
    fig.text(.084,.882,f"100 tasks  |  {all_row['wins']}/100 faster than PyTorch  |  "
        f"{all_row['best_geomean']:.2f}× overall geometric mean",fontsize=8.5,color=GREY)
    fig.legend(handles=legend_handles(),loc='upper right',bbox_to_anchor=(.987,.852),
               ncol=3,frameon=False,columnspacing=1.25,handletextpad=.5,handlelength=1.8)
    fig.text(.084,.025,'Boxes: between-task spread; all task observations are shown. Attention has one task.',
             fontsize=8,color=GREY)
    export(fig,output,'category_distribution')


def task_comparison(data,output):
    # 53+47 tasks preserve category boundaries and readable individual task IDs.
    groups=[data['categories'][:5],data['categories'][5:]]
    fig,axes=plt.subplots(2,1,figsize=FIGURE_SIZE_IN['task_comparison'])
    fig.subplots_adjust(left=.084,right=.985,bottom=.155,top=.845,hspace=.66)
    for ax,cats in zip(axes,groups):
        ts=[t for cat in cats for t in data['tasks'] if t['category']==cat]
        log_axis(ax)
        for i,t in enumerate(ts):
            ax.plot([i,i],[t['start_speedup'],t['best_speedup']],color='#AEB5BD',lw=.8,zorder=2)
            ax.scatter(i,t['start_speedup'],s=13,marker='o',facecolor='white',
                       edgecolor=BLUE,lw=.7,zorder=3)
            ax.scatter(i,t['best_speedup'],s=13,marker='D',facecolor=ORANGE,
                       edgecolor=ORANGE,lw=.3,zorder=4)
        start=0
        for j,cat in enumerate(cats):
            count=sum(t['category']==cat for t in ts)
            if j%2==0:ax.axvspan(start-.5,start+count-.5,color='#F3F4F6',zorder=-1)
            if start:ax.axvline(start-.5,color='#D6D9DD',lw=.6,zorder=0)
            label_x=start+(count-1)/2
            label='Attn.' if cat=='Attention' else DISPLAY[cat]
            ax.text(label_x,1.045,label,ha='center',va='bottom',
                    transform=ax.get_xaxis_transform(),fontsize=8.5,weight='bold')
            start+=count
        ax.set_xlim(-.8,len(ts)-.2)
        ax.set_xticks(range(len(ts)),[f"{t['problem']:02d}" for t in ts],rotation=90)
        ax.tick_params(axis='x',pad=2,length=2,labelsize=8)
        ax.set_ylabel('Paired speedup (log scale)',labelpad=7)
    fig.text(.084,.97,'Every task: Architector start versus selected best',
             fontsize=10.5,weight='bold',ha='left',va='top')
    fig.legend(handles=legend_handles(),loc='upper left',bbox_to_anchor=(.077,.928),
        ncol=3,frameon=False,columnspacing=1.8,handlelength=2)
    fig.text(.535,.055,'KernelBench L1 task ID',ha='center',fontsize=9)
    fig.text(.084,.018,'All 100 tasks; each line connects two stages from the same selected four-round run.',
             color=GREY,fontsize=8)
    export(fig,output,'task_comparison')


def optimization_trajectory(data,output):
    fig,axes=plt.subplots(3,3,figsize=FIGURE_SIZE_IN['optimization_trajectory'])
    fig.subplots_adjust(left=.084,right=.985,bottom=.155,top=.815,wspace=.30,hspace=.60)
    for ax,s in zip(axes.flat,data['summary'][:-1]):
        log_axis(ax,low=.4,high=16,ticks=(.5,1,2,4,8,16))
        y=s['trajectory_geomean']
        ax.plot(range(5),y,color=ORANGE,marker='D',ms=3.2,lw=1.4,zorder=3)
        ax.scatter(0,y[0],s=22,facecolor='white',edgecolor=BLUE,lw=1.2,zorder=4)
        ax.set_xlim(-.18,4.4)
        ax.set_xticks(range(5),['Start','1','2','3','4'])
        ax.set_title(f"{s['category']} (n={s['n']})",loc='left',fontsize=8.5,weight='bold',pad=6)
        # Final point has its own exact summary label, offset into empty space.
        ax.annotate(f'{y[-1]:.2f}×',xy=(4,y[-1]),xytext=(-1,6),textcoords='offset points',
                    ha='right',va='bottom',fontsize=8,color=INK)
    fig.text(.084,.97,'Four rounds of optimization: best performance retained so far',
             fontsize=10.5,weight='bold',ha='left',va='top')
    overall=data['summary'][-1]
    fig.text(.084,.913,f"Overall geometric mean: {overall['start_geomean']:.2f}× → "
        f"{overall['best_geomean']:.2f}×  |  "
        f"{overall['best_geomean']/overall['start_geomean']:.2f}× gain over start",
        color=GREY,fontsize=8.5)
    fig.legend(handles=[Line2D([],[],color=BLUE,marker='o',mfc='white',lw=0,ms=4,
        label='Architector start'),Line2D([],[],color=ORANGE,marker='D',lw=1.3,ms=3.5,
        label='Best so far'),legend_handles()[-1]],loc='upper right',
        bbox_to_anchor=(.987,.912),ncol=3,frameon=False,columnspacing=1.5,handlelength=1.8)
    fig.text(.02,.48,'Geometric-mean speedup over PyTorch CPU (log scale)',
             rotation=90,ha='center',va='center',fontsize=9)
    fig.text(.535,.065,'Optimization round',ha='center',fontsize=9)
    fig.text(.084,.022,'Across-task geometric means; failed rounds retain the previous best. No confidence intervals inferred.',
             color=GREY,fontsize=8)
    export(fig,output,'optimization_trajectory')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=INPUT_PATH)
    parser.add_argument('--output',type=Path,default=OUTPUT_PATH)
    args=parser.parse_args()
    data=json.loads(args.data.read_text(encoding='utf-8'))
    assert len(data['tasks'])==100 and len({t['problem'] for t in data['tasks']})==100
    args.output.mkdir(parents=True,exist_ok=True)
    style()
    category_distribution(data,args.output)
    task_comparison(data,args.output)
    optimization_trajectory(data,args.output)
    print(json.dumps({'output':str(args.output),'figures':FIGURE_SIZE_IN}))


if __name__=='__main__':
    main()
