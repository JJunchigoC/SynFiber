"""Shared plotting helpers for the paper's matched module-ablation experiment."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

TAGS = ('full', 'no_context', 'no_rejection')
NAMES = ('Full BCFX-Net', 'Without context', 'Without rejection')
KEYS = ('dice', 'iou', 'precision', 'recall', 'cldice', 'centerline_f1_2px')
LABELS = ('Dice', 'Foreground IoU', 'Precision', 'Recall', 'clDice', 'Centerline F1')
COLORS = ('#087E8B', '#BC7345', '#7971AD')

def make_figure(means, tags=TAGS, names=NAMES,
                footer='Matched module ablation  |  512 images  |  3 training seeds  |  Mean +/- sample SD'):
    plt.rcParams.update({'font.family':'Arial','font.size':7,'pdf.fonttype':42,
                         'ps.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,
                         'axes.spines.right':False,'axes.linewidth':.6})
    fig = plt.figure(figsize=(183/25.4,128/25.4))
    grid = fig.add_gridspec(2,2,left=.09,right=.98,bottom=.13,top=.86,hspace=.61,wspace=.40)
    a,b,c = fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1]),fig.add_subplot(grid[1,:])
    markers=('o','s','^')
    for j, tag in enumerate(tags):
        vals = means[tag]; x = np.arange(3)+(j-1)*.19
        a.errorbar(x, vals[:,[0,4,5]].mean(0), yerr=vals[:,[0,4,5]].std(0,ddof=1),
                   fmt=markers[j],color=COLORS[j],ms=3.6,capsize=2,lw=.85,label=names[j])
        for seed in range(3):
            a.scatter(x+(seed-1)*.026,vals[seed,[0,4,5]],s=7,color=COLORS[j],alpha=.45,marker=markers[j])
        b.errorbar(vals[:,2].mean(), vals[:,3].mean(),xerr=vals[:,2].std(ddof=1),
                   yerr=vals[:,3].std(ddof=1),fmt=markers[j],color=COLORS[j],ms=4,capsize=2,lw=.85)
        b.scatter(vals[:,2], vals[:,3],s=9,color=COLORS[j],alpha=.45,marker=markers[j])
    a.set(xticks=range(3),xticklabels=['Dice','clDice','Centerline F1'],ylabel='Score',ylim=(.885,.985))
    b.set(xlabel='Precision',ylabel='Recall',xlim=(.895,.95),ylim=(.895,.955))
    for j,tag in enumerate(tags[1:]):
        delta=100*(means[tag]-means[tags[0]])
        c.errorbar(np.arange(6)+(j-.5)*.18,delta.mean(0),yerr=delta.std(0,ddof=1),
                   fmt=markers[j+1],color=COLORS[j+1],ms=4,capsize=2,lw=.9)
    # Include all observations and error bars even when a new experiment has a
    # different score range from the historical reference.
    for ax,cols,dim in [(a,[0,4,5],'y'),(b,[2],'x'),(b,[3],'y')]:
        lows=[min(v[:,cols].min(),(v[:,cols].mean(0)-v[:,cols].std(0,ddof=1)).min()) for v in means.values()]
        highs=[max(v[:,cols].max(),(v[:,cols].mean(0)+v[:,cols].std(0,ddof=1)).max()) for v in means.values()]
        bounds=(max(0,min(lows)-.009),min(1,max(highs)+.009))
        (ax.set_xlim if dim=='x' else ax.set_ylim)(bounds)
    c.axhline(0,color='#68777B',lw=.8,ls='--')
    c.set(xticks=range(6),xticklabels=['Dice','IoU','Precision','Recall','clDice','Centerline F1'],
          ylabel='Removal - full (pp)',ylim=(-4.8,3.1))
    deltas=[100*(means[t]-means[tags[0]]) for t in tags[1:]]
    low=min(0,min((d.mean(0)-d.std(0,ddof=1)).min() for d in deltas))
    high=max(0,max((d.mean(0)+d.std(0,ddof=1)).max() for d in deltas))
    pad=max(.2,(high-low)*.12)
    c.set_ylim(low-pad,high+pad)
    for ax,panel,title in [(a,'a','Overlap and structure'),(b,'b','Operating-point tradeoff'),
                            (c,'c','Effect of module removal')]:
        ax.text(-.055 if panel=='c' else -.13,1.10,panel,transform=ax.transAxes,fontsize=9,weight='bold')
        ax.set_title(title,fontsize=8,loc='left',pad=10)
        ax.tick_params(labelsize=6.5,width=.6,length=3)
        ax.yaxis.grid(True,color='#E5E9EA',lw=.5);ax.set_axisbelow(True)
    handles,labels=a.get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.53,.985),ncol=3,
               frameon=False,fontsize=7,handletextpad=.4,columnspacing=1.5)
    fig.text(.53,.028,footer,
             ha='center',fontsize=6.3,color='#46565D')
    return fig


def table_tex(number,caption,headers,rows,widths):
    lines=[r'\begin{table}[!htbp]',r'\centering\small',r'\caption{'+caption+'}',
           r'\label{tab:ablation_S'+str(number)+'}',r'\begin{tabular}{'+widths+'}',
           r'\toprule',' & '.join(headers)+r' \\',r'\midrule']
    lines += [' & '.join(row)+r' \\' for row in rows]
    return '\n'.join(lines+[r'\bottomrule',r'\end{tabular}',r'\end{table}'])+'\n'
