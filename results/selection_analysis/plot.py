"""Make the report figure from summary_all.csv, after analyze.py."""
import csv
import os
from pathlib import Path
OUT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(OUT.parent/'.mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import MaxNLocator

for font in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC']:
    if font in fm.get_font_names():
        plt.rcParams['font.family'] = font
        break
plt.rcParams.update({'axes.unicode_minus':False,'font.size':10.5,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#BED0D6',
                     'text.color':'#142F40','xtick.color':'#405962','ytick.color':'#405962'})
with (OUT/'summary_all.csv').open(encoding='utf-8') as f:
    data = {(int(r['mu']),int(r['k']),r['method'],int(r['flip_pct'])):r for r in csv.DictReader(f)}
series = [('similarity',5,'相似度 k=5','#CB6116','o'),
          ('similarity',10,'相似度 k=10','#00698D','s'),
          ('similarity',15,'相似度 k=15','#7B4A98','^'),
          ('all',10,'全量 20 个','#344658',''),
          ('none',10,'无先验','#76898F','')]
fig, axes = plt.subplots(2,2,figsize=(11.5,7.5))
fig.subplots_adjust(left=.085,right=.97,top=.79,bottom=.135,hspace=.31,wspace=.25)
xs = list(range(0,51,10))
for col,mu in enumerate([0,4]):
    for row,metric in enumerate(['accuracy','kl']):
        ax = axes[row,col]
        if not row:
            ax.set_title(f'先验均值 μ = {mu}',loc='left',fontsize=13,pad=11,weight='bold')
        for method,k,label,color,mark in series:
            scale = 100 if not row else 1
            ys = [scale*float(data[mu,k,method,x][metric]) for x in xs]
            ax.plot(xs,ys,color=color,marker=mark,markersize=5.4,markerfacecolor='white',
                    markeredgewidth=1.6,linewidth=2.1 if mark else 1.55,label=label,
                    linestyle='-' if mark else ('--' if method=='all' else ':'),
                    zorder=4 if mark else 2)
        ax.set_xticks(xs)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_ylabel('准确率（%）' if not row else 'KL（nat）',labelpad=8)
        if row: ax.set_xlabel('翻转任务占比（%）')
        ax.margins(y=.14)
        ax.grid(axis='y',color='#E0E7E9',lw=.85)
        ax.tick_params(length=0,pad=6)
fig.text(.042,.943,'保留任务数量对预测表现的影响',size=17,weight='bold')
fig.legend(*axes[0,0].get_legend_handles_labels(),frameon=False,ncol=5,loc='upper left',
           bbox_to_anchor=(.032,.921),columnspacing=2.45)
fig.text(.044,.027,'每点为 60 组任务的均值。KL 从 MCMC 参考分布到模型，越低越好。各子图纵轴范围不同。',color='#405962',fontsize=10)
fig.savefig(OUT/'ablation.png',dpi=200)
plt.close(fig)
