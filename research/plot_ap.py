"""Plot measured detection accuracy and file sizes. Requires measurements/report."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from diagnostics import read
import sys
stats,out=map(Path,sys.argv[1:])
rows=read(stats/'report/measurements.csv')
fig,axs=plt.subplots(2,1,figsize=(4.5,4.0),sharex=True)
fig.subplots_adjust(left=.16,right=.96,bottom=.15,top=.88,hspace=.32)
for ax,m in zip(axs,('yolo11n','yolo26n')):
    for s,k,marker,col,ls in [('selection','Выбор','o','#114677','-'),('check','Проверка','s','#bb4906','--')]:
        rr=[r for r in rows if r['model']==m and r['split']==s and r['variant']!='original']
        xx=[int(r['Q']) for r in rr]
        yy=[float(r['mAP50_pct']) for r in rr]
        ax.plot(xx,yy,linestyle=ls,lw=1.6,marker=marker,ms=4.8,markerfacecolor='white' if s=='check' else col, color=col,label=k)
    ax.set_xticks([95,75,50,30,15,5])
    ax.set_xlim(100,0);ax.set_ylim(52,88);ax.set_yticks([55,65,75,85])
    ax.set_ylabel('Средняя точность, %',fontsize=10)
    ax.text(.04,.1,m.replace('yolo','Детектор YOLO'),weight='bold',transform=ax.transAxes)
    ax.tick_params(labelsize=9)
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',color='#d8dfe3')
axs[1].set_xlabel('Параметр качества JPEG')
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,fontsize=10)
fig.savefig(out/'accuracy.png',dpi=340)
