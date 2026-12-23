from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from diagnostics import read
from PIL import Image,ImageOps
import sys
run,stats,orig,out=map(Path,sys.argv[1:])
out.mkdir(exist_ok=True,parents=True)
ns=[r["image_id"] for r in read(run/'sizes.csv') if r['variant']=='original']
pred=read(run/'detections/predictions.csv')
fig,axes=plt.subplots(1,2,figsize=(6,2.28),layout='constrained')
for j,i in enumerate((6,37)):
    with Image.open(orig/(ns[i]+'.jpg')) as im:
        axes[j].imshow(ImageOps.exif_transpose(im).convert("RGB").resize((900,675)))
        axes[j].axis('off')
fig.savefig(out/'scenes.png',dpi=180,bbox_inches='tight',pad_inches=.01)
plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(6,4.87),layout='constrained')
for i,num in enumerate([3,41]):
    name=ns[num-1]
    for j,key in enumerate(['q95','q15']):
        ax=axes[i,j]
        with Image.open(run/'jpeg'/key/(name+'.jpg')) as im:
            ax.imshow(im.resize((1000,750)))
        ax.axis('off')
        ax.set_title('Кадр '+str(num)+'    /    Q = '+key[1:],fontsize=12,weight='bold',loc='left')
        for p in pred:
            if p['model']!='yolo11n' or p['image_id']!=name or p['variant']!=key or float(p['confidence'])<.25:continue
            x,y,u,v=[float(p[c])/4 for c in ('x1','y1','x2','y2')]
            k=int(p['class_id'])
            color=['#0069b9','#ab115c','#00805d'][k]
            for c,w in [('white',3.3),(color,1.8)]:ax.add_patch(Rectangle((x,y),u-x,v-y,ec=c,lw=w,fill=False))
            ax.annotate(['Книга','Телефон','Кружка'][k],(x,y),xytext=(2,-2),textcoords='offset points',va='top',color='white',fontsize=11,bbox=dict(fc=color,ec='none',pad=1.5))
fig.savefig(out/'example.png',dpi=220,bbox_inches='tight',pad_inches=.02)
plt.close(fig)
rows=read(stats/'summary.csv')
obs=read(stats/'objects.csv')
fig,axs=plt.subplots(1,2,figsize=(6.8,3.2),sharey=True)
fig.subplots_adjust(left=.095,right=.98,bottom=.22,top=.76,wspace=.10)
for ax,m in zip(axs,('yolo11n','yolo26n')):
    points=[p for p in rows if p['model']==m and p['variant']!='original']
    for k,label,color,marker in [('book','Книги','#005c99','o'),('cell phone','Телефоны','#ad1854','s'),('cup','Кружки','#007a5e','^')]:
        n=sum(r['category']==k and r['model']==m and r['variant']=='original' for r in obs)
        ax.plot([int(r['variant'][1:]) for r in points],[100*int(r[k])/n for r in points],marker=marker,color=color,label=label,lw=2,ms=6)
    ax.set_xticks([95,75,50,30,15,5])
    ax.set_xlim(100,0);ax.set_ylim(0,100);ax.set_yticks(range(0,101,20))
    ax.set_title(m.replace("yolo","YOLO"),fontsize=13,weight='bold')
    ax.tick_params(labelsize=11)
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',color='#d8dfe3')
axs[0].set_ylabel('Полнота, %',fontsize=12)
fig.text(.53,.04,'Параметр качества JPEG',ha='center',fontsize=12)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,fontsize=11)
fig.savefig(out/'recall.png',dpi=210)
