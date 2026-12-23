"""Paired leave-one-scenario-out analysis for fixed tolerances, no retraining."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse, json
from diagnostics import read, write
from experiment import evaluate

def main(run,splits,out):
    splits=read(splits)
    gt=json.loads((run/'metrics/ground_truth.json').read_bytes())
    meta=json.loads((run/'run.json').read_bytes())
    imgs,labels=gt['images'],gt['annotations']
    groups=defaultdict(dict)
    ix={Path(im['file_name']).stem:im['id'] for im in imgs}
    for r in splits:
        groups[r['split']][ix[r['image_id']]]=r['scene_id']
    assert all(len(d)==2*len(set(d.values())) and set(Counter(d.values()).values())=={2} for d in groups.values())
    assert all(set(map(ix.get,meta['split_image_ids'][s]))==set(d) for s,d in groups.items())
    preds=defaultdict(list)
    for r in read(run/'detections/predictions.csv'):
        x,y,u,v=(float(r[k]) for k in ('x1','y1','x2','y2'))
        preds[r['model'],r['variant']].append(dict(image_id=ix[r['image_id']],category_id=int(r['class_id'])+1,
            score=float(r['confidence']),bbox=[x,y,u-x,v-y]))
    sizes={(ix[r['image_id']],r['variant']):int(r['file_bytes']) for r in read(run/'sizes.csv')}
    choices=read(run/'report/choices.csv')
    variants={v:q for v,q in meta['variants'].items() if q}
    base_ap={(r['model'],r['split'],r['variant']):float(r['ap50'])*100
             for r in read(run/'metrics/ap.csv') if r['class']=='all'}
    result=[]
    details=[]
    for m in [model['model'] for model in meta['models']]:
        for split,assign in groups.items():
            for omitted in ['none']+sorted(set(assign.values())):
                ids=[i for i in assign if assign[i]!=omitted]
                ap={};total={}
                for v in variants:
                    stats=evaluate(imgs,labels,preds[m,v],ids)
                    ap[v]=100*stats[0]['ap50']
                    details.append(dict(model=m,split=split,omitted=omitted,n=len(ids),variant=v,
                                        total_bytes=sum(sizes[i,v] for i in ids),
                                        **{r['class']:100*r['ap50'] for r in stats}))
                    total[v]=sum(sizes[i,v] for i in ids)
                    if omitted=='none': assert abs(ap[v]-base_ap[m,split,v])<1e-8
                for tol in (5,2):
                    ref=next(r['variant'] for r in choices if r['model']==m and r['split']=='selection' and int(r['tolerance_pp'])==tol)
                    if split=='selection':
                        eligible=[v for v in variants if ap['q95']-ap[v]<=tol+1e-10]
                        chosen=min(eligible,key=lambda v:(total[v],-ap[v],-variants[v]))
                        if omitted=='none':assert chosen==ref
                    else:chosen=ref
                    drop=ap['q95']-ap[chosen]
                    result.append(dict(model=m,split=split,omitted=omitted,n=len(ids),tolerance_pp=tol,
                        variant=chosen,reference=ref,drop_pp=drop,within_limit=drop<=tol+1e-10))
    write(out,result)
    write(out.with_name('class_resampling.csv'), details)
    for m in ('yolo11n','yolo26n'):
        for split in groups:
            for t in (5,2):
                rows=[r for r in result if r['model']==m and r['split']==split and r['tolerance_pp']==t and r['omitted']!='none']
                d=[r['drop_pp'] for r in rows]
                print(m,split,t,Counter(r['variant'] for r in rows),min(d),max(d),sum(r['within_limit'] for r in rows))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','splits','out'):p.add_argument(name,type=Path)
    main(**vars(p.parse_args()))
