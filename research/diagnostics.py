"""Fixed-threshold paired diagnostics. Pilot boxes are AI estimates, never approved labels."""
import argparse, csv, json
from pathlib import Path
from collections import defaultdict, Counter

def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def write(p,rows):
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def iou(a,b):
    def area(z):
        return (z[2]-z[0])*(z[3]-z[1])
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/(area(a)+area(b)-inter)

def match(boxes,preds,threshold=.25):
    used={}
    extra=[]
    for p in sorted(preds,key=lambda r:-float(r['confidence'])):
        if float(p['confidence'])<threshold:
            continue
        coords=[float(p[k]) for k in ('x1','y1','x2','y2')]
        overlap,index=max(((iou(coords,b[1:]),i) for i,b in enumerate(boxes)
                            if b[0]==int(p['class_id']) and i not in used),default=(0,-1))
        if overlap>=.5:
            used[index]=(overlap,float(p['confidence']))
        else:
            extra.append(p)
    return used,extra

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--pilot',action='store_true',help='Use 1000x750 unconfirmed pilot coordinates')
    parser.add_argument('--split',default='all')
    args=parser.parse_args()
    root=args.run
    meta=json.loads((root/'run.json').read_bytes())
    ids=meta['split_image_ids'][args.split]
    models=[x['model'] for x in meta['models']]
    variants=meta['variants']
    sizes=read(root/'sizes.csv')
    dims={r['image_id']:(int(r['width']),int(r['height'])) for r in sizes}
    boxes=defaultdict(list)
    if args.pilot:
        raw=json.loads((root/'boxes.json').read_bytes())
        assert set(raw)==set(dims) and set(dims.values())=={(4000,3000)}
        for name,bs in raw.items():
            boxes[name]=[[int(k),4*x,4*y,4*u,4*v] for k,x,y,u,v in bs]
    else:
        gt=json.loads((root/'metrics'/'ground_truth.json').read_bytes())
        names={r['id']:Path(r['file_name']).stem for r in gt['images']}
        assert set(names.values())==set(dims) and gt['classes']==meta['classes']
        for r in gt['annotations']:
            x,y,w,h=r['bbox']
            boxes[names[r['image_id']]].append([r['category_id']-1,x,y,x+w,y+h])
    predictions=defaultdict(list)
    for p in read(root/'detections'/'predictions.csv'):
        predictions[p['model'],p['variant'],p['image_id']].append(p)
    counts=read(root/'detections'/'counts.csv')
    assert len(counts)==len(dims)*len(models)*len(variants)
    assert all(len(predictions[r['model'],r['variant'],r['image_id']])==int(r['detections_count']) for r in counts)
    areas={}
    for name in ids:
        w,h=dims[name]
        for j,(k,x,y,u,v) in enumerate(boxes[name]):
            areas[name,j]=(u-x)*(v-y)/(w*h)*100
    # Compute class-specific medians using only the annotation geometry.
    import statistics
    medians={k:statistics.median(areas[n,j] for n,j in areas if boxes[n][j][0]==k)
             for k in range(len(meta['classes'])) if any(boxes[n][j][0]==k for n,j in areas)}
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    details=[]; summaries=[]; changes=[]; groups=[]; extras=[]
    for m in models:
        states={}
        for v in variants:
            good=set()
            fp=0
            for n in ids:
                matches,other=match(boxes[n],predictions[m,v,n])
                fp+=len(other)
                extras.extend(other)
                for j,b in enumerate(boxes[n]):
                    if j in matches:
                        good.add((n,j))
                    overlap,score=matches.get(j,(None,None))
                    details.append(dict(model=m,variant=v,image_id=n,object_id=j+1,category=meta['classes'][b[0]],
                                        area_pct=areas[n,j],detected=int(j in matches),matched_iou=overlap,matched_conf=score))
            states[v]=good
            s=[r for r in sizes if r["image_id"] in ids and r["variant"]==v]
            assert len(s)==len(ids)==len({r['image_id'] for r in s})
            summaries.append(dict(model=m,variant=v,total_bytes=sum(int(r['file_bytes']) for r in s),
                                  objects=len(areas),TP=len(good),FP=fp,FN=len(areas)-len(good),
                                  **{c:sum(boxes[n][j][0]==k for n,j in good) for k,c in enumerate(meta['classes'])}))
        for v in variants:
            base=states['q95']; cur=states[v]
            changes.append(dict(model=m,variant=v,retained=len(cur&base),lost=len(base-cur),
                                gained=len(cur-base),neither=len(areas)-len(cur|base)))
            for k,median in medians.items():
                for label in ('lower','upper'):
                    keys={(n,j) for n,j in areas if boxes[n][j][0]==k and
                          ((areas[n,j]<=median)==(label=='lower'))}
                    groups.append(dict(model=m,variant=v,category=meta['classes'][k],group=label,
                                       median_pct=median,n=len(keys),found=len(keys&cur),
                                       recall=len(keys&cur)/len(keys) if keys else None,
                                       lost_vs_q95=len(keys&(base-cur)),gained_vs_q95=len(keys&(cur-base))))
    write(out/'summary.csv',summaries)
    write(out/'paired.csv',changes)
    write(out/'objects.csv',details)
    write(out/'by_size.csv',groups)
    if extras: write(out/'unmatched.csv',extras)
    (out/'status.txt').write_text(('PILOT, AI boxes only' if args.pilot else meta.get('label_status','Reviewed labels from run'))+
                                  ', split='+args.split+', conf >= 0.25, IoU >= 0.50\n',encoding='utf8')

if __name__=='__main__':
    main()
