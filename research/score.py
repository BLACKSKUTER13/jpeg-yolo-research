"""Re-score stored predictions after visual review. Never evaluate AP on draft labels."""
import csv, json, shutil, sys, math, argparse, hashlib
from pathlib import Path
from diagnostics import read, write
def check(ok):
    if not ok: raise ValueError('Mismatch in review, predictions, manifest or image dimensions')
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('review',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--draft',action='store_true')
    a=parser.parse_args()
    base=a.run
    meta=json.loads((base/'run.json').read_bytes())
    sizes=read(base/'sizes.csv')
    originals=[r for r in sizes if r['variant']=='original']
    data=json.loads(a.review.read_bytes())
    ids=[r['image_id'] for r in originals]
    check(data['grid']==[1280,960] and len(originals)==len(data['frames'])==50 and len(set(ids))==50)
    check(meta['split_image_ids']['all']==ids and len(sizes)==350)
    images=[]; annotations=[];labels={}
    for i,(r,f) in enumerate(zip(originals,data['frames']),1):
        check(f['id']==r['image_id'] and f['sha']==r['source_sha256'])
        if not a.draft and f['ok'] is not True: raise ValueError('Not reviewed: '+str(i))
        w,h=int(r['width']),int(r['height'])
        check([w,h]==f['size'] and w*3==h*4)
        images.append(dict(id=i,width=w,height=h,file_name=r['source_file']))
        lines=[]
        for k,x,y,u,v in f['boxes']:
            check(k in list('bpcBPC') and 0<=x<u<=1280 and 0<=y<v<=960)
            idx='bpc'.index(k.lower())
            box=[x*w/1280,y*h/960,(u-x)*w/1280,(v-y)*h/960]
            annotations.append(dict(id=len(annotations)+1,image_id=i,category_id=idx+1,bbox=box,
                                    area=box[2]*box[3],iscrowd=0))
            lines.append(f'{idx} {(x+u)/2560} {(y+v)/1920} {(u-x)/1280} {(v-y)/960}\n')
        labels[r['image_id']]=''.join(lines)
    check(ids[45]=='20261223_002507')
    groups=meta['split_image_ids']
    groups['without46']=[n for n in ids if n!=ids[45]]
    groups['check49']=[n for n in groups['check'] if n!=ids[45]]
    check(len(groups['selection'])==30 and len(groups['check49'])==19 and not set(groups['selection'])&set(groups['check']))
    meta.update(inference_only=a.draft,label_status='AI_DRAFT' if a.draft else 'USER_REVIEWED',
                review_sha256=hashlib.sha256(a.review.read_bytes()).hexdigest())
    out=a.out
    out.mkdir(parents=True,exist_ok=False)
    (out/'metrics').mkdir()
    shutil.copyfile(base/'sizes.csv',out/'sizes.csv')
    shutil.copytree(base/'detections',out/'detections')
    (out/'run.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    (out/'metrics'/'ground_truth.json').write_text(json.dumps(dict(images=images,annotations=annotations,classes=meta['classes'],status=meta['label_status'])),encoding='utf8')
    if a.draft:
        print('Draft diagnostics only',len(annotations))
        return
    from experiment import evaluate
    (out/'labels').mkdir()
    for n,lines in labels.items(): (out/'labels'/(n+'.txt')).write_text(lines,encoding='ascii')
    preds=read(base/'detections'/'predictions.csv')
    metrics=[]
    for m in meta['models']:
        for v,q in meta['variants'].items():
            ds=[]
            for p in preds:
                if p['model']!=m['model'] or p['variant']!=v:continue
                x,y,u,t=[float(p[key]) for key in ('x1','y1','x2','y2')]
                ds.append(dict(image_id=ids.index(p['image_id'])+1,category_id=int(p['class_id'])+1,
                               score=float(p['confidence']),bbox=[x,y,u-x,t-y]))
            for group,names in groups.items():
                for res in evaluate(images,annotations,ds,[ids.index(n)+1 for n in names]):
                    metrics.append(dict(model=m['model'],variant=v,jpeg_quality=q,split=group,n_originals=len(names),**res))
    write(out/'metrics'/'ap.csv',metrics)
if __name__=='__main__':main()
