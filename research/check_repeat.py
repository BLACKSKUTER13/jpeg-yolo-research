"""Cross-check a repeat made with stripped JPEGs against archived inference."""
from diagnostics import read
from pathlib import Path
import sys
a,b,manifest=map(Path,sys.argv[1:])
lookup={r["image_id"]:r for r in read(manifest)}
assert len(lookup)==50
for f in ('sizes.csv','detections/counts.csv','detections/predictions.csv'):
    first,second=read(a/f),read(b/f)
    assert len(first)==len(second)
    for x,y in zip(first,second,strict=True):
        item=lookup[x['image_id']]
        assert x.pop('source_sha256')==item['camera_sha256']
        assert y.pop('source_sha256')==item['clean_sha256']
        if x['variant']=='original':
            assert x.pop('file_bytes')==item['camera_bytes']
            assert y.pop('file_bytes')==item['clean_bytes']
        if x!=y:raise ValueError((x['image_id'],x['variant'],f,'different predictions or measurements'))
    print(f,len(first),'matched')
