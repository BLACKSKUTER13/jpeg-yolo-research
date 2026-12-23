"""Remove APP1..APP15 and COM from the JPEG header. Accept only upright single-frame sources.
Compare the decoded RGB arrays; do not overwrite originals or change the experiment inputs.
"""
from pathlib import Path
import hashlib,io,csv,argparse
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from diagnostics import read, write

def strip(data):
    assert data[:2]==b'\xff\xd8'
    buf=bytearray(data[:2])
    pos=2
    while pos<len(data):
        if data[pos]!=255:raise ValueError("Malformed header")
        marker=data[pos+1]
        if marker==218:
            end=data.index(b'\xff\xd9',pos)+2
            return bytes(buf)+data[pos:end]
        n=int.from_bytes(data[pos+2:pos+4],'big')
        if n<2:raise ValueError('Segment length')
        if not (225<=marker<=239 or marker==254):buf.extend(data[pos:pos+n+2])
        pos+=n+2
    raise ValueError('Missing scan')
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('originals','sizes','out'):parser.add_argument(k,type=Path)
    a=parser.parse_args()
    records=[r for r in read(a.sizes) if r['variant']=='original']
    folder=a.out/'images'
    folder.mkdir(exist_ok=False,parents=True)
    def clean(r):
        name=r['source_file']
        assert Path(name).name==name
        raw=(a.originals/name).read_bytes()
        if sha(raw)!=r['source_sha256']:raise ValueError(name)
        img=strip(raw)
        with Image.open(io.BytesIO(raw)) as orig,Image.open(io.BytesIO(img)) as copy:
            if orig.getexif().get(274,1)!=1 or copy.getexif() or len(copy.applist)>1:raise ValueError(name)
            pixels=orig.convert('RGB').tobytes()
            if pixels!=copy.convert('RGB').tobytes():raise ValueError('RGB changed')
        (folder/name).write_bytes(img)
        return dict(image_id=r['image_id'],camera_bytes=len(raw),clean_bytes=len(img),camera_sha256=sha(raw),clean_sha256=sha(img),rgb_sha256=sha(pixels))
    with ThreadPoolExecutor(4) as pool: rows=list(pool.map(clean,records))
    write(a.out/'manifest.csv',rows)
    print(len(rows),'identical RGB images;',sum(r['clean_bytes'] for r in rows),'bytes. Visual privacy review still required.')
if __name__=='__main__':main()
