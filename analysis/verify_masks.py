"""Independent check of the binary test masks against the archived masks."""
from pathlib import Path
import sys, gzip, json
import cv2
import numpy as np
f=Path(sys.argv[1])/'v2/frozen'
d=Path(sys.argv[2])
rows=json.load(gzip.open(f/'manifest.json.gz'))
items=[r for r in rows if r['split']=='test']
checked=0
for first in sorted(set(r['index']//5000*5000 for r in items)):
    with gzip.open(f/f'masks-{first:05}.bin.gz','rb') as stream:
        for r in items:
            i=r['index']
            if not first<=i<first+5000: continue
            stream.seek((i-first)*32768)
            data=stream.read(32768)
            mask=cv2.imdecode(np.frombuffer((d/r['mask']).read_bytes(),np.uint8),0)
            assert mask.shape==(512,512) and np.packbits(mask>0).tobytes()==data
            checked+=1
assert checked==len(items)==2802
print(checked, 'test masks match the released pixels exactly.')