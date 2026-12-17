"""CPU-only diagnostic. Check whole mask and each substantial component in both directions."""
from common import *
from collections import Counter
import numpy as np,cv2,psutil
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from select_v2 import jsonlines

def parts(a,b):
    n,labels,stats,_=cv2.connectedComponentsWithStats(a,connectivity=8)
    sizes=stats[1:,cv2.CC_STAT_AREA]
    # Ignore tiny components only when computing the diagnostic. No mask edits.
    large=sizes>=max(12,int(a.sum()*.01))
    if not large.any():return 0,0.
    matched=np.bincount(labels[b>0],minlength=n)[1:]
    return int(large.sum()),round(float((matched[large]/sizes[large]).min()),4)

def check(r):
    p=r['pid'];path=out(p,'mask_tiny');mask=out(p,'masks512')
    x=dict(pid=p,tid=r['tid'],name=r['name'],reason=r['reason'],crop=r['crop'],review_mask=str(mask.relative_to(ROOT)))
    try:
        with Image.open(path) as small,Image.open(mask) as full:
            assert full.size==(512,512)
            a=np.asarray(small.crop(r['window']).resize((512,512),Image.Resampling.NEAREST),dtype='uint8')>0
            b=np.asarray(full,dtype='uint8')>0
        if not a.any() or not b.any():raise ValueError('empty')
        iou=np.count_nonzero(a&b)/np.count_nonzero(a|b)
        na,ca=parts(a.astype('uint8'),b);nb,cb=parts(b.astype('uint8'),a)
        # Consensus is a prioritization signal, never a substitute for a verified edge.
        stable=na==nb and 2<=na<=4 and min(ca,cb)>=.90 and iou>=.94 and r['reason']=='fragment'
        x.update(iou=round(iou,4),tiny_parts=na,hq_parts=nb,min_coverage=min(ca,cb),
                 check='stable_parts' if stable else 'inspect_edge' if r['reason']=='missing_tip' else 'inspect_parts')
    except (OSError,ValueError,AssertionError) as exc:
        x.update(check='file_review',error=type(exc).__name__)
    return x

def run(f):
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    cv2.setNumThreads(1)
    meta=json.loads((f/'summary.json').read_text(encoding='utf8'))
    tr=(f/'train.jsonl').read_bytes()
    assert sha(tr)==meta['train']['sha256']
    pending=[r for line in tr.splitlines() if (r:=json.loads(line))['quality']=='rgb_only']
    assert all(x['mask'] is None for x in pending)
    say('compare saved masks only',len(pending))
    with ThreadPoolExecutor(max_workers=2) as exe:
        audit=[]
        for row in exe.map(check,pending):
            audit.append(row)
            if len(audit)%400==0:say('inspected',len(audit))
    counts=dict(Counter(r['check'] for r in audit))
    assert len(set(x['pid'] for x in audit))==len(pending)
    jsonlines(f/'mask_review.jsonl',audit)
    obj(f/'mask_audit.json',dict(as_of=stamp(),counts=counts,review_only=True,changed_masks=0))
    say('mask review only',counts)
if __name__=='__main__':
    assert re.fullmatch(r'\d{4}-\d\d-\d\dT\d{6}',sys.argv[1])
    run(RUN/'early_train'/sys.argv[1])
