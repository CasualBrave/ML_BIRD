"""Paired checks on previously processed originals. Never edit labels or store test crops."""
from common import RUN,say,obj,stamp
import time,psutil,numpy as np,json,statistics,itertools
from collections import defaultdict
REPORT=RUN/'yolo_paired_512.json'
def detect_equal(E,det,ims):
    if len(ims)==1:return [E.detect(det,ims[0],512,.30)]
    if len({im.shape for im in ims})!=1:raise ValueError('mixed letterbox')
    sources=[E.cv2.cvtColor(im,E.cv2.COLOR_RGB2BGR) for im in ims]
    results=det.predict(sources,classes=[14],conf=.30,iou=.60,imgsz=512,device='cuda',half=True,retina_masks=False,max_det=40,verbose=False,save=False)
    if len(results)!=len(ims):raise ValueError('unexpected count')
    return [(a.boxes.xyxy.int().cpu().tolist(),a.boxes.conf.float().cpu().tolist(),
        a.masks.xy if a.masks is not None else []) for a in results]
def run(E,det,ims,b):
    return [v for j in range(0,len(ims),b) for v in detect_equal(E,det,ims[j:j+b])]
def difference(a,b):
    boxes,scores,poly=a;bs,ss,ps=b
    if len(boxes)!=len(bs):return 'count'
    if boxes!=bs:return 'box'
    if scores!=ss:return 'score'
    if len(poly)!=len(ps) or any(not np.array_equal(x,y) for x,y in zip(poly,ps)):return 'polygon'
    return 'equal'
def cohort(c):
    # Two common orientations and several detection outcomes. Keep only four originals in RAM.
    for w,h in [(2048,1536),(1536,2048),(2048,1365)]:
        rows=c.execute("""select pid,path,sha,stage,detail from photo where stage in ('ready','review') and dl='ok'
            and w=? and h=? order by pid desc limit 100""",(w,h)).fetchall()
        buckets=defaultdict(list)
        for r in rows:
            d=json.loads(r['detail']);n=len(d.get('boxes',[]))
            k='none' if n==0 else 'multi' if n>1 else r['stage']
            buckets[k].append(r)
        picked=[]
        for key in ['none','multi','review','ready','multi','review','ready','ready']:
            if buckets[key]:picked.append(buckets[key].pop())
        if len(picked)<8:picked.extend(x for vs in buckets.values() for x in vs)
        if len(picked)<8:raise ValueError('not enough examples')
        yield picked[:4];yield picked[4:8]
def paired(E,det,c):
    t0=time.monotonic();dur={i:[] for i in (1,2,4)};ids=[];diff={i:[] for i in dur}
    orders=list(itertools.permutations([1,2,4]));counts=[]
    for j,rows in enumerate(cohort(c)):
        E.ensure_resources()
        if (RUN/'STOP_tiny').exists() or psutil.virtual_memory().available<1250*2**20 or time.monotonic()-t0>50:break
        ims=[E.load_rgb(r)[1] for r in rows]
        assert len(set(im.shape for im in ims))==1
        if j%2==0:
            for b in (1,2,4):
                E.ensure_resources();run(E,det,ims[:b],b);E.torch.cuda.synchronize()
        ids.extend(r['pid'] for r in rows)
        results={}
        for order in (orders[j],orders[j][::-1]):
            for b in order:
                E.ensure_resources()
                E.torch.cuda.synchronize();t=time.perf_counter()
                pred=run(E,det,ims,b);E.torch.cuda.synchronize()
                dur[b].append((time.perf_counter()-t)*250)
                results[b]=pred
            for b in dur:diff[b].extend(difference(a,x) for a,x in zip(results[1],results[b]))
        counts.extend(len(a[0]) for a in results[1])
        del ims,results,pred
        say('YOLO paired progress',len(ids))
    from collections import Counter
    means={b:round(statistics.mean(ds),2) for b,ds in dur.items() if ds}
    can=[b for b in (2,4) if len(ids)==24 and len(diff[b])==48 and set(diff[b])=={'equal'}
         and means[b]<.9*means[1] and sum(x<y for x,y in zip(dur[b],dur[1]))>=8]
    recommended=min(can,key=means.get) if can else 1
    data=dict(finished=stamp(),ids=ids,n=len(ids),mean_ms=means,rounds=2,counts=counts,comparison={b:dict(Counter(v)) for b,v in diff.items()},ms_per_group_per_image=dur,
            seconds=round(time.monotonic()-t0,2),recommended=recommended)
    obj(REPORT,data);say('YOLO test',means,data['comparison'],recommended)
    return recommended
MIN_CONF=.61
def once(E,det,c,sam):
    global MIN_CONF
    import sys
    try:
        from yolo_impact import OUT,evaluate
        data=json.loads(OUT.read_text('utf8')) if OUT.exists() else evaluate(E,sys.modules[__name__],det,sam,c)
        if data['batch']==4 and data['min_conf'] in (.61,.75,.85,.90):
            MIN_CONF=data['min_conf']
            say('YOLO guarded batch',4,'min_conf',MIN_CONF)
            return 4
    except Exception as e:
        import traceback
        traceback.print_exc()
        say('YOLO audit skipped',type(e).__name__,str(e)[:140])
        E.torch.cuda.empty_cache()
    return 1

def first_pass(E,det,loaded,b):
    # Retain exact row order, including decode errors and singleton sizes.
    from yolo_impact import eligible
    groups=defaultdict(list);output=[None]*len(loaded)
    for j,x in enumerate(loaded):
        if not isinstance(x,Exception):groups[x[1].shape].append(j)
    for ids in groups.values():
        while len(ids)>=b:
            ix=ids[:b];del ids[:b]
            pred=detect_equal(E,det,[loaded[j][1] for j in ix])
            for j,v in zip(ix,pred):
                if eligible(v,loaded[j][1].shape,MIN_CONF):output[j]=v
    return output
def ordered(rows,b):
    if b not in (2,4):return rows
    groups=defaultdict(list)
    for row in rows:groups[row['w'],row['h']].append(row)
    full=[];extra=[]
    for group in groups.values():
        count=len(group)//b*b
        full.extend(group[:count]);extra.extend(group[count:])
    return full+extra
