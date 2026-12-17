"""Evaluate downstream consequences on fixed, already downloaded photos. No production writes."""
from common import RUN,say,obj,stamp
from batching import segment_many
import json,time,types,psutil,statistics
from collections import Counter
import numpy as np
REPORT=RUN/'yolo_paired_512.json'
OUT=RUN/'yolo_impact_512.json'
def eligible(det,shape,min_conf=.61):
    # This only selects the inference mode. Always run the existing checks afterwards.
    boxes,scores,polys=det
    if len(boxes)!=1 or len(scores)!=1 or scores[0]<min_conf:return False
    h,w=shape[:2];x,y,u,v=boxes[0]
    return (u-x)*(v-y)>.0075*w*h and min(u-x,v-y)>=64 and min(x,y,w-u,h-v)>2
def shadow_finish(E):
    # Bind private globals, so even a concurrent real crop cannot be redirected.
    ns=dict(E.__dict__)
    ns['saveimg']=lambda path,im:None
    ns['out']=lambda *args:None
    ns['_finish']=types.FunctionType(E._finish.__code__,ns)
    return types.FunctionType(E.finish.__code__,ns)
def pipeline(E,det,sam,rows,images,first,finish):
    tasks=[E.run_gpu(r,'tiny',det,sam,x,collect=True,first=q) for r,x,q in zip(rows,images,first)]
    E.ensure_resources()
    results=iter(segment_many(E,sam,[(a[4],a[5]) for a in tasks if len(a)==7]))
    outputs=[]
    for a in tasks:
        if len(a)==4:outputs.append((a,None));continue
        mask,s=next(results)
        outputs.append((finish(*a[:4],mask,s,a[6])[:4],mask))
    return outputs
def delta(a,b):
    return max([abs(x-y) for x,y in zip(a,b)]+[0])
def compare(E,r,shape,a,b,va,vb):
    (sa,ga,na,ca),ma=va;(sb,gb,nb,cb),mb=vb
    ba,pa,_=a;bb,pb,_=b
    matched=len(ba)==len(bb)
    raw_shift=max([delta(x,y) for x,y in zip(ba,bb)]+[0]) if matched else None
    wa=ca.get('window');wb=cb.get('window')
    box_a=ca['boxes'][ca['target']] if 'target' in ca else None
    box_b=cb['boxes'][cb['target']] if 'target' in cb else None
    overlap=None;shift=None;miou=None
    if box_a and box_b:
        inter=E.intersection(box_a,box_b)
        overlap=round(inter/max(1,E.area(box_a)+E.area(box_b)-inter),6);shift=delta(box_a,box_b)
        miou=round(E.iou(ma,mb),6) if ma.any() or mb.any() else 1.
    return dict(pid=r['pid'],w=shape[1],h=shape[0],count=[len(ba),len(bb)],raw_shift=raw_shift,
              score_delta=round(delta(pa,pb),7) if matched else None,conf=pb[0] if pb else 0,
              eligible=eligible(b,shape),target_iou=overlap,shift=shift,mask_iou=miou,
              retry_size=[ca['det_size'],cb['det_size']],stage=[sa,sb],grade=[ga,gb],reason=[na,nb],
              crop=[bool(wa),bool(wb)],crop_shift=delta(wa,wb) if wa and wb else None)
def summary(rows):
    def values(key):return [r[key] for r in rows if r[key] is not None]
    def changes(key):return sum(r[key][0]!=r[key][1] for r in rows)
    return dict(n=len(rows),count_changes=changes('count'),raw_box_changes=sum(x>0 for x in values('raw_shift')),
        raw_max=max(values('raw_shift'),default=None),score_max=max(values('score_delta'),default=None),
        target_n=len(values('shift')),target_changed=sum(x>0 for x in values('shift')),target_max=max(values('shift'),default=None),
        min_target_iou=min(values('target_iou'),default=None),min_mask_iou=min(values('mask_iou'),default=None),
        identical_masks=sum(x==1 for x in values('mask_iou')),mean_mask_iou=round(statistics.mean(values('mask_iou')),6) if values('mask_iou') else None,
        stage_changes=changes('stage'),grade_changes=changes('grade'),reason_changes=changes('reason'),
        crop_both=len(values('crop_shift')),crop_changes=changes('crop'),crop_max=max(values('crop_shift'),default=None),
        crop_moved=sum(x>0 for x in values('crop_shift')),stage_pairs=dict(Counter('/'.join(r['stage']) for r in rows)))
def acceptable(r):
    if not r['eligible']:return False
    if any(r[key][0]!=r[key][1] for key in ('stage','grade','crop','count','retry_size')):return False
    if (r['target_iou'] or 0)<.95 or (r['crop_shift'] or 0)>4:return False
    if r['stage'][0]=='ready' and (r['mask_iou'] or 0)<.97:return False
    return True
def evaluate(E,Y,det,sam,c):
    start=time.monotonic()
    baseline=json.loads(REPORT.read_text('utf8'))
    ids=baseline['ids'];assert len(set(ids))==len(ids)==24
    groups=[ids[j:j+4] for j in range(0,24,4)]
    for w,h in [(2048,1536),(1536,2048),(2048,1365)]:
        more=[r[0] for r in c.execute("""select pid from photo where stage in ('ready','review') and w=? and h=? and dl='ok'
                        order by pid desc limit 40""",(w,h)) if r[0] not in ids]
        if len(more)>=8:groups.extend([more[:4],more[4:8]])
    finish=shadow_finish(E);measured=[]
    for i,part in enumerate(groups):
        E.ensure_resources()
        if (RUN/'STOP_tiny').exists():raise RuntimeError('handoff')
        if i>=6 and (time.monotonic()-start>60 or psutil.virtual_memory().available<1300*2**20):break
        rows=[c.execute('select pid,path,sha from photo where pid=?',(p,)).fetchone() for p in part]
        images=[E.load_rgb(r) for r in rows]
        ims=[a[1] for a in images]
        assert len(set(im.shape for im in ims))==1
        one=Y.run(E,det,ims,1);many=Y.run(E,det,ims,4)
        E.ensure_resources()
        va=pipeline(E,det,sam,rows,images,one,finish)
        E.ensure_resources()
        vb=pipeline(E,det,sam,rows,images,many,finish)
        for k,r in enumerate(rows):
            measured.append(compare(E,r,ims[k].shape,one[k],many[k],va[k],vb[k]))
        del va,vb,ims,images,one,many
        if i%3==2:say('YOLO impact',len(measured))
    chosen=None
    for threshold in (.61,.75,.85,.90):
        use=[r for r in measured if r['eligible'] and r['conf']>=threshold]
        if len(use)>=8 and all(acceptable(r) for r in use):
            chosen=threshold;break
    active=[r for r in measured if chosen and r['eligible'] and r['conf']>=chosen]
    data=dict(finished=stamp(),seconds=round(time.monotonic()-start,1),same_24=summary(measured[:24]),
           extra=summary(measured[24:]),total=summary(measured),active=summary(active),
           min_conf=chosen,batch=4 if chosen and baseline['mean_ms']['4']<baseline['mean_ms']['1'] else 1,details=measured)
    obj(OUT,data);say('YOLO audit complete',data['total'],data['min_conf'])
    return data
