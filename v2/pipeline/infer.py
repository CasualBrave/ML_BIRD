"""V2 inference. One durable queue per model to isolate the two upstream sam2 packages."""
from common import *
from batching import segment_many
from pool_policy import prepare_queue,next_rows
from trial_focus import hq_filter
import io,traceback,psutil,concurrent.futures as cf
sys.path.insert(0,str(PROJ/'v2_pilot'))
from benchmark15 import setup,B
from PIL import Image,ImageOps
import numpy as np
def square(w,h,target,others,minimum=320):
    # Any feasible square can be shrunk around the padded target. Find the maximum side by bisection.
    x,y,u,v=target
    guard=8 if others else 0
    lower=max(minimum,u-x+2*guard,v-y+2*guard)
    upper=min(w,h)
    if lower>upper:return None
    def fit(side):
        xmin,xmax=max(0,u+guard-side),min(w-side,x-guard)
        ymin,ymax=max(0,v+guard-side),min(h-side,y-guard)
        if xmin>xmax or ymin>ymax:return None
        cx,cy=(x+u-side)/2,(y+v-side)/2
        xs={xmin,xmax,max(xmin,min(xmax,round(cx)))}
        ys={ymin,ymax,max(ymin,min(ymax,round(cy)))}
        for a,b,c,d in others:
            xs.update([c+guard,a-guard-side]);ys.update([d+guard,b-guard-side])
        X=[a for a in xs if xmin<=a<=xmax];Y=[b for b in ys if ymin<=b<=ymax]
        best=None
        for l in X:
            for t in Y:
                if any(l<c+guard and l+side>a-guard and t<d+guard and t+side>b-guard for a,b,c,d in others):continue
                item=((l-cx)**2+(t-cy)**2,l,t)
                if best is None or item<best:best=item
        if best is None:return None
        _,l,t=best
        return [l,t,l+side,t+side]
    result=fit(upper)
    if result or not others:return result
    if any(x-guard<c+guard and u+guard>a-guard and y-guard<d+guard and v+guard>b-guard for a,b,c,d in others):return None
    upper-=1
    while lower<=upper:
        mid=(lower+upper)//2
        q=fit(mid)
        if q is not None:result=q;lower=mid+1
        else:upper=mid-1
    return result
def saveimg(path,im):
    # Lossless PNG, CPU coding. Use RLE on monochrome masks.
    src=np.asarray(im)
    if im.mode=='RGB':
        src=cv2.cvtColor(src,cv2.COLOR_RGB2BGR)
        settings=[cv2.IMWRITE_PNG_COMPRESSION,1]
    else:
        settings=[cv2.IMWRITE_PNG_COMPRESSION,1,cv2.IMWRITE_PNG_STRATEGY,cv2.IMWRITE_PNG_STRATEGY_RLE]
    ok,blob=cv2.imencode('.png',src,settings)
    if not ok:raise OSError('PNG encode failed')
    atomic(path,blob.tobytes())
def loadnet(mode):
    setup(mode,'cuda')
    global torch,cv2
    import torch,cv2
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.32)
    torch.set_num_threads(3);cv2.setNumThreads(1)
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    ckpt,cfg,digest=('sam2.1_hq_hiera_large.pt','sam2.1_hq_hiera_l.yaml','03b8be4b4f282c3d7365715a033918d9ac67cbc597660ccc274448aa1c8cdb05') if mode=='hq' else ('sam2.1_hiera_tiny.pt','sam2.1_hiera_t.yaml','7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69')
    with open(B/ckpt,'rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==digest
    sam=SAM2ImagePredictor(build_sam2('configs/sam2.1/'+cfg,str(B/ckpt),device='cuda'))
    det=None
    if mode=='tiny':
        from ultralytics import YOLO
        y=PILOT/'yolo11s-seg.pt'
        assert sha(y.read_bytes())=='1caa81c0195412efa411b632bcfb8c184939dddb6ae41f6a80c41b211ff257c3'
        det=YOLO(str(y));det.to('cuda')
    say('Model ready',mode,torch.cuda.get_device_name(),torch.__version__)
    return det,sam
def detect(net,im,size,conf):
    # Decode only the bird class. Rescale polygons to the input, avoiding one full-resolution GPU mask per bird.
    pred=net.predict(cv2.cvtColor(im,cv2.COLOR_RGB2BGR),classes=[14],conf=conf,iou=.60,imgsz=size,device='cuda',half=True,retina_masks=False,max_det=40,verbose=False,save=False)[0]
    box=pred.boxes.xyxy.int().cpu().tolist()
    scores=pred.boxes.conf.float().cpu().tolist()
    poly=pred.masks.xy if pred.masks is not None else []
    return box,scores,poly
def intersection(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def iou(a,b):
    return float(np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b)))
def segment(sam,im,box,hq):
    h,w=im.shape[:2];x,y,u,v=box
    pad=max(60,round(max(u-x,v-y)*(.65 if hq else .45)))
    l,t,r,b=max(0,x-pad),max(0,y-pad),min(w,u+pad),min(h,v+pad)
    crop=im[t:b,l:r].copy(order='C')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        sam.set_image(crop)
        mask,score,_=sam.predict(box=np.asarray([x-l,y-t,u-l,v-t],dtype='float32'),multimask_output=False)
    m=np.zeros((h,w),dtype=np.uint8);m[t:b,l:r]=mask[0]>0
    return m,float(score[0])
def area(bb):return (bb[2]-bb[0])*(bb[3]-bb[1])
def load_rgb(r):
    data=(ROOT/r['path']).read_bytes()
    if sha(data)!=r['sha']:raise ValueError('source checksum')
    with Image.open(io.BytesIO(data)) as original:
        rgb=ImageOps.exif_transpose(original)
        if rgb.mode!='RGB':rgb=rgb.convert('RGB')
    return rgb,np.asarray(rgb)
def run_gpu(r,mode,det,sam,loaded,collect=False,first=None):
    pid=r['pid'];hq=mode=='hq'
    rgb,im=loaded;w,h=rgb.size;polys=None
    if not hq:
        boxes,scores,polys=first if first is not None else detect(det,im,512,.30)
        size=512
        if not boxes or max(scores)<.6 or max(map(area,boxes))<.007*w*h:
            more,conf,morepolys=detect(det,im,1024,.22)
            if more:
                boxes,scores,polys=more,conf,morepolys;size=1024
        d={'boxes':boxes,'scores':scores,'det_size':size,'yolo_batch':4 if first is not None else 1}
        if not boxes:return 'review',None,'no_detection',d
        # A proposal for review only when there is more than one bird.
        k=max(range(len(boxes)),key=lambda k:(scores[k]*area(boxes[k])**.5))
        d['target']=k
    else:
        d=json.loads(r['detail']);boxes=d['boxes'];scores=d['scores'];k=d['target']
    box=boxes[k];others=[b for j,b in enumerate(boxes) if j!=k]
    if collect and not hq:return pid,mode,d,rgb,im,box,polys
    m,score=segment(sam,im,box,hq)
    return pid,mode,d,rgb,m,score,polys
def defer_reason(d):
    # Both rules require review even if HQ improves the mask.
    if len(d['boxes'])>1:return 'deferred_multi'
    if d['scores'][d['target']]<.55:return 'deferred_low'
    return None
def finish(pid,mode,d,rgb,m,score,polys):
    if mode=='hq' and 'hq_deferred' in d:
        d['hq_rechecked']=d.pop('hq_deferred')
    val=_finish(pid,mode,d,rgb,m,score,polys)
    if mode=='tiny' and val[0]=='hq':
        why=defer_reason(d)
        if why:
            d['model']='tiny'
            d['hq_deferred']={'reason':why,'original_reason':val[2],'from':'sam2.1_tiny'}
            return 'review',None,why,d
    return val
def _finish(pid,mode,d,rgb,m,score,polys):
    hq=mode=='hq';w,h=rgb.size
    k=d['target'];boxes=d['boxes'];scores=d['scores'];box=boxes[k];others=[b for j,b in enumerate(boxes) if j!=k]
    mask=Image.fromarray(m*255)
    saveimg(out(pid,'mask_'+mode),mask)
    bbox=mask.getbbox()
    info={'score':round(score,4),'bbox':bbox};d[mode]=info
    if not bbox:return ('review' if hq else 'hq'),None,'empty_mask',d
    if hq:
        with Image.open(out(pid,'mask_tiny')) as prev:baseline=(np.asarray(prev)>0)
    else:
        baseline=np.zeros_like(m)
        if k<len(polys) and len(polys[k])>=3:cv2.fillPoly(baseline,[np.int32(polys[k])],1)
    agreement=round(iou(m,baseline),4)
    info['iou_previous']=agreement
    info['coverage']=round(intersection(box,bbox)/max(1,area(box)),4)
    info['area']=round(float(m.mean()),7)
    x,y,u,v=bbox
    touches=min(x,y,w-u,h-v)<=1
    # The mask is identically zero outside its bounding rectangle. The
    # foreground component areas are unchanged; avoid labeling the whole photo.
    _,labels,stats,_=cv2.connectedComponentsWithStats(m[y:v,x:u],connectivity=8)
    del labels
    components=sorted([int(z) for z in stats[1:,4]],reverse=True)
    info['pieces']=len(components)
    frag=sum(components[1:])/max(sum(components),1)
    info['fragment']=round(frag,5)
    issues=[]
    if score<.82:issues.append('prediction')
    if agreement<(.82 if hq else .72):issues.append('disagree')
    if info['coverage']<.78:issues.append('extent')
    shortfall=max((x-box[0])/max(1,box[2]-box[0]),(box[2]-u)/max(1,box[2]-box[0]),(y-box[1])/max(1,box[3]-box[1]),(box[3]-v)/max(1,box[3]-box[1]))
    info['shortfall']=round(shortfall,4)
    if shortfall>.08:issues.append('missing_tip')
    if touches:issues.append('frame_edge')
    if frag>.012 or len(components)>12:issues.append('fragment')
    if scores[k]<.55:issues.append('det_conf')
    if info['area']<.001:issues.append('small')
    info['flags']=issues
    if not hq and issues:return 'hq',None,'+'.join(issues),d
    # Enclose detected bounds as well as the mask so an uncertain tip is not cut off.
    safe=[min(box[0],x),min(box[1],y),max(box[2],u),max(box[3],v)]
    win=square(w,h,safe,others,minimum=min(320,w,h))
    if win is None:
        if not hq:return 'hq',None,'check_crop',d
        if others:return 'review',None,'multi_overlap',d
        if max(u-x,v-y)>min(w,h) and not touches:
            return 'outpaint',None,'oversize_review',d
        return 'review',None,'uncertain_crop',d
    l,t,rgt,bot=win
    assert rgt-l==bot-t and 0<=l<rgt<=w and 0<=t<bot<=h
    assert l<=x and t<=y and rgt>=u and bot>=v  # contains the full nonzero mask
    assert not any(intersection(win,bb)>0 for bb in others)
    frame=rgb.crop(win).resize((512,512),Image.Resampling.LANCZOS)
    cut=mask.crop(win).resize((512,512),Image.Resampling.NEAREST)
    bit=np.asarray(cut)>0
    d.update(window=win,source_side=rgt-l,before=info['area'],after=round(float(bit.mean()),7),model=mode)
    if not bit.any():return 'review',None,'lost_after_resize',d
    gray=cv2.cvtColor(np.asarray(frame),cv2.COLOR_RGB2GRAY)
    inside=cv2.erode(bit.astype('uint8'),np.ones((5,5),np.uint8))>0
    sharp=float(cv2.Laplacian(gray,cv2.CV_32F)[inside].var()) if inside.sum()>16 else 0
    d['sharp']=round(sharp,3)
    saveimg(out(pid,'crops512'),frame);saveimg(out(pid,'masks512'),cut)
    grade='C' if sharp<30 or d['after']<.012 or rgt-l<450 else ('B' if others or d['after']<.05 or sharp<80 else 'A')
    if others:
        val=('review',grade,'multi_species_check',d)
        return val if hq else val+(frame,)
    if issues:return 'review',grade,'+'.join(issues),d
    if sharp<12 or d['after']<.004 or min(u-x,v-y)<32:return 'review',grade,'detail_low',d
    return 'ready',grade,'auto_pass',d

def ensure_resources():
    while (RUN/'PAUSE').exists() or (RUN/'GPU_HOLD').exists():time.sleep(.6)
    waitspace()
    if psutil.virtual_memory().available<900*2**20:time.sleep(.4)
def batch_capacity(rows,free):
    # Keep the old 24 MP ceiling. With <1500 MiB available, admit a small
    # batch only if the estimate leaves 1 GiB plus 64 MiB staging headroom.
    if len(rows)<=1:return len(rows)
    sizes=[(r['w'] or 0)*(r['h'] or 0) for r in rows]
    pixels=sum(sizes)
    if min(sizes)<=0 or pixels>24_000_000:return 1
    if free>=1500*2**20:return len(rows)
    budget=max(1344*2**20,1088*2**20+24*pixels)
    return len(rows) if free>=budget else 1

def main(mode,limit=0):
    assert mode in ('tiny','hq')
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    with lock(mode):
        c=db();init(c)
        want='hq' if mode=='hq' else 'todo'
        if mode=='tiny' and not limit:prepare_queue(c)
        det,sam=loadnet(mode)
        start=last=time.monotonic();count=failed=consecutive=0
        from collections import deque
        yolo_n=1;checked=False
        def catch(r,e):
            nonlocal failed,consecutive
            traceback.print_exception(type(e),e,e.__traceback__)
            torch.cuda.empty_cache();failed+=1;consecutive+=1
            if consecutive>=3:raise e
            return 'error',None,mode+'_'+type(e).__name__,json.loads(r['detail'] or '{}')
        def commit(r,fut):
            nonlocal count,last,consecutive
            try:
                val=fut.result()
                if len(val)==5:
                    stage,grade,note,d,frame=val
                    ensure_resources()
                    other_boxes,_,_=detect(det,np.asarray(frame),512,.22)
                    d['recheck_count']=len(other_boxes)
                else:stage,grade,note,d=val
                consecutive=0
            except Exception as e:stage,grade,note,d=catch(r,e)
            with c:
                cur=c.execute('update photo set stage=?,grade=?,note=?,detail=?,updated=? where pid=? and stage=? and dl=?',(stage,grade,note,json.dumps(d,separators=(',',':')),stamp(),r['pid'],want,'ok'))
                assert cur.rowcount==1
            count+=1;now=time.monotonic()
            if limit or count%100==0 or now-last>=18:
                last=now;msg=f'{count} processed {failed} errors {count/max(.01,last-start):.2f}/s peak {torch.cuda.max_memory_allocated()/2**20:.0f} MiB, pipelined'
                say(msg,r['pid'],stage,note);beat(c,mode,msg)
        with torch.inference_mode(),cf.ThreadPoolExecutor(max_workers=1,thread_name_prefix='read') as pre,cf.ThreadPoolExecutor(max_workers=1,thread_name_prefix='crop') as post:
            while True:
                if (RUN/('STOP_'+mode)).exists():return
                ensure_resources()
                n=min(48,limit-count) if limit else 48
                if n<=0:break
                if mode=='tiny' and not limit:
                    rows=next_rows(c,want,n)
                else:
                    cond=hq_filter(c) if mode=='hq' and not limit else ''
                    rows=c.execute("select * from photo where stage=? and dl='ok'"+cond+" order by pid limit ?",(want,n)).fetchall()
                if not rows:
                    if limit:break
                    if get(c,'tiny_done' if mode=='hq' else 'fetch_done'):
                        with c:put(c,mode+'_done',stamp())
                        break
                    if time.monotonic()-last>30:beat(c,mode,'waiting for next batch');last=time.monotonic()
                    time.sleep(1.5 if mode=='hq' else 2);continue
                if mode=='tiny' and not limit and not checked and (count>=48 or (RUN/'yolo_impact_512.json').exists()):
                    checked=True
                    if not get(c,'yolo_scalar'):
                        import yolo_batch as Y
                        yolo_n=Y.once(sys.modules[__name__],det,c,sam)
                        if yolo_n not in (1,2,4):yolo_n=1
                        say('YOLO active batch limit',yolo_n)
                if yolo_n>1:rows=Y.ordered(rows,yolo_n)
                pending=[];incoming=deque();submitted=0
                def fill_until(stop):
                    nonlocal submitted
                    while submitted<min(len(rows),stop):
                        incoming.append(pre.submit(load_rgb,rows[submitted]));submitted+=1
                fill_until(1)
                block_start=time.monotonic();wait_read=wait_post=det_t=sam_t=0.
                groups={};i=0;nsam=fast_yolo=0;compact=ram_single=size_single=0
                # Read manual override once per block.
                target=1 if mode=='hq' else int(get(c,'tiny_batch','4'))
                if target not in (1,4):target=1
                while i<len(rows):
                    if (RUN/('STOP_'+mode)).exists():break
                    ensure_resources()
                    n=min(target,len(rows)-i)
                    free=psutil.virtual_memory().available
                    if n>1:
                        candidate=rows[i:i+n]
                        n=batch_capacity(candidate,free)
                        if n==1:
                            if batch_capacity(candidate,1600*2**20)==1:size_single+=1
                            else:ram_single+=1
                        elif n==4 and free<1500*2**20:compact+=1
                    group=rows[i:i+n];items=[]
                    if yolo_n>1 and n>=yolo_n:
                        fill_until(i+n);decoded=[]
                        for row in group:
                            t=time.monotonic()
                            try:decoded.append(incoming.popleft().result())
                            except Exception as e:decoded.append(e)
                            wait_read+=time.monotonic()-t
                        i+=n
                        remaining=psutil.virtual_memory().available
                        prefetch=n if remaining>2000*2**20 else int(remaining>=1500*2**20)
                        fill_until(i+prefetch)
                        t=time.monotonic()
                        try:first=Y.first_pass(sys.modules[__name__],det,decoded,yolo_n)
                        except Exception as exc:
                            say('YOLO scalar fallback',type(exc).__name__);first=[None]*n;yolo_n=1
                            with c:put(c,'yolo_scalar','1')
                            torch.cuda.empty_cache()
                        fast_yolo+=sum(p is not None for p in first)
                        for row,x,pred in zip(group,decoded,first):
                            if isinstance(x,Exception):items.append(x);continue
                            try:items.append(run_gpu(row,mode,det,sam,x,collect=True,first=pred))
                            except Exception as e:items.append(e)
                        del x,pred,decoded,first
                        det_t+=time.monotonic()-t
                    else:
                        for row in group:
                            fill_until(i+1);current=incoming.popleft();i+=1
                            if free>=1500*2**20 or n==1:fill_until(i+1)
                            try:
                                t=time.monotonic();loaded=current.result();wait_read+=time.monotonic()-t
                                t=time.monotonic()
                                ans=run_gpu(row,mode,det,sam,loaded,collect=(mode=='tiny'))
                                det_t+=time.monotonic()-t
                                items.append(ans);del ans,loaded
                            except Exception as e:items.append(e)
                            finally:del current
                    good=[j for j,a in enumerate(items) if isinstance(a,tuple) and len(a)==7 and mode=='tiny']
                    if good:
                        ensure_resources();t=time.monotonic()
                        size=len(good);groups[size]=groups.get(size,0)+1;nsam+=size
                        pairs=[(items[j][4],items[j][5]) for j in good]
                        masks=None
                        try:
                            masks=segment_many(sys.modules[__name__],sam,pairs)
                            assert len(masks)==size
                        except Exception as exc:
                            masks=None;target=1
                            say('Batch fallback',size,type(exc).__name__)
                            if size>1:
                                with c:put(c,'tiny_batch','1')
                        if masks is None:
                            sam.reset_predictor();torch.cuda.empty_cache()
                            masks=[]
                            for im,box in pairs:
                                try:masks.append(segment(sam,im,box,False))
                                except Exception as e:masks.append(e)
                            del im
                        for j,seg in zip(good,masks):
                            if isinstance(seg,Exception):items[j]=seg
                            else:items[j]=(*items[j][:4],*seg,items[j][6])
                        del masks,pairs,seg
                        sam_t+=time.monotonic()-t
                    for row,result in zip(group,items):
                        if isinstance(result,Exception):
                            fut=cf.Future();fut.set_exception(result)
                        elif len(result)==4:
                            fut=cf.Future();fut.set_result(result)
                        else:fut=post.submit(finish,*result)
                        pending.append((row,fut))
                        if len(pending)>target:
                            t=time.monotonic();commit(*pending.pop(0));wait_post+=time.monotonic()-t
                    del items,result
                t=time.monotonic()
                for job in pending:commit(*job)
                wait_post+=time.monotonic()-t
                if i and mode=='tiny':
                    say('block',json.dumps(dict(n=i,reopened=sum(r['route']=='hold_group' for r in rows[:i]),batch=target,yolo=yolo_n,yolo_batched=fast_yolo,group_sizes=groups,compact4_groups=compact,ram_single=ram_single,size_single=size_single,seconds=round(time.monotonic()-block_start,3),
                         read_wait_ms=round(1000*wait_read/i,2),detect_ms=round(1000*det_t/i,2),
                         sam_n=nsam,sam_ms=round(1000*sam_t/max(nsam,1),2),commit_wait_ms=round(1000*wait_post/i,2))))
        beat(c,mode,f'finished pass {count}, errors {failed}')
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
