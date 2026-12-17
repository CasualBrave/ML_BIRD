"""Paired, per-image latency and visual audit on the existing pilot only. No network."""
from fetch import BASE, save
from pathlib import Path
import os, sys, json, time, hashlib, statistics, contextlib
from PIL import Image, ImageOps
import numpy as np
from time import perf_counter as clock
B=BASE/'bench'
# Same manually checked original-pixel XYXY boxes for all prompted models.
BOXES={
605625071:[431,535,480,606],605625081:[470,577,757,766],
605317518:[95,472,481,1764],605236040:[197,796,561,1230],
604793150:[324,252,1338,877],606423111:[809,482,1151,959],
606423128:[892,470,1256,866],604708151:[1096,330,1415,684],
605274588:[483,940,765,1570],605288046:[490,157,1019,672],
609219990:[477,327,1985,1323],609219992:[669,306,1530,1425],
605022312:[1514,827,1825,1156],605317036:[472,872,827,1481],
605267030:[625,976,1109,1448]}
# Boxes for all other visible birds, checked visually on the full photo.
OTHERS={
605625071:[[0,620,38,681],[638,607,718,732]],
605625081:[[0,500,139,613],[204,513,272,601],[129,604,243,715],[42,704,159,830],[290,663,428,770],[385,776,508,904],[468,765,595,890],[234,879,316,965],[815,726,899,813],[1000,481,1088,575]],
605022312:[[178,126,331,388],[581,426,780,604]],
605267030:[[531,512,774,1008]]}
def square(w,h,target,others,minimum=320):
    # Try full short side first, then reduce only for a multi-bird source.
    x,y,u,v=target
    limit=min(w,h)
    if max(u-x,v-y)>limit:return None
    guard=8 if others else 0
    for side in range(limit, max(minimum,u-x+guard*2,v-y+guard*2)-1,-1):
        xmin,xmax=max(0,u+guard-side),min(w-side,x-guard)
        ymin,ymax=max(0,v+guard-side),min(h-side,y-guard)
        if xmin>xmax or ymin>ymax: continue
        cx,cy=(x+u-side)/2,(y+v-side)/2
        clamp=lambda t,lo,hi: int(max(lo,min(hi,round(t))))
        xs={xmin,xmax,clamp(cx,xmin,xmax)}
        ys={ymin,ymax,clamp(cy,ymin,ymax)}
        for a,b,c,d in others:
            xs.update([c+guard,a-guard-side])
            ys.update([d+guard,b-guard-side])
        choices=[]
        for l in xs:
            for t in ys:
                if not(xmin<=l<=xmax and ymin<=t<=ymax):continue
                if any(l<c+guard and l+side>a-guard and t<d+guard and t+side>b-guard for a,b,c,d in others):continue
                choices.append(((l-cx)**2+(t-cy)**2,l,t))
        if choices:
            _,l,t=min(choices)
            return [l,t,l+side,t+side]
        if not others:break
    return None

def setup(mode,device):
    os.environ.update(YOLO_CONFIG_DIR=str(BASE),YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',MPLCONFIGDIR=str(BASE/'mpl'),TORCH_HOME=str(BASE/'torch'),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',HF_HUB_OFFLINE='1')
    sys.path[:0]=[str(x) for x in [B/'gpu' if device=='cuda' else BASE/'packages',B/'deps',B/mode,BASE/'packages']]
    os.chdir(B)

def images():
    items=json.loads((BASE/'download.json').read_text(encoding='utf8'))
    assert len(items)==len(BOXES)==15 and {r['photo'] for r in items}==set(BOXES)
    for r in items:
        path=BASE/r['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
        im=ImageOps.exif_transpose(Image.open(path)).convert('RGB')
        yield r['photo'],np.array(im)

def main(mode,device,job):
    assert mode in ('hq','tiny','yolo','rcnn') and device in ('cuda','cpu')
    assert job in ('box','roi','auto')
    setup(mode,device)
    import torch,cv2
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    cuda=device=='cuda'
    if cuda:
        assert torch.cuda.is_available()
        torch.cuda.set_per_process_memory_fraction(.30)
        torch.cuda.reset_peak_memory_stats()
    where=torch.cuda.get_device_name() if cuda else 'CPU 4 threads'
    print('device',where,torch.__version__,flush=True)
    folder=B/('repeat_'+mode+'_'+device+'_'+job)
    folder.mkdir(exist_ok=True)
    imgs=list(images())
    def sync():
        if cuda:torch.cuda.synchronize()
    if mode in ('hq','tiny'):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        ckpt,cfg,hexd=('sam2.1_hq_hiera_large.pt','sam2.1_hq_hiera_l.yaml','03b8be4b4f282c3d7365715a033918d9ac67cbc597660ccc274448aa1c8cdb05') if mode=='hq' else ('sam2.1_hiera_tiny.pt','sam2.1_hiera_t.yaml','7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69')
        assert hashlib.file_digest(open(B/ckpt,'rb'),'sha256').hexdigest()==hexd
        sync();start=clock()
        net=build_sam2('configs/sam2.1/'+cfg,str(B/ckpt),device=device)
        predictor=SAM2ImagePredictor(net)
    elif mode=='yolo':
        from ultralytics import YOLO
        assert hashlib.sha256((BASE/'yolo11s-seg.pt').read_bytes()).hexdigest()=='1caa81c0195412efa411b632bcfb8c184939dddb6ae41f6a80c41b211ff257c3'
        sync();start=clock()
        net=YOLO(str(BASE/'yolo11s-seg.pt'))
        net.to(device)
    else:
        from torchvision.models.detection import maskrcnn_resnet50_fpn
        f=BASE/'maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth'
        assert hashlib.file_digest(open(f,'rb'),'sha256').hexdigest().startswith('bf2d0c1e')
        sync();start=clock()
        net=maskrcnn_resnet50_fpn(weights=None,weights_backbone=None,min_size=600,max_size=900,box_score_thresh=.45)
        net.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
        net.eval().to(device)
    sync();loading=clock()-start
    print('load',round(loading,3),flush=True)
    records=[]
    def predict(pid,im):
        h,w=im.shape[:2]
        target=BOXES[pid]
        if mode=='yolo':
            pred=net.predict(im[:,:,::-1].copy(),classes=[14],conf=.35,iou=.60,imgsz=512,device=device,half=cuda,retina_masks=True,max_det=12,verbose=False,save=False)[0]
            boxes=pred.boxes.xyxy.int().cpu().tolist()
            scores=pred.boxes.conf.float().cpu().tolist()
            masks=pred.masks.data.byte().cpu().numpy() if pred.masks is not None else []
        elif mode=='rcnn':
            pred=net([torch.from_numpy(im).permute(2,0,1).to(device).float()/255.])[0]
            ids=torch.where((pred['labels']==16)&(pred['scores']>=.45))[0]
            boxes=pred['boxes'][ids].int().cpu().tolist();scores=pred['scores'][ids].cpu().tolist()
            masks=(pred['masks'][ids,0]>=.5).byte().cpu().numpy()
        else:
            x,y,u,v=target
            l,t,r,b=0,0,w,h
            if job=='roi':
                pad=max(60,round(max(u-x,v-y)*.45))
                l,t,r,b=max(0,x-pad),max(0,y-pad),min(w,u+pad),min(h,v+pad)
            predictor.set_image(np.ascontiguousarray(im[t:b,l:r]))
            mask,score,_=predictor.predict(box=np.asarray([x-l,y-t,u-l,v-t],dtype='float32'),multimask_output=False)
            result=np.zeros((h,w),np.uint8);result[t:b,l:r]=mask[0]>0
            return result,dict(box=target,view=[l,t,r,b],score=float(score[0]))
        info=dict(boxes=boxes,scores=scores)
        if not boxes or not len(masks):return None,info
        # For visual comparison only: which detected box most overlaps the audited target?
        def overlap(q):
            a,b,c,d=q; x,y,u,v=target
            intr=max(0,min(c,u)-max(x,a))*max(0,min(d,v)-max(y,b))
            return intr/max(1, (u-x)*(v-y)+(c-a)*(d-b)-intr)
        j=max(range(len(boxes)),key=lambda i:overlap(boxes[i]))
        info.update(best_iou=overlap(boxes[j]),index=j)
        return (masks[j] if info['best_iou']>.1 else None),info
    with torch.inference_mode(),(torch.autocast('cuda',dtype=torch.bfloat16) if cuda and mode in ('hq','tiny') else contextlib.nullcontext()):
        sync();start=clock();predict(*imgs[9]);sync();warmup=clock()-start
        # A full warm pass accounts for per-aspect CUDA kernels. Keep it separate.
        start=clock()
        for pid,im in imgs:
            predict(pid,im)
        sync();first_pass=clock()-start
        for pid,im in imgs:
            sync();start=clock();mask,info=predict(pid,im);sync();dt=clock()-start
            if mask is not None and mask.any():
                m=Image.fromarray(mask*255);m.save(folder/f'{pid}.png',compress_level=2)
                info['area']=float(mask.mean());info['bbox']=m.getbbox()
            records.append(dict(pid=pid,seconds=dt,**info))
            print(pid,round(dt,3),info.get('bbox'),flush=True)
    lat=[r['seconds'] for r in records]
    stats=dict(model=mode,device=where,job=job,torch=torch.__version__,load=loading,warmup=warmup,first_pass=first_pass,count=len(lat),mean=statistics.mean(lat),median=statistics.median(lat),p90=float(np.percentile(lat,90)),allocated_mib=torch.cuda.max_memory_allocated()/2**20 if cuda else None,reserved_mib=torch.cuda.max_memory_reserved()/2**20 if cuda else None)
    save(folder/'results.json',dict(stats=stats,rows=records))
    print(stats,flush=True)
if __name__=='__main__':main(*sys.argv[1:])
