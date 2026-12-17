"""Shared SAM 2.1 Tiny batched image encoder, one XYXY box per image."""
import numpy as np
def segment_many(engine,sam,pairs):
    if len(pairs)==1:return [engine.segment(sam,pairs[0][0],pairs[0][1],False)]
    if not pairs:return []
    regions=[];prompts=[];placements=[]
    for im,(x,y,u,v) in pairs:
        h,w=im.shape[:2]
        pad=max(60,round(max(u-x,v-y)*.45))
        l,t,r,b=max(0,x-pad),max(0,y-pad),min(w,u+pad),min(h,v+pad)
        regions.append(im[t:b,l:r].copy(order='C'))
        prompts.append(np.asarray([x-l,y-t,u-l,v-t],dtype='float32'))
        placements.append((l,t,r,b,w,h))
    torch=engine.torch
    with torch.autocast('cuda',dtype=torch.bfloat16):
        sam.set_image_batch(regions)
        masks,scores,_=sam.predict_batch(box_batch=prompts,multimask_output=False)
    assert len(masks)==len(pairs)==len(scores)
    res=[]
    for (l,t,r,b,w,h),mask,score in zip(placements,masks,scores):
        m=np.zeros((h,w),dtype=np.uint8);m[t:b,l:r]=mask[0]>0
        res.append((m,float(score[0])))
    return res
