"""Find real backgrounds with a replicated decision flip and less negative F heat."""
import csv
import numpy as np
import torch
from torch.nn import functional as F
from scan_robust import ROOTS, MORE
from spatial_cases import RUN, OUT, METHODS, NAMES, CONFIG, Interventions, local_backbone,read_json
from find_blue_cases import measure_batch


def records():
    for root in ROOTS:
        with np.load(root/'scores.npz') as f:
            logits=f['logits']
            controls=f['controls']
            for j,i in enumerate(f['ids']):
                yield i,f['targets'][j],logits[j],controls[j],f['bg_ids'],f['seeds']
    with (MORE/'screen.csv').open(encoding='utf-8-sig') as stream:
        rows=list(csv.DictReader(stream))
    for row in rows:
        if row['result']=='verified':
            with np.load(MORE/(row['index']+'.npz')) as f:
                yield int(f['idx']),int(f['target']),f['logits'],f['controls'],f['bg_ids'],f['seeds']


def pairs():
    with np.load(ROOTS[0]/'scores.npz') as f:
        empty=f['empty']
        active=f['bg_ids']
    for i,y,z,c,ids,seeds in records():
        np.testing.assert_array_equal(ids,active)
        err=z.argmax(-1)!=y
        if err[1].any() or not (c[:,:,:1].argmax(-1)==y).all() or not (c[:,:,-1].argmax(-1)==y).all():
            continue
        for k in np.flatnonzero(err[0].all(0)&(empty[1].argmax(-1)!=y).all(0)):
            yield i,ids[k],y,err[0].sum(),seeds,z[:,:,k]


def get_models(seeds):
    heads=[torch.load(RUN/'heads/resnet50'/str(s)/(m+'.pt'),map_location='cpu',
                      weights_only=True) for s in seeds for m in METHODS]
    net=torch.nn.Sequential(*list(local_backbone('resnet50').children())[:-2]).eval()
    mean,std=[torch.tensor(CONFIG['input'][k])[None,:,None,None] for k in ('mean','std')]
    def encode(images):
        x=torch.tensor(images).permute(0,3,1,2).float()/255
        return net((x-mean)/std).double()
    return heads,encode


@torch.inference_mode()
def rank():
    torch.set_num_threads(4)
    d=Interventions(RUN)
    cases=list(pairs())
    heads,encode=get_models(cases[0][4])
    ranked=[]
    for start in range(0,len(cases),24):
        sub=cases[start:start+24]
        i,b,y,errs,seeds,ref=map(np.asarray,zip(*sub))
        mask=np.unpackbits(d.masks[i],axis=2).astype(bool)
        img=np.where(mask[...,None],d.images[i],d.real[b])
        h,p=measure_batch(encode(img),torch.tensor(y).long(),heads)
        matches=(p.numpy().reshape(-1,3,2)==ref.argmax(-1).transpose(0,2,1)).all((1,2))
        heat=F.interpolate(h,size=(256,256),mode='bilinear',align_corners=False)
        m=torch.tensor(mask[:,None])
        def avg(sel,v):
            return ((v*sel).sum((2,3))/sel.sum((2,3))).numpy().reshape(-1,3,2)
        blue=avg(~m,(-heat).relu())
        warm=avg(~m,heat.relu())
        fg=avg(m,heat.relu())
        absolute=blue+warm
        def drop(a):
            return 100*(1-a[:,:,1]/np.maximum(a[:,:,0],1e-12))
        raw=ref.transpose(0,2,1,3)
        strength=(blue[:,0,0]-blue[:,0,1])/np.abs(h.numpy()[:,:2]).max((1,2,3))
        for j in range(len(i)):
            r=dict(index=i[j],bank=b[j],bird=NAMES[y[j]],errors=errs[j],
                   verified=bool(matches[j]),mask_fraction=mask[j].mean(),visual=strength[j])
            for name,field in [('blue',blue),('absolute',absolute),('fg',fg),('relative',absolute/np.maximum(fg,1e-12))]:
                r.update({f'{name}{s+1}':v for s,v in enumerate(drop(field)[j])})
            r['min_blue']=min(drop(blue)[j])
            r['mean_blue']=drop(blue)[j].mean()
            r['max_erm_true']=torch.tensor(raw[j,:,0]).softmax(1)[:,y[j]].max().item()
            ranked.append(r)
    ranked.sort(key=lambda r:-r['min_blue'])
    with (MORE/'pairs.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(ranked[0]))
        w.writeheader()
        w.writerows(ranked)
    print('pairs',len(ranked),'birds',len(set(r['index'] for r in ranked)))
    for r in ranked[:18]:
        print(r['index'],r['bird'],r['bank'],r['errors'],round(r['visual'],3),
              *[[round(r[key+str(s)]) for s in (1,2,3)] for key in ['blue','absolute','relative']],
              round(r['max_erm_true'],2))


if __name__=='__main__':
    rank()
