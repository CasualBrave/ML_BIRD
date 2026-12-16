"""Screen the fixed F test split for illustrations, not a population estimate."""
import numpy as np
import torch
from torch.nn import functional as F
from spatial_cases import RUN, OUT, METHODS, SEED, NAMES, CONFIG, Interventions, local_backbone

DEST = OUT/'blue_cases'


def split():
    with np.load(RUN/'results/resnet50_predictions.npz') as p:
        pred = dict(p)
    with np.load(OUT.parent/'blur'/'resnet50_test.npz') as b:
        for k in ('indices','truth','seeds','methods'):
            np.testing.assert_array_equal(b[k],pred[k])
        ii=np.stack([np.flatnonzero(b['methods']==m) for m in METHODS])
        seeds=b['seeds'][ii[0]]
        np.testing.assert_array_equal(seeds,b['seeds'][ii[1]])
        assert seeds[0]==SEED
        raw=b['bg_0_raw'][ii]
    def labels(v):
        return pred['predictions'][ii,list(pred['views']).index(v)]
    def ok(v):
        return labels(v)==pred['truth']
    return pred['indices'],pred['truth'],seeds,raw,ok,labels


def measure_batch(a, y, heads):
    # Same 64 single-location ablations as target_maps.measure, batched.
    pooled=a.mean((2,3))[:,None,:]
    emb=F.normalize(torch.cat([pooled,pooled-a.flatten(2).transpose(1,2)/64],1),dim=2)
    maps=[]
    for h in heads:
        z=F.linear((emb-h['mean'])/h['std'],h['head']['weight'].double(),h['head']['bias'].double())
        full=z[:,0].argmax(1)
        true=F.one_hot(y,20)[:,None].bool()
        s=(z*true).sum(2)-torch.logsumexp(z.masked_fill(true,-torch.inf),2)
        maps.append(((s[:,:1]-s[:,1:]).reshape(-1,8,8),full))
    return torch.stack([q[0] for q in maps],1),torch.stack([q[1] for q in maps],1)


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.allow_tf32=False
    data=Interventions(RUN)
    ids,y,seeds,raw,ok,labels=split()
    area=np.array([np.unpackbits(data.masks[i]).mean() for i in ids])
    valid=(ok('same')[:,0].all(0) & ok('gray')[:,0].all(0) & ok('cross')[1,0]
           & (area>.055) & (area<.50) & (raw[1].mean(0)<raw[0].mean(0)))
    pos=np.flatnonzero(valid)
    print('Candidates',len(pos),'including ERM error',sum(~ok('cross')[0,0,pos]),flush=True)
    heads=[torch.load(RUN/'heads/resnet50'/str(s)/(m+'.pt'),map_location='cpu',
                      weights_only=True) for s in seeds for m in METHODS]
    net=torch.nn.Sequential(*list(local_backbone('resnet50').children())[:-2]).eval().to(device)
    mean,std=[torch.tensor(CONFIG['input'][k],device=device)[None,:,None,None] for k in ('mean','std')]
    all_h,all_scores,checks=[],[],[]
    for start in range(0,len(pos),40):
        j=pos[start:start+40]
        images=data.batch('cross',ids[j])
        x=torch.tensor(images,device=device).permute(0,3,1,2).float()/255
        h,p=measure_batch(net((x-mean)/std).cpu().double(),torch.tensor(y[j]).long(),heads)
        checks.append((p.numpy().reshape(len(j),3,2)==labels('cross')[:,:,j].T).all((1,2)))
        mask=torch.tensor(np.unpackbits(data.masks[ids[j]],axis=2).astype(bool))[:,None]
        heat=F.interpolate(h,size=(256,256),mode='bilinear',align_corners=False)
        def avg(m,v):
            return (v*m).sum((2,3))/m.sum((2,3))
        blue=avg(~mask,(-heat).relu())
        warm=avg(~mask,heat.relu())
        fg=avg(mask,heat.relu())
        # Additional check on native cells that do not overlap the bird at all.
        outside=~mask.reshape(len(j),1,8,32,8,32).any((3,5))
        strict=avg(outside,(-h).relu())
        all_h.append(h.numpy().reshape(len(j),3,2,8,8))
        all_scores.append(torch.stack([blue,warm,fg,strict],-1).numpy().reshape(len(j),3,2,4))
    DEST.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(DEST/'screen.npz',pos=pos,ids=ids[pos],seeds=seeds,methods=METHODS,
                        heatmaps=np.concatenate(all_h),scores=np.concatenate(all_scores),
                        checked=np.concatenate(checks),area=area[pos])
    print('Verified all six predictions',sum(np.concatenate(checks)),flush=True)


if __name__=='__main__':
    main()
