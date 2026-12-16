"""Test selected birds against every held-out real background. No fitting."""
import csv
import argparse
import numpy as np
import torch
from torch.nn import functional as F
from find_blue_cases import split
from spatial_cases import RUN, OUT, METHODS, NAMES, CONFIG, Interventions, local_backbone, read_json

DEST=OUT/'all_backgrounds'
BASE=['same','cross','shared','ai_water','ai_woodland','ai_open','gray']


def select(extra=False):
    ids,y,seeds,raw,ok,labels=split()
    initial=ok('same')[0].all(0)&ok('gray')[0].all(0)&(~ok('cross')[0]).all(0)
    chosen=initial&np.stack([ok(v)[1] for v in BASE]).all((0,1))
    if extra:
        # Additional illustration search, separate from the preassigned cross experiment.
        with np.load(RUN/'results/resnet50_predictions.npz') as p:
            def support(m,v):
                prob=p['confidence'][p['methods']==m,list(p['views']).index(v)].astype(float)
                return np.where(ok(v)[METHODS.index(m)],prob,0.)
            strong=np.stack([support('GroupDRO',v) for v in BASE]).min((0,1))
            weak=np.stack([support('ERM',v) for v in BASE[1:-1]]).min((0,1))
        mask=ok('same')[0].all(0)&ok('gray')[0].all(0)&(strong>=.99)&~chosen
        pool=np.flatnonzero(mask)
        chosen=np.zeros_like(chosen)
        chosen[pool[np.argsort(weak[pool],kind='stable')[:48]]]=True
    print('screened',len(ids),'ERM flip',initial.sum(),'selected',chosen.sum(),
          'unchanged response',np.sum(raw[1]==0),'min',raw[1].min(),flush=True)
    return ids[chosen],y[chosen],seeds,{v:labels(v)[:,:,chosen] for v in BASE}


def active_test(data):
    donors=read_json(RUN/'background_donors.json')
    active={r[key] for r in data.rows for key in ['same','cross','shared']}
    bg_ids=np.array([i for i,row in enumerate(donors) if row['split']=='test' and i in active])
    assert len(bg_ids)==350 and all(donors[i]['bank_id']==i for i in bg_ids)
    assert all(data.real[i].any() for i in bg_ids)
    assert not set(bg_ids).intersection(read_json(RUN/'donor_review/applied.json')['excluded'])
    return bg_ids


def summarize(ids,targets,seeds,logits,empty,bg_ids,controls,data,dest):
    rows=[]
    for j,(idx,target) in enumerate(zip(ids,targets)):
        cross=np.flatnonzero(bg_ids==data.rows[idx]['cross']).item()
        for k,m in enumerate(METHODS):
            for a,s in enumerate(seeds):
                z=logits[j,k,a]
                probs=torch.tensor(z).softmax(1).numpy()[:,target]
                pred=z.argmax(1)
                without=empty[k,a].argmax(1)
                rows.append(dict(index=idx,bird=NAMES[target],method=m,seed=s,total=len(bg_ids),
                                 errors=int((pred!=target).sum()),predictions=np.unique(pred).size,
                                 same=NAMES[controls[j,k,a,0].argmax()],cross=NAMES[pred[cross]],
                                 gray=NAMES[controls[j,k,a,-1].argmax()],no_bird=NAMES[without[cross]],
                                 background_only_matches=int((without==target).sum()),
                                 min_target_pct=100*probs.min(),max_target_pct=100*probs.max()))
    with (dest/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@torch.inference_mode()
def main(extra=False, selected=None):
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=False
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if selected is None:
        ids,targets,seeds,official=select(extra)
        dest=DEST/'extra' if extra else DEST
    else:
        indices,truth,seeds,_,_,labels=split()
        keep=np.isin(indices,selected)
        ids,targets=indices[keep],truth[keep]
        official={v:labels(v)[:,:,keep] for v in BASE}
        dest=DEST/'selected_F'
    d=Interventions(RUN)
    bg_ids=active_test(d)
    bank=d.real[bg_ids]
    net=local_backbone('resnet50').to(device=device,memory_format=torch.channels_last)
    mean,std=[torch.tensor(CONFIG['input'][k],device=device)[None,:,None,None] for k in ('mean','std')]
    heads=[torch.load(RUN/'heads/resnet50'/str(s)/(m+'.pt'),map_location='cpu',
                      weights_only=True) for m in METHODS for s in seeds]
    def evaluate(inputs):
        vectors=[]
        for start in range(0,len(inputs),64):
            x=torch.tensor(inputs[start:start+64],device=device).permute(0,3,1,2).float()/255
            vectors.append(net((x-mean)/std).cpu())
        emb=F.normalize(torch.cat(vectors).double(),dim=1)
        z=torch.stack([F.linear((emb-h['mean'])/h['std'],h['head']['weight'].double(),
                                h['head']['bias'].double()) for h in heads])
        assert torch.isfinite(z).all()
        return z.reshape(2,len(seeds),len(inputs),20).numpy()
    empty=evaluate(bank)
    dest.mkdir(parents=True,exist_ok=True)
    logits,controls,verified=[],[],[]
    for j,(i,y) in enumerate(zip(ids,targets)):
        mask=np.unpackbits(d.masks[i],axis=1).astype(bool)
        bird=d.images[i]
        composites=np.where(mask[None,:,:,None],bird[None],bank)
        views=np.stack([d.batch(v,np.array([i]))[0] for v in BASE])
        z=evaluate(np.concatenate([composites,views]))
        scores,check=z[:,:,:len(bank)],z[:,:,len(bank):]
        consistent=True
        for t,v in enumerate(BASE):
            if not np.array_equal(check[:,:,t].argmax(2),official[v][:,:,j]):
                print('Exclude',i,v,check[:,:,t].argmax(2).tolist(),official[v][:,:,j].tolist())
                consistent=False
            if v in ('same','cross','shared'):
                ix=np.flatnonzero(bg_ids==d.rows[i][v]).item()
                np.testing.assert_array_equal(composites[ix],views[t])
                np.testing.assert_array_equal(scores[:,:,ix].argmax(2),check[:,:,t].argmax(2))
        verified.append(consistent)
        logits.append(scores)
        controls.append(check)
        errors=(scores.argmax(-1)!=y).sum(2)
        print(j+1,i,NAMES[y],errors.tolist(),flush=True)
    logits,controls=np.stack(logits),np.stack(controls)
    valid=np.array(verified)
    ids,targets,logits,controls=ids[valid],targets[valid],logits[valid],controls[valid]
    np.savez_compressed(dest/'scores.npz',ids=ids,targets=targets,seeds=seeds,methods=METHODS,
                        views=BASE,logits=logits,controls=controls,empty=empty,bg_ids=bg_ids)
    summarize(ids,targets,seeds,logits,empty,bg_ids,controls,d,dest)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--extra',action='store_true')
    main(parser.parse_args().extra)
