"""Additional illustration search. Stop a bird's sweep on the first GroupDRO error."""
from all_backgrounds import (np,torch,F,split,RUN,DEST,Interventions,active_test,
                             local_backbone,CONFIG,METHODS,BASE,NAMES)
import csv

ROOTS=[DEST,DEST/'extra',DEST/'selected_F']
MORE=DEST/'intersection'


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32=False
    data=Interventions(RUN)
    bank=active_test(data)
    ids,y,seeds,_,ok,labels=split()
    prior=set()
    difficulty=np.zeros(len(bank))
    for root in ROOTS:
        with np.load(root/'scores.npz') as f:
            prior.update(f['ids'])
            np.testing.assert_array_equal(bank,f['bg_ids'])
            difficulty+=(f['logits'][:,1].argmax(-1)!=f['targets'][:,None,None]).sum((0,1))
    order=np.argsort(-difficulty,kind='stable')
    with np.load(RUN/'results/resnet50_predictions.npz') as p:
        def conf(m,v):
            top=p['confidence'][p['methods']==m,list(p['views']).index(v)].astype(float)
            return np.where(ok(v)[METHODS.index(m)],top,0.)
        strong=np.stack([conf('GroupDRO',v) for v in BASE]).min((0,1))
        weak=np.stack([conf('ERM',v) for v in BASE[1:-1]]).min((0,1))
    valid=ok('same')[0].all(0)&ok('gray')[0].all(0)&~np.isin(ids,list(prior))
    cand=np.flatnonzero(valid&(strong>=.95)&(weak<.9))
    cand=cand[np.argsort(weak[cand]-strong[cand],kind='stable')]
    print(len(cand),'additional photos',flush=True)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    net=local_backbone('resnet50').to(device=dev,memory_format=torch.channels_last)
    mean,std=[torch.tensor(CONFIG['input'][k],device=dev)[None,:,None,None] for k in ('mean','std')]
    heads=[torch.load(RUN/'heads/resnet50'/str(s)/(m+'.pt'),map_location='cpu',
                      weights_only=True) for m in METHODS for s in seeds]
    def eval_batch(images):
        x=torch.tensor(images,device=dev).permute(0,3,1,2).float()/255
        emb=F.normalize(net((x-mean)/std).cpu().double(),dim=1)
        z=torch.stack([F.linear((emb-h['mean'])/h['std'],h['head']['weight'].double(),
                                 h['head']['bias'].double()) for h in heads])
        assert torch.isfinite(z).all()
        return z.reshape(2,len(seeds),len(images),20).numpy()
    MORE.mkdir(parents=True,exist_ok=True)
    count=0
    with (MORE/'screen.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.writer(fp)
        writer.writerow(['index','tested','result'])
        for n,j in enumerate(cand,1):
            idx=ids[j]
            mask=np.unpackbits(data.masks[idx],axis=1).astype(bool)
            bird=data.images[idx]
            z=np.zeros((2,3,len(bank),20))
            passed=0
            result='groupdro_error'
            for k in range(0,len(bank),48):
                q=order[k:k+48]
                images=np.where(mask[None,:,:,None],bird[None],data.real[bank[q]])
                a=eval_batch(images)
                passed+=len(q)
                if (a[1].argmax(-1)!=y[j]).any():
                    break
                z[:,:,q]=a
            else:
                views=np.stack([data.batch(v,np.array([idx]))[0] for v in BASE])
                check=eval_batch(views)
                expected=np.stack([labels(v)[:,:,j] for v in BASE],2)
                if np.array_equal(check.argmax(-1),expected):
                    result='verified'
                    count+=1
                    np.savez_compressed(MORE/f'{idx}.npz',idx=idx,target=y[j],logits=z,
                                        controls=check,bg_ids=bank,seeds=seeds,methods=METHODS)
                    print('pass',idx,NAMES[y[j]],(z[0].argmax(-1)!=y[j]).sum(1),flush=True)
                else:
                    result='prediction_mismatch'
            writer.writerow([idx,passed,result])
            fp.flush()
            if n%20==0: print(n,'tested,',count,'passed',flush=True)


if __name__=='__main__':
    run()
