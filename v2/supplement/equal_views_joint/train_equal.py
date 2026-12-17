"""V2 fixed-encoder study. Run in ML/project with python -B -u train_equal.py, then score_equal.py.
Inputs are read-only. Never adjust V1/V2 configs. No test inference in this script."""
import os,sys,time,gc,math,io
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1')
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parents[2]/'v2'))
import train_six as tr
from train_six import D,O,fit,digest,read,torch,np,say,obj
from common import atomic
import psutil
import torch.nn.functional as F
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
cfg=fit.PARAM
plan=read(O/'plan.json')
seeds=plan['seeds']
models=['eupe_vitt16','resnet50']
methods=['Mixed111','DRO111','JointLoss','AllOnce']
epochs=cfg['epochs']
mix=base.parent/'mixed_control'
prev=base.parent/'original_retention'
audit=read(O/'progress.json')
mplan=read(mix/'plan.json')
assert audit['selection_sha256']==digest(O/'selection.json')
assert plan['training_id']==mplan['reference'] and plan['trainer']==digest(Path(fit.__file__))
assert plan['torch']==str(torch.__version__) and all(cfg[k]==v for k,v in plan['params'].items())
assert list(fit.VIEWS)==plan['views']==['original','same','cross'] and seeds==list(fit.SEEDS)
assert cfg['mixed_view_weights']==[.5,.4,.1] and epochs==15 and cfg['per_group_in_batch']==4
def seal(p,o):
    if p.exists():assert read(p)==o, f'Conflicting file: {p}'
    else:obj(p,o)
def savept(path,cp):
    buf=io.BytesIO();torch.save(cp,buf);atomic(path,buf.getvalue())
def experiment():
    md,proof=tr.audit()
    assert proof['signature']==plan['signature'] and md['sha256']==plan['manifest_sha256']
    return dict(source_id=plan['training_id'],trainer_sha=digest(Path(__file__)),params_reference=plan['params'],views=plan['views'],
        models=models,methods=methods,seeds=seeds,counts=md['counts'],torch=plan['torch'],manifest_sha=md['sha256'],
        selection=plan['selection'],supplementary=True,
        grouped='For each seed, use GroupDRO reference RNG and identical 60x4 draws, head initialisation and 90 steps per epoch. Each group loss is the mean over four samples. Use empirical train species frequencies within each view.',
        Mixed111='Original, Same, Cross each contribute one third to CE, with stratified replacement as in the reference.',
        DRO111='Initial group weights proportional to observed species frequencies times 1/3 for each view, then reference GroupDRO exponential updates before every step.',
        JointLoss='One linear head. On a single minibatch compute (original CE + Mixed111 CE + DRO111 CE)/3. DRO weights updated on losses from this same head; stop gradient through the weights. Uses no previously trained heads.',
        AllOnce='No replacement. For 21533 training observations, each Original, Same and Cross image contributes once to the equally weighted per-batch loss per epoch. 90 steps of 239 or 240 paired triplets, 64599 views/epoch instead of 21600. Not the matched-batch ablation.',
        blend='Supplemental only. Use ERM, Mixed111, DRO111. Repeat original_retention primary validation rule exactly. One weight triple per encoder shared across seeds on 5 percent grid. Mean Original loss vs ERM <=0.5 pp and per seed <=1 pp. Mean Same at least ERM. Maximise Cross, then Original, then Same, then fewer nonzero coefficients.',
        blend_ref=digest(prev/'selection.json'),test_for_selection=False)
def freshhead(data,seed):
    torch.manual_seed(seed)
    h=data.classify()
    return h,torch.optim.AdamW(h.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay']),fit.Best()
def grouped(data,seed):
    y=data.labels('train').numpy()
    rng=np.random.default_rng(seed+107)
    buckets=[np.flatnonzero(y==i) for i in range(data.classes)]
    freq=np.bincount(y)/len(y)
    # A constant 1/3 replaces the three view coefficients in the original grouped sampler.
    eq=torch.tensor(np.concatenate([freq/3]*3),dtype=torch.float32)
    org=torch.tensor(freq,dtype=torch.float32)
    n=cfg['per_group_in_batch'];batch=3*data.classes*n
    labels=torch.arange(data.classes).repeat_interleave(n).repeat(3)
    cases={k:freshhead(data,seed) for k in methods[:3]}
    logw={k:eq.log() for k in methods[1:3]}
    steps=math.ceil(len(y)/batch)
    assert steps==90 and batch==240
    assert all(torch.equal(cases['Mixed111'][0].weight,h.weight) for h,_,_ in cases.values())
    for epoch in range(1,epochs+1):
        hist={k:[] for k in cases}
        for _ in range(steps):
            parts=[]
            for v in range(3):
                indices=np.concatenate([rng.choice(b,n,replace=True) for b in buckets])
                parts.append(data.values('train',v,indices))
            x=torch.cat(parts)
            for k,(h,opt,_) in cases.items():
                losses=F.cross_entropy(h(x),labels,reduction='none').reshape(-1,n).mean(1)
                if k=='Mixed111':
                    loss=torch.dot(eq,losses)
                    w=eq
                else:
                    logw[k]+=cfg['dro_step']*losses.detach()
                    logw[k]-=logw[k].logsumexp(0)
                    w=logw[k].exp()
                    loss=torch.dot(w,losses)
                    if k=='JointLoss':
                        loss=(torch.dot(org,losses[:20])+torch.dot(eq,losses)+loss)/3
                opt.zero_grad()
                loss.backward()
                opt.step()
                hist[k].append(w.reshape(3,20).sum(1).tolist())
        for k,(h,_,best) in cases.items():
            best.consider(h,data,epoch,mean_view_weights_of_mixed_or_dro_term=np.mean(hist[k],axis=0).tolist())
        if epoch in (5,10,15):say('matched heads',seed,'epoch',epoch)
    return {k:b for k,(h,o,b) in cases.items()}
def allonce(data,seed):
    rng=np.random.default_rng(seed+107)
    h,opt,best=freshhead(data,seed)
    y=data.labels('train')
    n=len(y)
    for epoch in range(1,epochs+1):
        perm=rng.permutation(n)
        assert np.array_equal(np.sort(perm),np.arange(n))
        used=0
        for ii in np.array_split(perm,math.ceil(n/240)):
            x=torch.cat([data.values('train',v,ii) for v in range(3)])
            loss=F.cross_entropy(h(x),y[ii].repeat(3))
            opt.zero_grad()
            loss.backward()
            opt.step()
            used+=len(ii)*3
        assert used==64599
        best.consider(h,data,epoch,train_views=used)
    return best
def record(m,seed,k,data,best):
    path=base/'heads'/m/str(seed)/(k+'.pt')
    log=path.with_suffix('.json')
    if not log.exists():
        assert best is not None and len(best.history)==epochs
        cp=dict(model=m,seed=seed,method=k,head=best.state,mean=data.mean,std=data.std,selected=best.record,manifest_sha256=meta['sha256'],signature=plan['signature'],input_size=512,class_ids=meta['ids'],names=meta['names'])
        savept(path,cp)
        obj(log,dict(model=m,seed=seed,method=k,sha256=digest(path),selected=best.record,history=best.history))
    row=read(log);assert digest(path)==row['sha256']
    cp=torch.load(path,map_location='cpu',weights_only=True)
    assert cp['model']==m and cp['seed']==seed and cp['method']==k and torch.equal(cp['mean'],data.mean) and torch.equal(cp['std'],data.std)
    cl=data.classify()
    cl.load_state_dict(cp['head'])
    assert all(abs(v-row['selected'][p])<1e-6 for p,v in fit.validate(cl,data).items())
    say('VALIDATED',m,seed,k,'epoch',row['selected']['epoch'],'score',round(row['selected']['score'],4))
    return {n:t for n,t in row.items() if n!='history'}
if __name__=='__main__':
    meta=read(D/'dataset.json')
    cfg_run=experiment()
    seal(base/'plan.json',cfg_run)
    rows=[]
    for m in models:
        data=fit.TrainingData(D,m)
        for seed in seeds:
            start=time.monotonic()
            dest=base/'heads'/m/str(seed)
            dest.mkdir(exist_ok=True,parents=True)
            say('START',m,seed)
            results=grouped(data,seed) if not all((dest/(k+'.json')).exists() for k in methods[:3]) else {}
            for k in methods[:3]:
                rows.append(record(m,seed,k,data,results.get(k)))
            b=allonce(data,seed) if not (dest/'AllOnce.json').exists() else None
            rows.append(record(m,seed,'AllOnce',data,b))
            say('DONE',m,seed,round(time.monotonic()-start,1),'s')
        del data
        gc.collect()
    assert len(rows)==24
    seal(base/'selection.json',dict(plan_sha=digest(base/'plan.json'),test_used_for_selection=False,heads=rows))
    say('24 HEADS VERIFIED')