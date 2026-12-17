"""V2 Group DRO using the Waterbirds sampler and loss, with a matched frozen-weight control. Run train_wb.py then evaluate_wb.py."""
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
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
cfg=fit.PARAM
plan=read(O/'plan.json')
seeds=plan['seeds']
models=['resnet50','eupe_vitt16']
methods=['FixedGroups','GroupDRO']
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
    return dict(source=plan['training_id'],trainer_sha=digest(Path(__file__)),views=plan['views'],
      models=models,methods=methods,seeds=seeds,counts=md['counts'],torch=plan['torch'],manifest_sha=md['sha256'],
      selection=plan['selection'],test_for_selection=False,supplementary=True,
      references=['https://github.com/kohpangwei/group_DRO#waterbirds','https://github.com/kohpangwei/group_DRO/blob/master/data/dro_dataset.py#L41-L65','https://github.com/kohpangwei/group_DRO/blob/master/loss.py#L54-L63'],
      sampling='torch WeightedRandomSampler on 64599 view/photo pairs, weight N / group count, replacement=True, num_samples=N, independent seeded generator shared across both heads. Batch 128, keep last. 60 species-view groups.',
      group_update='q starts uniform over 60 groups and persists across epochs. Multiply by exp(0.01 * group mean loss) then normalize. Missing groups have zero batch loss. No generalization adjustment or loss normalization.',
      FixedGroups='same features, initial classifier, samples, group means, optimizer and selection rule. q stays 1/60 for this paired ablation. Not a per-example ERM.',
      adaptation='V2 frozen 512 features, 20 species, 3 views and cached train-original standardization. Retain V2 AdamW and 15 epochs, not end-to-end Waterbirds.',
      epochs=epochs,optimizer='AdamW',lr=cfg['lr'],weight_decay=cfg['weight_decay'],eta=0.01,batch=128,draws=64599)
def freshhead(data,seed):
    torch.manual_seed(seed)
    h=data.classify()
    return h,torch.optim.AdamW(h.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay']),fit.Best()
def paired(data,seed):
    from torch.utils.data import WeightedRandomSampler
    y=data.labels('train');n=len(y)
    gy=y.repeat(3);g=gy+torch.arange(3).repeat_interleave(n)*20
    total=len(g);assert total==64599
    counts=torch.bincount(g,minlength=60).float()
    weights=(total/counts)[g]
    assert min(counts)>0 and torch.allclose(counts*(total/counts),torch.full_like(counts,total))
    gen=torch.Generator().manual_seed(seed+107)
    sampler=WeightedRandomSampler(weights,total,replacement=True,generator=gen)
    phases={k:freshhead(data,seed) for k in methods}
    assert all(torch.equal(x,y) for x,y in zip(phases[methods[0]][0].parameters(),phases[methods[1]][0].parameters()))
    unif=torch.ones(60)/60;q=unif.clone()
    used=torch.zeros(total,dtype=torch.bool)
    for epoch in range(1,epochs+1):
        ids=torch.tensor(list(sampler),dtype=torch.long)
        assert ids.numel()==total
        used[ids]=True
        within=torch.bincount(ids,minlength=total)
        grpcount=torch.bincount(g[ids],minlength=60)
        assert int(grpcount.min())>0
        log=[];occupied=[]
        parts=ids.split(128)
        assert len(parts)==505 and len(parts[-1])==87
        for block in parts:
            bg=g[block]
            z=(torch.arange(60)[:,None]==bg[None,:]).float()
            count=z.sum(1)
            denom=count.clamp(min=1)
            occupied.append(int((count>0).sum()))
            targets=gy[block]
            feat=(cache.index_select(0,block).float()-data.mean)/data.std
            for k,(head,opt,best) in phases.items():
                err=F.cross_entropy(head(feat),targets,reduction='none')
                loss_g=(z@err)/denom
                if k=='GroupDRO':
                    q=q*torch.exp(0.01*loss_g.detach())
                    q=q/q.sum()
                    log.append(q)
                    loss=loss_g@q
                else:
                    loss=loss_g@unif
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        assert torch.isfinite(q).all() and abs(q.sum().item()-1)<1e-5
        qlog=torch.stack(log)
        for k,(head,opt,best) in phases.items():
            best.consider(head,data,epoch,draws=total,unique_in_epoch=int((within>0).sum()),unique_so_far=int(used.sum()),
             all_three_so_far=int(used.reshape(3,n).all(0).sum()),group_draws=grpcount.tolist(),avg_groups_per_batch=float(np.mean(occupied)),
             views_q=(qlog.mean(0) if k=='GroupDRO' else unif).reshape(3,20).sum(1).tolist(),
             batch_hash=__import__('hashlib').sha256(ids.numpy().tobytes()).hexdigest())
        if epoch in [1,5,10,15]:say('epoch',epoch,'unique views',int((within>0).sum()),'avg group count',round(np.mean(occupied),2))
    return {k:b for k,(h,o,b) in phases.items()}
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
    setup=experiment();seal(base/'plan.json',setup)
    rows=[]
    for m in models:
        data=fit.TrainingData(D,m)
        cache=torch.cat(data.cache.pop('train'))
        assert cache.shape==(64599,data.dim)
        for seed in seeds:
            start=time.monotonic()
            dest=base/'heads'/m/str(seed)
            dest.mkdir(exist_ok=True,parents=True)
            say('START',m,seed)
            results=paired(data,seed) if not all((dest/(k+'.json')).exists() for k in methods) else {}
            for k in methods:
                rows.append(record(m,seed,k,data,results.get(k)))
            say('DONE',m,seed,round(time.monotonic()-start,1),'s')
        del cache,data
        gc.collect()
    assert len(rows)==12
    seal(base/'selection.json',dict(plan_sha=digest(base/'plan.json'),test_used_for_selection=False,heads=rows))
    say('12 HEADS VERIFIED')